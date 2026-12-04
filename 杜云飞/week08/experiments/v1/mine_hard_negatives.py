#!/usr/bin/env python
"""负采样对照：随机负例 vs 难负例（hard negative mining）。

为什么单独一个脚本，而不是给 train_biencoder.py 加个 `--neg_sampling` 开关
--------------------------------------------------------------------------
「难负例」不是训练循环里的一个超参，它是**另一份训练数据**：要把每条正例的
随机负例换成「在向量空间里离它最近、但标签是 0」的那一条。把它塞进训练循环，
就得在 DataLoader 里塞一个编码器 + 一次全库检索，训练代码会变成两个脚本粘在一起。

这里的做法是「数据侧改造 + 训练代码零改动」：

    mine_hard_negatives.py  →  data/afqmc_hardneg/{train,validation,test}.jsonl
    train_biencoder.py --data_dir data/afqmc_hardneg   （与基线只差这一个参数）

好处有三：
  1. 与基线严格单变量（只差 `--data_dir`），看板能直接算出差值；
  2. 挖负例用的模型必须固定（这里默认用基线 ckpt），否则「难负例」本身不可复现；
  3. 产物写进单独目录，不碰 data/afqmc 的原始数据。

用法：
    python experiments/v1/mine_hard_negatives.py \
        --ckpt experiments/v1/runs/baseline-e1/ckpt/biencoder_cosine_best.pt \
        --src data/afqmc --dst data/afqmc_hardneg

产物：
    data/afqmc_hardneg/train.jsonl        正例原样保留；负例换成挖出来的难负例
    data/afqmc_hardneg/{validation,test}.jsonl   原样复制（评估口径必须一致）
    data/afqmc_hardneg/MINING.json        挖矿档案：用的哪个 ckpt、多少条、平均相似度
"""

from __future__ import annotations

import argparse
import json
import os
import math
import random
import shutil
import sys
import time
from pathlib import Path

os.environ.setdefault("KMP_DUPLICATE_LIB_OK", "TRUE")

ROOT = Path(__file__).resolve().parent.parent.parent   # 项目根
sys.path.insert(0, str(ROOT / "src"))

import torch                                            # noqa: E402
from transformers import BertTokenizer                  # noqa: E402

from model import build_biencoder                       # noqa: E402


def read_jsonl(path: Path) -> list[dict]:
    with open(path, encoding="utf-8") as fh:
        return [json.loads(line) for line in fh if line.strip()]


def write_jsonl(path: Path, rows: list[dict]) -> None:
    with open(path, "w", encoding="utf-8") as fh:
        for row in rows:
            fh.write(json.dumps(row, ensure_ascii=False) + "\n")


@torch.no_grad()
def encode(model, tokenizer, texts: list[str], device, batch_size: int = 128, max_length: int = 64):
    """把句子编码成 L2 归一化向量；分块跑，避免一次喂 3 万条把显存顶爆。"""
    out = []
    for start in range(0, len(texts), batch_size):
        chunk = texts[start : start + batch_size]
        enc = tokenizer(
            chunk, padding=True, truncation=True, max_length=max_length, return_tensors="pt"
        ).to(device)
        emb = model.encode(**enc)
        emb = torch.nn.functional.normalize(emb, dim=-1)
        out.append(emb.cpu())
    return torch.cat(out, dim=0)


def main() -> None:
    parser = argparse.ArgumentParser(description="挖难负例，产出一份可被 train_biencoder 直接吃的训练集")
    parser.add_argument("--src", default="data/afqmc", help="原始数据目录")
    parser.add_argument("--dst", default="data/afqmc_hardneg", help="输出数据目录（不能与 src 相同）")
    parser.add_argument("--ckpt", default="experiments/v1/runs/baseline-e1/ckpt/biencoder_cosine_best.pt",
                        help="用哪个模型编码（必须固定，否则难负例不可复现）")
    parser.add_argument("--bert_path", default=str(ROOT.parent.parent / "pretrain_models" / "bert-base-chinese"))
    parser.add_argument("--pool", default="mean")
    parser.add_argument("--num_hidden_layers", type=int, default=4)
    parser.add_argument("--topk", type=int, default=20, help="候选集：只在每条的 topk 近邻里挑负例")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--max_length", type=int, default=64)
    parser.add_argument("--limit", type=int, default=0, help="只处理前 N 条（0=全量，调试用）")
    parser.add_argument("--device", default="", choices=["", "cpu", "cuda"],
                        help="算力设备；默认自动。训练还在占 GPU 时用 cpu 并行跑，不抢显存")
    args = parser.parse_args()

    random.seed(args.seed)
    torch.manual_seed(args.seed)

    src, dst = ROOT / args.src, ROOT / args.dst
    if src.resolve() == dst.resolve():
        raise SystemExit("[refuse] --dst 不能与 --src 相同，会覆盖原始数据")
    if not (src / "train.jsonl").is_file():
        raise SystemExit(f"[refuse] 找不到 {src / 'train.jsonl'}")

    train = read_jsonl(src / "train.jsonl")
    if args.limit:
        train = train[: args.limit]

    if args.device:
        device = torch.device(args.device)
    else:
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"设备: {device}  训练集: {len(train)} 条")

    tokenizer = BertTokenizer.from_pretrained(args.bert_path)
    model = build_biencoder(bert_path=args.bert_path, pool=args.pool,
                            num_hidden_layers=args.num_hidden_layers).to(device)
    state = torch.load(ROOT / args.ckpt, map_location="cpu", weights_only=False)   # 先落 CPU，再搬设备
    model.load_state_dict(state["state_dict"])            # 与 evaluate.py 同一套 ckpt 契约
    model.to(device)
    model.eval()
    print(f"编码模型: {args.ckpt}")

    # 候选池只放「标签为 0 的那一侧句子」：如果把正例的句子也放进来，挖出来的「难负例」
    # 很可能其实是同义句，等于往训练集里灌标签噪声 —— 那样实验结论不可信。
    positives = [row for row in train if int(row["label"]) == 1]
    negatives = [row for row in train if int(row["label"]) == 0]
    corpus = sorted({row["sentence2"] for row in negatives} | {row["sentence1"] for row in negatives})
    print(f"正例 {len(positives)} 条  候选语料 {len(corpus)} 条")

    started = time.time()
    corpus_emb = encode(model, tokenizer, corpus, device, max_length=args.max_length)
    print(f"语料编码完成 {time.time() - started:.0f}s")

    # 每条 anchor 挖几条负例：要让负例总数与原训练集一致（否则「换负采样」变成了「改数据量」，
    # 两个变量一起动，实验就不可归因）。per_anchor = 负例总数 / 正例数，向上取整。
    n_neg_src = sum(1 for row in train if int(row["label"]) == 0)
    per_anchor = max(1, math.ceil(n_neg_src / max(len(positives), 1)))
    print(f"每条 anchor 挖 {per_anchor} 条难负例（目标负例数 {n_neg_src}）")

    rows_out: list[dict] = []
    sims_used: list[float] = []
    skipped = 0
    anchors = [row["sentence1"] for row in positives]
    anchor_emb = encode(model, tokenizer, anchors, device, max_length=args.max_length)

    chunk = 128
    for start_i in range(0, len(positives), chunk):
        block = positives[start_i : start_i + chunk]
        sim = anchor_emb[start_i : start_i + chunk] @ corpus_emb.T          # (b, N)
        k = min(max(args.topk, per_anchor * 4), sim.shape[1])
        top = torch.topk(sim, k=k, dim=1)
        for row_i, row in enumerate(block):
            rows_out.append({"sentence1": row["sentence1"], "sentence2": row["sentence2"], "label": 1})
            taken = 0
            for rank, cand_i in enumerate(top.indices[row_i].tolist()):
                cand = corpus[cand_i]
                if cand in {row["sentence1"], row["sentence2"]}:
                    continue                                       # 别把它自己的句子当负例
                rows_out.append({"sentence1": row["sentence1"], "sentence2": cand, "label": 0})
                sims_used.append(float(top.values[row_i][rank]))    # 越靠前越难
                taken += 1
                if taken >= per_anchor:
                    break
            if taken == 0:
                skipped += 1

    # 负例数量对齐原始训练集：多退少补（补的随机负例会写进档案，不假装全是挖出来的）。
    negs = [row for row in rows_out if row["label"] == 0][:n_neg_src]
    pos_out = [row for row in rows_out if row["label"] == 1]
    fallback = 0
    while len(negs) < n_neg_src:
        row = random.choice(positives)
        negs.append({"sentence1": row["sentence1"], "sentence2": random.choice(corpus), "label": 0})
        fallback += 1
    final = pos_out + negs
    random.shuffle(final)

    dst.mkdir(parents=True, exist_ok=True)
    write_jsonl(dst / "train.jsonl", final)
    for name in ("validation.jsonl", "test.jsonl"):
        if (src / name).is_file():
            shutil.copy2(src / name, dst / name)

    manifest = {
        "src": str(src.relative_to(ROOT)),
        "dst": str(dst.relative_to(ROOT)),
        "ckpt": args.ckpt,
        "seed": args.seed,
        "topk": args.topk,
        "train_rows": len(final),
        "positives": len(pos_out),
        "negatives": len(negs),
        "hard_mined": len(negs) - fallback,   # 截断后真正留下的挖出来的条数
        "fallback_random": fallback,
        "mean_hard_sim": round(sum(sims_used) / len(sims_used), 4) if sims_used else None,
        "elapsed_s": round(time.time() - started, 1),
        "note": "负例里 hard_mined 条来自向量近邻，fallback_random 条因候选不足退回随机",
    }
    (dst / "MINING.json").write_text(json.dumps(manifest, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps(manifest, ensure_ascii=False, indent=2))
    print(f"\n产出 → {dst.relative_to(ROOT)}  训练命令示例：")
    print(f"  python src/train_biencoder.py --loss cosine --pool mean --num_hidden_layers 4 "
          f"--epochs 1 --batch_size 32 --max_length 64 --data_dir {dst.relative_to(ROOT)} --seed 42")


if __name__ == "__main__":
    main()

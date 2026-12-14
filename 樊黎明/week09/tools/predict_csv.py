# -*- coding: utf-8 -*-
"""
BiEncoder 批量推理：读取 CSV 里的句子对，输出余弦相似度与 0/1 判定。

用法（在项目根目录 week09/ 下执行）：
  python tools/predict_csv.py --csv input.csv --col_a sentence1 --col_b sentence2
  python tools/predict_csv.py --csv input.csv --out outputs/pred.csv --threshold 0.61
  python tools/predict_csv.py --csv input.csv            # 列名自动识别，缺省取前两列

输入：含两列文本的 CSV（utf-8 / utf-8-sig / gb18030 自动尝试）
输出：原列 + similarity(4 位小数) + prediction(1 相似 / 0 不相似)，utf-8-sig 便于 Excel 打开

阈值：默认读 checkpoint 里训练时搜好的 threshold，可用 --threshold 覆盖。

迁移说明：本脚本从 week08/tools/ 移到 week09/tools/，
默认 checkpoint 指向 week08 训练好的权重（不复制大文件）；
换其他权重用 --ckpt 指定，checkpoint 里记录的 bert_path 仍指向 week08/roberta。
"""

import os
os.environ.setdefault("KMP_DUPLICATE_LIB_OK", "TRUE")

import argparse
import csv
import sys
from pathlib import Path

import torch
from transformers import BertTokenizer

PROJECT_ROOT = Path(__file__).resolve().parents[1]
# 训练好的权重留在 week08，不在这里重复一份 294MB 的文件。
WEEK08_ROOT = PROJECT_ROOT.parent / "week08"
DEFAULT_CKPT = WEEK08_ROOT / "outputs" / "checkpoints" / "biencoder_cosine_best.pt"
sys.path.insert(0, str(PROJECT_ROOT))

from common.model import build_biencoder

COLUMN_CANDIDATES = [
    ("sentence1", "sentence2"),
    ("text_a", "text_b"),
    ("sentence_a", "sentence_b"),
    ("query", "candidate"),
]


def parse_args():
    p = argparse.ArgumentParser(description="BiEncoder 对 CSV 句子对批量推理")
    p.add_argument("--csv", required=True, help="输入 CSV 路径")
    p.add_argument("--ckpt", default=str(DEFAULT_CKPT),
                   help="checkpoint 路径，默认用 week08 训练好的 biencoder_cosine_best.pt")
    p.add_argument("--bert_path", default=None, help="预训练模型目录，默认读 checkpoint 里的记录")
    p.add_argument("--col_a", default=None, help="第一句所在列名")
    p.add_argument("--col_b", default=None, help="第二句所在列名")
    p.add_argument("--out", default=None, help="输出 CSV，默认 <输入名>_pred.csv")
    p.add_argument("--batch_size", type=int, default=64)
    p.add_argument("--threshold", type=float, default=None, help="相似度阈值，默认读 checkpoint")
    p.add_argument("--max_length", type=int, default=None, help="默认读 checkpoint（64）")
    p.add_argument("--device", default=None, help="cuda / cpu，默认自动选择")
    return p.parse_args()


def read_csv(path: Path):
    """中文 CSV 常见三种编码依次尝试，返回 (fieldnames, rows)。"""
    last_err = None
    for enc in ("utf-8-sig", "utf-8", "gb18030"):
        try:
            with open(path, "r", encoding=enc, newline="") as f:
                reader = csv.DictReader(f)
                rows = list(reader)
                return reader.fieldnames, rows
        except UnicodeDecodeError as e:
            last_err = e
    raise ValueError(f"无法解码 {path}：{last_err}")


def pick_columns(fieldnames, col_a, col_b):
    if col_a or col_b:
        if not (col_a and col_b):
            raise ValueError("--col_a 与 --col_b 必须同时提供")
        for c in (col_a, col_b):
            if c not in fieldnames:
                raise ValueError(f"列 '{c}' 不存在，可用列：{fieldnames}")
        return col_a, col_b
    for a, b in COLUMN_CANDIDATES:
        if a in fieldnames and b in fieldnames:
            return a, b
    if len(fieldnames) >= 2:
        print(f"[提示] 未识别标准列名，使用前两列：{fieldnames[0]}, {fieldnames[1]}")
        return fieldnames[0], fieldnames[1]
    raise ValueError(f"CSV 至少需要两列文本，实际列：{fieldnames}")


@torch.no_grad()
def encode(model, tokenizer, texts, max_length, device):
    batch = tokenizer(texts, padding=True, truncation=True,
                      max_length=max_length, return_tensors="pt")
    batch = {k: v.to(device) for k, v in batch.items()}
    return model.encode(**batch)          # 已 L2 归一化，点积即余弦相似度


def main():
    args = parse_args()
    csv_path = Path(args.csv)
    out_path = Path(args.out) if args.out else csv_path.with_name(csv_path.stem + "_pred.csv")

    device = torch.device(args.device or ("cuda" if torch.cuda.is_available() else "cpu"))

    ckpt = torch.load(args.ckpt, map_location="cpu", weights_only=False)  # 本地自己训的 ckpt
    a = ckpt["args"]
    bert_path = args.bert_path or a["bert_path"]
    max_length = args.max_length or a.get("max_length", 64)
    threshold = args.threshold if args.threshold is not None else ckpt.get("threshold", 0.5)

    tokenizer = BertTokenizer.from_pretrained(bert_path)
    model = build_biencoder(bert_path, pool=a.get("pool", "mean"),
                            num_hidden_layers=a.get("num_hidden_layers"))
    model.load_state_dict(ckpt["state_dict"])
    model.to(device).eval()

    fieldnames, rows = read_csv(csv_path)
    col_a, col_b = pick_columns(fieldnames, args.col_a, args.col_b)
    if not rows:
        raise ValueError("CSV 没有数据行")

    print(f"输入 {csv_path}：{len(rows)} 行，列 {col_a} / {col_b}")
    print(f"设备 {device}，max_length={max_length}，threshold={threshold:.4f}")

    out_path.parent.mkdir(parents=True, exist_ok=True)
    n_pos, sim_sum = 0, 0.0
    with open(out_path, "w", encoding="utf-8-sig", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(fieldnames) + ["similarity", "prediction"])
        writer.writeheader()

        for start in range(0, len(rows), args.batch_size):
            chunk = rows[start:start + args.batch_size]
            texts_a = [(r.get(col_a) or "").strip() for r in chunk]
            texts_b = [(r.get(col_b) or "").strip() for r in chunk]

            embs = encode(model, tokenizer, texts_a + texts_b, max_length, device)
            ea, eb = embs[:len(chunk)], embs[len(chunk):]
            sims = (ea * eb).sum(dim=1).cpu().tolist()

            for r, s in zip(chunk, sims):
                pred = int(s >= threshold)
                n_pos += pred
                sim_sum += s
                writer.writerow({**r, "similarity": f"{s:.4f}", "prediction": pred})

            done = min(start + args.batch_size, len(rows))
            print(f"  已处理 {done}/{len(rows)}", flush=True)

    print(f"\n完成：{len(rows)} 行，判相似 {n_pos}（{n_pos / len(rows):.1%}），"
          f"平均相似度 {sim_sum / len(rows):.4f}")
    print(f"输出：{out_path}")


if __name__ == "__main__":
    main()

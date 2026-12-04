"""用基线模型筛选误报，再把逐对复核的负例少量混入训练集。"""

import argparse
import json
import random
import re
import shutil
from collections import Counter, defaultdict

import torch
from transformers import BertTokenizerFast

from hard_negative_experiment import (
    AFQMC, BASELINE, SEED, STUDY_ROOT, load_jsonl, resolve_model_path, sha256, write_json, write_jsonl,
)
from common.model import build_biencoder

RUN_DIR = STUDY_ROOT / "model_hard_negatives"
BANDS = ((0.60, 0.68), (0.68, 0.76), (0.76, 0.84), (0.84, 1.01))
CANDIDATES_PER_BAND = 40
EXTRA_REPEATS = 3
PRODUCTS = re.compile(r"花呗|借呗|网商贷|网商银行|余额宝|银行卡|信用卡")
CONTRASTS = (
    ("最高", "最低"), ("最多", "最少"), ("提前", "逾期"), ("开通", "关闭"),
    ("扣款", "到账"), ("收货", "收款"), ("借款", "还款"), ("提升", "降低"),
    ("自动", "手动"), ("双十一", "双十二"), ("永久", "临时"),
)


def labeled_negatives(rows):
    grouped = defaultdict(list)
    for number, row in enumerate(rows, start=1):
        pair = tuple(sorted((row["sentence1"], row["sentence2"])))
        grouped[pair].append((number, int(row["label"])))
    return [
        items[0][0] for pair, items in grouped.items()
        if pair[0] != pair[1] and all(label == 0 for _, label in items)
    ]


@torch.inference_mode()
def score_pairs(rows, numbers, model, tokenizer, max_length, device):
    batch_size = 128
    scored = []
    for offset in range(0, len(numbers), batch_size):
        batch_numbers = numbers[offset : offset + batch_size]
        batch = [rows[number - 1] for number in batch_numbers]
        encoded = tokenizer(
            [row["sentence1"] for row in batch] + [row["sentence2"] for row in batch],
            padding=True, truncation=True, max_length=max_length, return_tensors="pt",
        ).to(device)
        left, right = model.encode(**encoded).split(len(batch))
        scores = (left * right).sum(dim=1).tolist()
        scored.extend(
            {**row, "original_row_number": number, "baseline_cosine": score}
            for row, number, score in zip(batch, batch_numbers, scores, strict=True)
        )
    return scored


def review_candidates(scored, threshold):
    rng = random.Random(SEED)
    shortlist = []
    for lower, upper in BANDS:
        band = [row for row in scored if lower <= row["baseline_cosine"] < upper]
        shortlist.extend(rng.sample(band, min(CANDIDATES_PER_BAND, len(band))))

    def different_products(left, right):
        left_products, right_products = set(PRODUCTS.findall(left)), set(PRODUCTS.findall(right))
        return bool(left_products and right_products and left_products != right_products)

    def contrast(left, right):
        return any(
            first in left and first not in right and second in right and second not in left
            or first in right and first not in left and second in left and second not in right
            for first, second in CONTRASTS
        )

    def different_digits(left, right):
        left_digits, right_digits = re.findall(r"\d+", left), re.findall(r"\d+", right)
        return bool(left_digits and right_digits and left_digits != right_digits)

    seen = {row["original_row_number"] for row in shortlist}
    for cue, limit in ((different_products, 40), (contrast, 45), (different_digits, 35)):
        pool = [
            row for row in scored
            if row["original_row_number"] not in seen and row["baseline_cosine"] >= threshold
            and cue(row["sentence1"], row["sentence2"])
        ]
        selected = rng.sample(pool, min(limit, len(pool)))
        shortlist.extend(selected)
        seen.update(row["original_row_number"] for row in selected)
    return shortlist


def score():
    if not torch.cuda.is_available():
        raise RuntimeError("实验需要 CUDA")
    source = AFQMC / "train.jsonl"
    rows = load_jsonl(source)
    state = torch.load(BASELINE, map_location="cpu", weights_only=True)
    device = torch.device("cuda")
    bert = resolve_model_path()
    tokenizer = BertTokenizerFast.from_pretrained(str(bert), local_files_only=True)
    saved = state["args"]
    model = build_biencoder(str(bert), pool=saved["pool"], num_hidden_layers=saved["num_hidden_layers"])
    model.load_state_dict(state["state_dict"])
    model.to(device).eval()
    scored = score_pairs(rows, labeled_negatives(rows), model, tokenizer, saved["max_length"], device)

    threshold = float(state["threshold"])
    shortlist = review_candidates(scored, threshold)
    if any(row["baseline_cosine"] < threshold for row in shortlist):
        raise RuntimeError("候选中出现基线未误报的样本")
    RUN_DIR.mkdir(parents=True, exist_ok=True)
    write_jsonl(RUN_DIR / "scored_negatives.jsonl", scored)
    write_jsonl(RUN_DIR / "review_candidates.jsonl", shortlist)
    write_json(RUN_DIR / "scoring.json", {
        "source_train_sha256": sha256(source),
        "baseline_checkpoint": BASELINE.name,
        "baseline_checkpoint_sha256": sha256(BASELINE),
        "baseline_threshold": threshold,
        "training_margin": saved["margin"],
        "scored_pairs": len(scored),
        "model_false_positives": sum(row["baseline_cosine"] >= threshold for row in scored),
        "review_candidates": len(shortlist),
        "candidate_seed": SEED,
        "bands": BANDS,
    })
    print(f"已打分 {len(scored):,} 对标注负例；待语义复核 {len(shortlist)} 对")


def prepare():
    source = AFQMC / "train.jsonl"
    rows = load_jsonl(source)
    scoring = json.loads((RUN_DIR / "scoring.json").read_text(encoding="utf-8"))
    if scoring["source_train_sha256"] != sha256(source) or scoring["baseline_checkpoint_sha256"] != sha256(BASELINE):
        raise RuntimeError("训练集或基线权重已变化，请重新打分和复核")
    shortlist = {
        row["original_row_number"]: row for row in load_jsonl(RUN_DIR / "review_candidates.jsonl")
    }
    review = json.loads((RUN_DIR / "reviewed_pairs.json").read_text(encoding="utf-8"))
    categories = {
        number: label for label, numbers in review["accepted"].items() for number in numbers
    }
    if (
        not categories
        or set(categories) - shortlist.keys()
        or len(categories) != sum(map(len, review["accepted"].values()))
    ):
        raise ValueError("复核清单不能为空，且只能包含不重复的候选行号")
    replaceable = [
        row["original_row_number"]
        for row in load_jsonl(RUN_DIR / "scored_negatives.jsonl")
        if row["baseline_cosine"] < scoring["training_margin"]
    ]
    targets = iter(random.Random(SEED).sample(replaceable, len(categories) * EXTRA_REPEATS))
    modified = list(rows)
    records = []
    for number, category in sorted(categories.items()):
        destinations = [next(targets) for _ in range(EXTRA_REPEATS)]
        for destination in destinations:
            modified[destination - 1] = rows[number - 1]
        records.append({**shortlist[number], "review_category": category, "replaced_rows": destinations})
    counts = Counter(int(row["label"]) for row in rows)
    if (
        Counter(int(row["label"]) for row in modified) != counts
        or any(int(before["label"]) == 1 and before != after for before, after in zip(rows, modified, strict=True))
    ):
        raise RuntimeError("采样改变了正例或标签数量")

    data_dir = RUN_DIR / "data"
    data_dir.mkdir(parents=True, exist_ok=True)
    train_path = data_dir / "train.jsonl"
    write_jsonl(train_path, modified)
    for name in ("validation.jsonl", "test.jsonl"):
        shutil.copyfile(AFQMC / name, data_dir / name)
    write_jsonl(RUN_DIR / "mined_pairs.jsonl", records)
    write_json(RUN_DIR / "sampling.json", {
        **scoring,
        "seed": SEED,
        "review_method": review["method"],
        "reviewed_hard_pairs": len(records),
        "extra_repeats_per_pair": EXTRA_REPEATS,
        "easy_rows_replaced": len(records) * EXTRA_REPEATS,
        "train_rows": len(modified),
        "label_counts": dict(sorted(counts.items())),
        "prepared_train_sha256": sha256(train_path),
    })
    print(f"已用 {len(records)} 对复核负例等量替换 {len(records) * EXTRA_REPEATS} 条容易负例")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage", choices=("score", "prepare"))
    args = parser.parse_args()
    {"score": score, "prepare": prepare}[args.stage]()


if __name__ == "__main__":
    main()

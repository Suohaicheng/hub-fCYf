"""用 AFQMC 标注负例做编辑距离重采样实验。"""

import argparse
import hashlib
import json
import math
import os
import random
import shutil
import sys
from collections import Counter, defaultdict
from pathlib import Path
from statistics import mean

import torch

STUDY_ROOT = Path(__file__).resolve().parent
CODE_ROOT = STUDY_ROOT.parent / "code"
if str(CODE_ROOT) not in sys.path:
    sys.path.insert(0, str(CODE_ROOT))

from baseline.edit_distance import levenshtein_ratio
from common.data import load_jsonl
from common.model_paths import resolve_model_path

AFQMC = CODE_ROOT / "data" / "afqmc"
RUN_DIR = STUDY_ROOT / "hard_negatives"
BASELINE = CODE_ROOT / "outputs" / "checkpoints" / "biencoder_cosine_rerank_best.pt"
TAG = "edit_hard"
MIN_SIMILARITY = 0.50
SEED = 42
TRAIN_SETTINGS = (
    "loss", "pool", "num_hidden_layers", "epochs", "batch_size", "max_length",
    "lr", "head_lr_mult", "warmup_ratio", "grad_accum", "margin", "balance_train", "seed",
)


def sha256(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def write_json(path, payload):
    path.write_text(json.dumps(payload, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")


def write_jsonl(path, rows):
    with path.open("w", encoding="utf-8") as output:
        for row in rows:
            output.write(json.dumps(row, ensure_ascii=False) + "\n")


def split_negatives(rows, min_similarity=MIN_SIMILARITY):
    pairs = [tuple(sorted((row["sentence1"], row["sentence2"]))) for row in rows]
    labels = defaultdict(set)
    for pair, row in zip(pairs, rows):
        labels[pair].add(int(row["label"]))

    scores = {
        pair: levenshtein_ratio(*pair)
        for pair, known_labels in labels.items()
        if known_labels == {0} and pair[0] != pair[1]
    }
    hard = {}
    easy = []
    seen = set()
    for index, pair in enumerate(pairs):
        score = scores.get(pair)
        if score is None:
            continue
        if score < min_similarity:
            easy.append(index)
        elif pair not in seen:
            hard[index] = score
            seen.add(pair)
    return hard, easy


def resample(rows, seed=SEED, min_similarity=MIN_SIMILARITY):
    hard, easy = split_negatives(rows, min_similarity)
    if not hard or len(easy) < len(hard):
        raise ValueError(f"无法等量替换：{len(hard)} 对难负例，{len(easy)} 条可替换的简单负例")
    dropped = random.Random(seed).sample(easy, len(hard))
    modified = list(rows)
    records = []
    for (source, score), target in zip(hard.items(), dropped):
        modified[target] = rows[source]
        records.append({
            **rows[source],
            "edit_similarity": score,
            "original_row_number": source + 1,
            "replaced_row_number": target + 1,
        })
    return modified, records


def prepare(run_dir):
    source = AFQMC / "train.jsonl"
    original = load_jsonl(source)
    modified, records = resample(original)
    original_counts = Counter(int(row["label"]) for row in original)
    if Counter(int(row["label"]) for row in modified) != original_counts or any(
        previous != current and int(previous["label"]) != 0
        for previous, current in zip(original, modified, strict=True)
    ):
        raise RuntimeError("重采样改变了正例或标签配比")

    data_dir = run_dir / "data"
    data_dir.mkdir(parents=True, exist_ok=True)
    prepared_train = data_dir / "train.jsonl"
    write_jsonl(prepared_train, modified)
    for name in ("validation.jsonl", "test.jsonl"):
        shutil.copyfile(AFQMC / name, data_dir / name)
    write_jsonl(run_dir / "mined_pairs.jsonl", records)
    manifest = {
        "seed": SEED,
        "min_edit_similarity": MIN_SIMILARITY,
        "train_rows": len(modified),
        "label_counts": dict(sorted(original_counts.items())),
        "hard_pairs_added": len(records),
        "easy_rows_replaced": len(records),
        "source_train_sha256": sha256(source),
        "prepared_train_sha256": sha256(prepared_train),
    }
    write_json(run_dir / "sampling.json", manifest)
    print(f"已筛出 {len(records):,} 对难负例，等量替换简单负例；训练集仍为 {len(modified):,} 条")


def trained_checkpoint(run_dir, tag=TAG):
    return run_dir / "outputs" / "checkpoints" / f"biencoder_cosine_{tag}_best.pt"


def train(run_dir, tag=TAG):
    os.environ["TORCH_ALLOW_TF32_CUBLAS_OVERRIDE"] = "1"
    if not torch.cuda.is_available():
        raise RuntimeError("当前 Python 无法使用 CUDA，实验不降级到 CPU")
    manifest = json.loads((run_dir / "sampling.json").read_text(encoding="utf-8"))
    data_dir = run_dir / "data"
    if sha256(data_dir / "train.jsonl") != manifest["prepared_train_sha256"] or any(
        sha256(data_dir / name) != sha256(AFQMC / name)
        for name in ("validation.jsonl", "test.jsonl")
    ):
        raise RuntimeError("实验数据与清单不一致，请先运行 prepare")
    reference = torch.load(BASELINE, map_location="cpu", weights_only=True)["args"]
    settings = {name: reference[name] for name in TRAIN_SETTINGS}
    if settings["loss"] != "cosine" or settings["balance_train"] != 0 or settings["seed"] != SEED:
        raise ValueError("基线必须为种子 42、未做类别平衡采样的 Cosine BiEncoder")
    from biencoder import train as original_train

    original_train.ROOT = run_dir
    original_train.CKPT_DIR = trained_checkpoint(run_dir, tag).parent
    original_train.LOG_DIR = run_dir / "outputs" / "logs"
    settings.update(bert_path=resolve_model_path(), data_dir=data_dir, tag=tag, log_every=100)
    argv = sys.argv
    try:
        sys.argv = [original_train.__file__]
        for name, value in settings.items():
            sys.argv.extend((f"--{name}", str(value)))
        original_train.main()
    finally:
        sys.argv = argv


def evaluate_pairs(path, state, bert_dir, device, rows, hard_indices, reference_threshold, reference_hits=None):
    from torch.utils.data import DataLoader
    from transformers import BertTokenizer

    from common.data import PairDataset
    from common.metrics import eval_biencoder
    from common.model import build_biencoder

    args = state["args"]
    tokenizer = BertTokenizer.from_pretrained(str(bert_dir), local_files_only=True)
    loader = DataLoader(
        PairDataset(None, tokenizer, max_length=args["max_length"], rows=rows),
        batch_size=args["batch_size"],
        shuffle=False,
    )
    model = build_biencoder(
        str(bert_dir), pool=args["pool"], num_hidden_layers=args["num_hidden_layers"]
    )
    model.load_state_dict(state["state_dict"])
    threshold = float(state["threshold"])
    metrics = eval_biencoder(model.to(device), loader, device, find_threshold=False, threshold=threshold)
    sims, labels = metrics["similarities"], metrics["labels"]
    positive_scores = [score for score, label in zip(sims, labels, strict=True) if label == 1]
    negative_scores = [score for score, label in zip(sims, labels, strict=True) if label == 0]
    hard_scores = [sims[index] for index in hard_indices]
    true_positives = sum(score >= threshold for score in positive_scores)
    false_positives = sum(score >= threshold for score in hard_scores)
    false_positives_fixed = sum(score >= reference_threshold for score in hard_scores)
    target_hits = true_positives if reference_hits is None else reference_hits
    matched_threshold = sorted(positive_scores, reverse=True)[target_hits - 1] if target_hits else 1.01
    return {
        "checkpoint": path.name,
        "selected_epoch": state["epoch"],
        "threshold": threshold,
        "validation": {
            "accuracy": metrics["accuracy"],
            "weighted_f1": metrics["f1"],
            "positive_f1": metrics["f1_pos"],
            "positive_recall": true_positives / len(positive_scores),
            "roc_auc": metrics["auc"],
            "true_positives": true_positives,
            "false_positives": sum(score >= threshold for score in negative_scores),
        },
        "matched_positive_recall": {
            "threshold": matched_threshold,
            "target_true_positives": target_hits,
            "true_positives": sum(score >= matched_threshold for score in positive_scores),
            "false_positives": sum(score >= matched_threshold for score in negative_scores),
            "hard_false_positives": sum(score >= matched_threshold for score in hard_scores),
        },
        "hard_negatives": {
            "count": len(hard_scores),
            "mean_cosine": mean(hard_scores),
            "false_positives": false_positives,
            "false_positive_rate": false_positives / len(hard_scores),
            "false_positives_at_baseline_threshold": false_positives_fixed,
            "false_positive_rate_at_baseline_threshold": false_positives_fixed / len(hard_scores),
        },
    }


def evaluate_retrieval(path, bert_dir, device, prior):
    from compare_retrieval import ranking_metrics
    from service.match_service import MatchService

    settings = prior["settings"]
    top_k = settings["top_k"]
    recall_k = settings["recall_k"]
    service = MatchService(ckpt_path=path, bert_path=bert_dir, device=device, use_faiss=False)
    if service.degraded:
        raise RuntimeError(f"BiEncoder 无法加载：{service.degrade_reason}")
    service.set_documents(prior["documents"])
    samples = []
    first_ranks = []
    for row in prior["queries"]:
        relevant = set(row["relevant_ids"])
        hits = [item["id"] for item in service.search(row["query"], k=recall_k)]
        metrics = ranking_metrics(hits, relevant, top_k)
        metrics[f"recall@{recall_k}"] = len(set(hits) & relevant) / len(relevant)
        samples.append(metrics)
        first_ranks.append(next(
            (rank for rank, doc_id in enumerate(hits, start=1) if doc_id in relevant), None
        ))
    return {name: mean(sample[name] for sample in samples) for name in samples[0]}, first_ranks


def evaluate(run_dir, tag=TAG):
    if not torch.cuda.is_available():
        raise RuntimeError("当前 Python 无法使用 CUDA，实验不降级到 CPU")
    device = torch.device("cuda")
    bert_dir = resolve_model_path()
    eval_path = AFQMC / "validation.jsonl"
    rows = load_jsonl(eval_path)
    hard_indices, _ = split_negatives(rows)
    if not hard_indices:
        raise ValueError("验证集没有符合条件的难负例")
    prior = json.loads((STUDY_ROOT / "retrieval_comparison.json").read_text(encoding="utf-8"))
    if sha256(eval_path) != prior["settings"]["dataset_sha256"]:
        raise RuntimeError("当前验证集与上轮检索实验使用的版本不同")

    variants = {"baseline": BASELINE, tag: trained_checkpoint(run_dir, tag)}
    states = {
        key: torch.load(path, map_location="cpu", weights_only=True)
        for key, path in variants.items()
    }
    reference = states["baseline"]
    settings = {name: reference["args"][name] for name in TRAIN_SETTINGS}
    if any(states[tag]["args"][name] != value for name, value in settings.items()):
        raise RuntimeError("新权重的训练配置和基线不同")
    reference_threshold = float(reference["threshold"])
    reference_hits = None
    results = {}
    ranks = {}
    for name, path in variants.items():
        print(f"评估 {name}：{path.name}", flush=True)
        results[name] = evaluate_pairs(
            path, states[name], bert_dir, device, rows, hard_indices, reference_threshold, reference_hits
        )
        if name == "baseline":
            reference_hits = results[name]["validation"]["true_positives"]
        results[name]["retrieval"], ranks[name] = evaluate_retrieval(path, bert_dir, device, prior)

    ranking_keys = ("n_queries", "n_candidates", "seed", "top_k", "recall_k")
    recall_key = f"recall@{prior['settings']['top_k']}"
    prior_recall = prior["methods"]["bi_only"][recall_key]
    observed_recall = results["baseline"]["retrieval"][recall_key]
    comparison = {
        "environment": {"device": torch.cuda.get_device_name(device), "torch": str(torch.__version__)},
        "training": settings,
        "sampling": json.loads((run_dir / "sampling.json").read_text(encoding="utf-8")),
        "evaluation": {
            "validation_rows": len(rows),
            "validation_sha256": sha256(eval_path),
            "hard_negative_min_edit_similarity": MIN_SIMILARITY,
            "reference_threshold": reference_threshold,
            **{key: prior["settings"][key] for key in ranking_keys},
            "prior_baseline_recall": prior_recall,
            "baseline_reproduced_prior_recall": math.isclose(prior_recall, observed_recall),
        },
        "models": results,
        "per_query_retrieval": [
            {"query": row["query"], **{name: values[index] for name, values in ranks.items()}}
            for index, row in enumerate(prior["queries"])
        ],
    }
    output = run_dir / "comparison.json"
    write_json(output, comparison)
    print(json.dumps(results, ensure_ascii=False, indent=2))
    print(f"结果已保存：{output}")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage", choices=("prepare", "train", "evaluate"))
    parser.add_argument("--run_dir", type=Path, default=RUN_DIR)
    parser.add_argument("--tag", choices=(TAG, "model_hard"), default=TAG)
    args = parser.parse_args()
    run_dir = args.run_dir.resolve()
    if args.stage == "prepare":
        if args.tag != TAG:
            parser.error("model_hard 请使用 model_hard_negative_mining.py 准备训练数据")
        prepare(run_dir)
    else:
        stages = {"train": train, "evaluate": evaluate}
        stages[args.stage](run_dir, args.tag)


if __name__ == "__main__":
    main()

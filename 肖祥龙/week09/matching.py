"""加载 week08 的检查点，提供三个入口共用的推理函数。"""

import math
import sys
from pathlib import Path
from threading import Lock

from typing_extensions import TypedDict

TOOL_NAME = "match_texts"
TOOL_DESCRIPTION = "计算两段文本的语义相似度，并按模型阈值判断是否匹配。"
MODEL_NAME = "model_hard_negatives"

WEEK08 = Path(__file__).resolve().parents[1] / "week08"
BERT_DIR = WEEK08 / "pretrain_models" / "bert-base-chinese"
CHECKPOINT = (
    WEEK08 / "study" / MODEL_NAME / "outputs" / "checkpoints"
    / "biencoder_cosine_model_hard_best.pt"
)


class MatchResult(TypedDict):
    score: float
    threshold: float
    label: int
    model: str


def import_model_dependencies():
    """准备推理依赖，模型权重仍由首次有效调用加载。"""
    import torch
    from transformers import BertTokenizer

    sys.path.insert(0, str(WEEK08 / "code"))
    try:
        from common.model import BiEncoder
    finally:
        sys.path.pop(0)
    return torch, BertTokenizer, BiEncoder


class _Matcher:
    def __init__(self):
        if not CHECKPOINT.is_file():
            raise FileNotFoundError(f"找不到模型检查点：{CHECKPOINT}")
        for asset in (BERT_DIR / "config.json", BERT_DIR / "vocab.txt"):
            if not asset.is_file():
                raise FileNotFoundError(f"找不到本地 BERT 文件：{asset}")
        if not any((BERT_DIR / name).is_file() for name in ("model.safetensors", "pytorch_model.bin")):
            raise FileNotFoundError(f"找不到本地 BERT 权重：{BERT_DIR}")

        torch, BertTokenizer, BiEncoder = import_model_dependencies()
        self.torch = torch
        self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        try:
            checkpoint = torch.load(CHECKPOINT, map_location="cpu", weights_only=True)
            args = checkpoint["args"]
            self.max_length = int(args["max_length"])
            self.threshold = float(checkpoint["threshold"])
            if not -1.0 <= self.threshold <= 1.0:
                raise ValueError(f"检查点中的余弦阈值无效：{self.threshold}")

            self.tokenizer = BertTokenizer.from_pretrained(str(BERT_DIR), local_files_only=True)
            self.model = BiEncoder(
                str(BERT_DIR), pool=args["pool"], num_hidden_layers=args["num_hidden_layers"]
            )
            self.model.load_state_dict(checkpoint["state_dict"])
            self.model.to(self.device).eval()
        except Exception as exc:
            raise RuntimeError(f"在 {self.device} 加载 {CHECKPOINT} 失败：{exc}") from exc

    def match(self, sentence1: str, sentence2: str) -> MatchResult:
        with self.torch.inference_mode():
            tokens = self.tokenizer(
                [sentence1, sentence2],
                max_length=self.max_length,
                padding="max_length",
                truncation=True,
                return_tensors="pt",
            )
            inputs = {
                name: tokens[name].to(self.device)
                for name in ("input_ids", "attention_mask", "token_type_ids")
            }
            vectors = self.model.encode(**inputs)
            cosine = self.torch.nn.functional.cosine_similarity(vectors[:1], vectors[1:]).item()
        if not math.isfinite(cosine):
            raise RuntimeError("模型返回了非有限的余弦相似度")
        score = min(1.0, max(-1.0, cosine))
        return MatchResult(
            score=score, threshold=self.threshold, label=int(score >= self.threshold), model=MODEL_NAME
        )


_matcher: _Matcher | None = None
_matcher_lock = Lock()


def match_texts(sentence1: str, sentence2: str) -> MatchResult:
    """返回两段非空文本的余弦相似度和分类结果。"""
    for name, sentence in (("sentence1", sentence1), ("sentence2", sentence2)):
        if not isinstance(sentence, str) or not sentence.strip():
            raise ValueError(f"{name} 必须是非空文本")

    global _matcher
    with _matcher_lock:
        if _matcher is None:
            _matcher = _Matcher()
        return _matcher.match(sentence1, sentence2)

"""
语义相似度工具：判断两段文本是否表达同一含义。

底层复用 week08 训练好的 BiEncoder（common/model.py + week08 checkpoint），
把「批量 CSV 推理」换成「两句直接比较」，方便 Agent 在对话里调用。

模型和分词器只加载一次（懒加载 + 进程内缓存）：
首次调用要读 294MB 权重、约几秒；之后每次只有几十毫秒。
如果放进 registry 时就在顶层 import torch，会让所有 Agent 启动都白白变慢，
所以 torch / transformers 都推迟到第一次真正推理时再导入。
"""

import os
os.environ.setdefault("KMP_DUPLICATE_LIB_OK", "TRUE")

import sys
import threading
import time
from pathlib import Path

from . import messages

PROJECT_ROOT = Path(__file__).resolve().parents[1]
WEEK08_ROOT = PROJECT_ROOT.parent / "week08"
DEFAULT_CKPT = WEEK08_ROOT / "outputs" / "checkpoints" / "biencoder_cosine_best.pt"

if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

_lock = threading.Lock()
_cache: dict | None = None


def _load_model() -> dict:
    """首次调用时加载模型，之后直接复用缓存。"""
    global _cache
    if _cache is not None:
        return _cache

    with _lock:
        if _cache is not None:          # 等锁期间可能已被其他线程加载
            return _cache
        if not DEFAULT_CKPT.exists():
            raise FileNotFoundError(f"找不到 checkpoint：{DEFAULT_CKPT}")

        import io
        from contextlib import redirect_stdout

        import torch
        from transformers import BertTokenizer
        from common.model import build_biencoder

        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        ckpt = torch.load(str(DEFAULT_CKPT), map_location="cpu", weights_only=False)
        train_args = ckpt["args"]
        bert_path = train_args["bert_path"]

        tokenizer = BertTokenizer.from_pretrained(bert_path)
        # build_biencoder 会打印参数量。MCP 的 stdout 是 JSON-RPC 通道，
        # 混入普通文本会破坏协议，所以加载期间把 stdout 临时收走。
        with redirect_stdout(io.StringIO()):
            model = build_biencoder(bert_path, pool=train_args.get("pool", "mean"),
                                    num_hidden_layers=train_args.get("num_hidden_layers"))
        model.load_state_dict(ckpt["state_dict"])
        model.to(device).eval()

        _cache = {
            "torch": torch,
            "model": model,
            "tokenizer": tokenizer,
            "device": device,
            "threshold": float(ckpt.get("threshold", 0.5)),
            "max_length": int(train_args.get("max_length", 64)),
        }
        return _cache


def predict_similarity(sentence_a: str, sentence_b: str) -> dict:
    """比较两段文本，返回余弦相似度与 0/1 判定。"""
    started = time.perf_counter()
    a, b = (sentence_a or "").strip(), (sentence_b or "").strip()
    result = {"ok": False, "content": "", "error_type": None, "latency_ms": 0, "data": None}

    def _fail(content: str, error_type: str = "exec_error") -> dict:
        result.update(content=content, error_type=error_type,
                      latency_ms=int((time.perf_counter() - started) * 1000))
        return result

    for field, value in (("sentence_a", a), ("sentence_b", b)):
        if not value:
            return _fail(messages.param_block(
                "predict_similarity", field, "非空文本", value,
                example="sentence_a=今天天气很好，sentence_b=今天的天气不错"))

    try:
        c = _load_model()
    except Exception as e:
        return _fail(messages.fail_block(
            "相似度", f"模型加载失败：{type(e).__name__}: {e}",
            next_steps=["确认 week08/outputs/checkpoints 与 week08/roberta 仍在原位置",
                        "仍失败就检查 torch / transformers 是否安装"]))

    try:
        torch = c["torch"]
        batch = c["tokenizer"]([a, b], padding=True, truncation=True,
                               max_length=c["max_length"], return_tensors="pt")
        batch = {k: v.to(c["device"]) for k, v in batch.items()}
        with torch.no_grad():
            embs = c["model"].encode(**batch)      # 已 L2 归一化，点积即余弦
            sim = float((embs[0] * embs[1]).sum().item())
    except Exception as e:
        return _fail(messages.fail_block(
            "相似度", f"推理失败：{type(e).__name__}: {e}",
            next_steps=["检查两段文本是否为空或超长", "仍失败就换用其他工具"]))

    threshold = c["threshold"]
    pred = int(sim >= threshold)
    elapsed = int((time.perf_counter() - started) * 1000)

    result.update(
        ok=True,
        content=messages.ok_block(
            "文本相似度",
            f"相似度 {sim:.4f}，判定：{'相似' if pred else '不相似'}（阈值 {threshold:.2f}）",
            items=[f"句子A {a[:50]}", f"句子B {b[:50]}", f"prediction {pred}"],
            source="BiEncoder（week08 训练权重）",
            as_of=messages.now_str(),
            note="这是模型打分，不是事实判断；阈值可按业务场景调整。",
        ),
        latency_ms=elapsed,
        data={
            "sentence_a": a,
            "sentence_b": b,
            "similarity": round(sim, 4),
            "threshold": threshold,
            "prediction": pred,
        },
    )
    return result

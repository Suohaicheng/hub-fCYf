"""
项目路径与基模注册表

作业要求「可以使用不同基模」，所以把基模做成一张注册表：
  alias  →  目录名 + 元信息（来源 / 预训练方式），训练脚本只需要 --model bert。
换模型只需要改 --model，不用改代码；报告里也直接读这张表生成模型说明。

三个基模都是 12 层 / 768 隐层 / 12 头 / 词表 21128 的 BERT 结构，
差别只在「预训练权重」——这是最干净的换基模对比（结构、词表、超参全部不变）。
"""

from pathlib import Path

# homework/ 目录（本文件在 homework/common/paths.py）
ROOT = Path(__file__).resolve().parents[1]
DATA_DIR = ROOT / "data"
MODEL_DIR = ROOT / "models"
OUTPUT_DIR = ROOT / "outputs"
CKPT_DIR = OUTPUT_DIR / "checkpoints"
LOG_DIR = OUTPUT_DIR / "logs"
RESULT_DIR = OUTPUT_DIR / "results"
FIGURE_DIR = OUTPUT_DIR / "figures"
CACHE_DIR = OUTPUT_DIR / "cache"

# ── 基模注册表 ────────────────────────────────────────────────────────────
# alias 用作命令行参数、日志名与报告表格里的短名。
MODELS = {
    "bert": {
        "dir": "bert-base-chinese",
        "name": "bert-base-chinese",
        "source": "Google（本地权重）",
        "pretrain": "中文维基百科 · 字级 MLM（21128 词表）",
        "note": "课程基线基模",
    },
    "roberta": {
        "dir": "chinese-roberta-wwm-ext",
        "name": "hfl/chinese-roberta-wwm-ext",
        "source": "HFL · 本地权重",
        "pretrain": "维基+百科+新闻+社区问答 ≈5.4B tokens · 全词掩码 + 动态 masking",
        "note": "同结构、更强预训练",
    },
    "macbert": {
        "dir": "chinese-macbert-base",
        "name": "hfl/chinese-macbert-base",
        "source": "HFL · hf-mirror 下载",
        "pretrain": "MacBERT · MLM as correction（纠错式掩码）",
        "note": "同结构、换预训练目标",
    },
}

# 下载兜底：本地找不到权重时提示用哪个仓库
_HF_REPOS = {
    "bert": "google-bert/bert-base-chinese",
    "roberta": "hfl/chinese-roberta-wwm-ext",
    "macbert": "hfl/chinese-macbert-base",
}


def _has_weights(path: Path) -> bool:
    """目录里必须有真实权重文件才算模型（防止拿到半下载的空目录）"""
    if not path.is_dir():
        return False
    return any(path.glob("*.safetensors")) or (path / "pytorch_model.bin").exists()


def resolve_model(name_or_path: str) -> Path:
    """
    把 --model 的参数解析成本地目录。

    支持三种写法：
      1. alias：bert / roberta / macbert          → homework/models/<dir>
      2. 目录名：bert-base-chinese                 → homework/models/同名目录
      3. 绝对/相对路径：/path/to/model             → 原样使用（要求目录里有权重）
    """
    p = Path(name_or_path).expanduser()

    # 3. 直接是路径
    if p.is_dir() and _has_weights(p):
        return p.resolve()

    # 1. alias
    if name_or_path in MODELS:
        d = MODEL_DIR / MODELS[name_or_path]["dir"]
        if _has_weights(d):
            return d
        repo = _HF_REPOS[name_or_path]
    else:
        # 2. 目录名
        d = MODEL_DIR / name_or_path
        if _has_weights(d):
            return d
        repo = name_or_path

    raise FileNotFoundError(
        f"找不到基模：{name_or_path}（已查找 {MODEL_DIR}）\n"
        f"两种解决办法：\n"
        f"  1) 把权重放到 {MODEL_DIR}/{name_or_path}/（需含 pytorch_model.bin + vocab.txt）\n"
        f"  2) 走镜像下载：\n"
        f"     HF_ENDPOINT=https://hf-mirror.com python -c \"from huggingface_hub import snapshot_download as d; "
        f"d('{repo}', local_dir='models/{name_or_path}')\"\n"
    )


def model_display(alias: str) -> str:
    """报告里用的展示名"""
    return MODELS.get(alias, {}).get("name", alias)


if __name__ == "__main__":
    for alias in MODELS:
        try:
            print(f"{alias:8s} -> {resolve_model(alias)}")
        except FileNotFoundError as e:
            print(f"{alias:8s} -> 缺失（{e.args[0].splitlines()[0]}）")

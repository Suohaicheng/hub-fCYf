import os, sys, time, json
os.environ.setdefault("HF_HUB_ENABLE_HF_TRANSFER", "0")
from pathlib import Path
from huggingface_hub import snapshot_download

TARGETS = [
    ("Qwen/Qwen3-Embedding-0.6B", r"D:\AI_learn\Model\Qwen3-Embedding-0.6B"),
    ("Langboat/mengzi-bert-base-fin", r"D:\AI_learn\Model\mengzi-bert-base-fin"),
]
endpoints = [None, "https://hf-mirror.com"]
log = Path("experiments/v4/download.log")
log.parent.mkdir(parents=True, exist_ok=True)

def w(msg):
    line = f"[{time.strftime('%H:%M:%S')}] {msg}"
    print(line, flush=True)
    with open(log, "a", encoding="utf-8") as fh:
        fh.write(line + "\n")

for repo, dst in TARGETS:
    if Path(dst).exists() and any(Path(dst).glob("config.json")):
        w(f"SKIP {repo} -> {dst} 已存在")
        continue
    ok = False
    for ep in endpoints:
        if ep:
            os.environ["HF_ENDPOINT"] = ep
        try:
            w(f"START {repo} endpoint={ep or 'default'} -> {dst}")
            snapshot_download(repo_id=repo, local_dir=dst, revision="main",
                              ignore_patterns=["*.md", "*.gitattributes", "*.png", "*.jpg"])
            w(f"OK {repo}")
            ok = True
            break
        except Exception as exc:
            w(f"FAIL {repo} endpoint={ep or 'default'}: {type(exc).__name__}: {str(exc)[:300]}")
    if not ok:
        w(f"GIVE_UP {repo}")
w("ALL DONE")

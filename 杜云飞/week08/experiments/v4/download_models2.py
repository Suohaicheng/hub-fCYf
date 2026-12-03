import os, sys, time
os.environ["HTTPS_PROXY"] = "http://127.0.0.1:7897"
os.environ["HTTP_PROXY"] = "http://127.0.0.1:7897"
from pathlib import Path
from huggingface_hub import snapshot_download

TARGETS = [
    ("Qwen/Qwen3-Embedding-0.6B", r"D:\AI_learn\Model\Qwen3-Embedding-0.6B"),
    ("Langboat/mengzi-bert-base-fin", r"D:\AI_learn\Model\mengzi-bert-base-fin"),
]
log = Path("experiments/v4/download2.log")
def w(m):
    line = f"[{time.strftime('%H:%M:%S')}] {m}"
    print(line, flush=True)
    open(log, "a", encoding="utf-8").write(line + "\n")

for repo, dst in TARGETS:
    if Path(dst, "config.json").exists():
        w(f"SKIP {repo}"); continue
    for ep in (None, "https://hf-mirror.com"):
        if ep: os.environ["HF_ENDPOINT"] = ep
        try:
            w(f"START {repo} ep={ep or 'default'}")
            snapshot_download(repo_id=repo, local_dir=dst, revision="main",
                              ignore_patterns=["*.md", "*.gitattributes", "*.png", "*.jpg"])
            w(f"OK {repo}"); break
        except Exception as e:
            w(f"FAIL {repo} ep={ep or 'default'}: {type(e).__name__}: {str(e)[:200]}")
w("ALL DONE")

"""用真实数据标定搜索用的 high/low：正例分布 vs 负例分布。"""
import json, random, sys
from pathlib import Path
import numpy as np, torch, torch.nn.functional as F
sys.path.insert(0, str(Path(__file__).resolve().parent))
sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "src"))
from model import build_crossencoder
from transformers import BertTokenizer

ROOT = Path(__file__).resolve().parent.parent
BERT = "D:/AI_learn/Model/bert-base-chinese"
CE = ROOT / "experiments/v2/runs/b1-ce-s2024/ckpt/crossencoder_best.pt"
rows = [json.loads(l) for l in open(ROOT / "data/afqmc/validation.jsonl", encoding="utf-8") if l.strip()]
rng = random.Random(0)
pos = [(r["sentence1"], r["sentence2"]) for r in rows if int(r["label"]) == 1]
pos = rng.sample(pos, 300)
docs = [r["sentence2"] for r in rows]
neg = [(r["sentence1"], rng.choice(docs)) for r in rng.sample(rows, 300)]
neg = [(a, b) for a, b in neg if a != b]
tok = BertTokenizer.from_pretrained(BERT)
ck = torch.load(CE, map_location="cpu", weights_only=False)
dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
m = build_crossencoder(BERT, num_hidden_layers=(ck.get("args", {}) or {}).get("num_hidden_layers", 4))
m.load_state_dict(ck["state_dict"]); m.to(dev).eval()

@torch.no_grad()
def score(pairs, bs=64):
    out = []
    for i in range(0, len(pairs), bs):
        b = pairs[i:i+bs]
        e = tok([x[0] for x in b], [x[1] for x in b], padding=True, truncation=True,
                max_length=128, return_tensors="pt").to(dev)
        out.extend(torch.softmax(m(e["input_ids"], e["attention_mask"], e["token_type_ids"]), -1)[:, 1].cpu().tolist())
    return np.array(out)

sp, sn = score(pos), score(nn) if False else score(neg)
print("正例分位:", {p: round(float(np.percentile(sp, p)), 3) for p in (5, 10, 25, 50)})
print("负例分位:", {p: round(float(np.percentile(sn, p)), 3) for p in (50, 90, 95, 99)})
print("建议: high = 正例10分位 =", round(float(np.percentile(sp, 10)), 2),
      " low = 负例99分位 =", round(float(np.percentile(sn, 99)), 2))
json.dump({"pos_pct": {p: float(np.percentile(sp, p)) for p in (5,10,25,50)},
           "neg_pct": {p: float(np.percentile(sn, p)) for p in (50,90,95,99)},
           "suggest_high": float(np.percentile(sp, 10)),
           "suggest_low": float(np.percentile(sn, 99))},
          open(ROOT / "search/threshold_calibration.json", "w", encoding="utf-8"), ensure_ascii=False, indent=2)

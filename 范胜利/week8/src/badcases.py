"""Bad case 分析：挑出最"自信地错"的句对，输出 outputs/report/badcases.md

用法：python src/badcases.py --run cross_bert4L_10k --topn 12
"""
from __future__ import annotations

import argparse
import csv
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--run", default="cross_bert4L_10k")
    ap.add_argument("--topn", type=int, default=12)
    args = ap.parse_args()

    d = ROOT / "outputs" / "runs" / args.run
    res = json.load(open(d / "metrics.json", encoding="utf-8"))
    th = res["threshold"]
    rows = list(csv.DictReader(open(d / "val_preds.csv", encoding="utf-8")))

    fn = [r for r in rows if r["label"] == "1" and float(r["prob"]) < th]      # 漏召
    fp = [r for r in rows if r["label"] == "0" and float(r["prob"]) >= th]     # 误召
    fn.sort(key=lambda r: float(r["prob"]))          # 最像"不匹配"的正例
    fp.sort(key=lambda r: float(r["prob"]), reverse=True)  # 最像"匹配"的负例

    lines = [f"# Bad case 分析（{args.run}，阈值 T={th:.2f}）", "",
             f"- 验证集漏召（真匹配判为不匹配）：{len(fn)} 对",
             f"- 验证集误召（不匹配判为匹配）：{len(fp)} 对", "",
             "## 最自信的漏召（label=1）", "",
             "| # | sentence1 | sentence2 | P(匹配) |", "|---|---|---|---|"]
    for i, r in enumerate(fn[:args.topn], 1):
        lines.append(f"| {i} | {r['sentence1']} | {r['sentence2']} | {float(r['prob']):.3f} |")
    lines += ["", "## 最自信的误召（label=0）", "",
              "| # | sentence1 | sentence2 | P(匹配) |", "|---|---|---|---|"]
    for i, r in enumerate(fp[:args.topn], 1):
        lines.append(f"| {i} | {r['sentence1']} | {r['sentence2']} | {float(r['prob']):.3f} |")

    out = ROOT / "outputs" / "report" / f"badcases_{args.run}.md"
    out.write_text("\n".join(lines) + "\n", encoding="utf-8")
    (ROOT / "outputs" / "report" / "badcases.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    print("\n".join(lines[:12]))
    print("saved →", out)


if __name__ == "__main__":
    main()

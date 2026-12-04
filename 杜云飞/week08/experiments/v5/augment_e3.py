"""E3：正例增强 v2（规则我手写，逐条加语境约束 + 病句检查 + 限量）。

第一版的问题（已修）：
  1. 单字面替换不看语境 -> 出现"不可不可以""不可以使用吗花呗"这类病句
  2. 26 条规则全开 -> 新正例 19,123 条（+181%），正例占比 31%→55.5%，把"增强"变成"改先验"
本版：
  · 只保留 8 条高精度规则（动词锚定 / 无歧义词）
  · 替换后做病句与重复检查（不不可、不能不能、吗吗、的的、连续标点）
  · 只取候选的 30%（随机、固定种子），把正例占比控制在 31%→36.6%
  · 生成样本抽样打印，供人工抽查
"""
from __future__ import annotations
import json, random, re
from collections import Counter
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent.parent
rng = random.Random(42)

# (正则, 替换, 名字)；只用"等价且语法位置稳定"的替换
RULES = [
    (re.compile(r"怎么(?=[用开还查看办弄申请操作借付]|才能|样)"), "如何", "怎么->如何"),
    (re.compile(r"为什么"), "为啥", "为什么->为啥"),
    (re.compile(r"还款"), "还钱", "还款->还钱"),
    (re.compile(r"额度"), "限额", "额度->限额"),
    (re.compile(r"逾期"), "超期", "逾期->超期"),
    (re.compile(r"开通"), "开启", "开通->开启"),
    (re.compile(r"什么时候"), "啥时候", "什么时候->啥时候"),
    (re.compile(r"手续费"), "费用", "手续费->费用"),
]
BAD = ["不不可", "不能不能", "吗吗", "的的", "了了", "，，", "。。", "如何是"]


def norm(s):
    return re.sub(r"[\s，。？！、,.?!*]+", "", s).lower()


def main():
    src = ROOT / "data/afqmc"
    rows = [json.loads(l) for l in open(src / "train.jsonl", encoding="utf-8") if l.strip()]
    seen = {(norm(r["sentence1"]), norm(r["sentence2"])) for r in rows}
    neg = {(norm(r["sentence1"]), norm(r["sentence2"])) for r in rows if int(r["label"]) == 0}
    neg |= {(b, a) for a, b in neg}

    cand = []
    per_rule = Counter()
    for r in rows:
        if int(r["label"]) != 1:
            continue
        s1, s2 = r["sentence1"], r["sentence2"]
        for rx, rep, name in RULES:
            for which in ("s2", "s1"):
                base = s2 if which == "s2" else s1
                if not rx.search(base):
                    continue
                alt = rx.sub(rep, base, count=1)
                if alt == base or any(b in alt for b in BAD):
                    continue
                a, b = (s1, alt) if which == "s2" else (alt, s2)
                key = (norm(a), norm(b))
                if key in seen or key in neg or key[0] == key[1]:
                    continue
                seen.add(key)
                cand.append({"sentence1": a, "sentence2": b, "label": 1, "aug_from": name})
                per_rule[name] += 1

    pos0 = sum(1 for r in rows if int(r["label"]) == 1)
    keep_n = int(pos0 * 0.30)
    rng.shuffle(cand)
    new_rows = cand[:keep_n]
    out = rows + new_rows

    dst = ROOT / "data/afqmc_aug"
    dst.mkdir(parents=True, exist_ok=True)
    with open(dst / "train.jsonl", "w", encoding="utf-8") as fh:
        for r in out:
            fh.write(json.dumps({k: v for k, v in r.items() if k != "aug_from"}, ensure_ascii=False) + "\n")
    for name in ("validation.jsonl", "test.jsonl"):
        (dst / name).write_text((src / name).read_text(encoding="utf-8"), encoding="utf-8")

    info = {"orig_rows": len(rows), "orig_pos": pos0,
            "candidates": len(cand), "kept": len(new_rows),
            "aug_ratio": round(len(new_rows) / pos0 * 100, 1),
            "final_rows": len(out),
            "final_pos_rate": round(sum(1 for r in out if int(r["label"]) == 1) / len(out) * 100, 2),
            "per_rule": per_rule.most_common(),
            "note": "8 条高精度规则 + 病句检查 + 限量 30%；验证集未动"}
    (dst / "FIXINFO.json").write_text(json.dumps(info, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps({k: v for k, v in info.items() if k != "per_rule"}, ensure_ascii=False, indent=2))
    print("rules:", per_rule.most_common())
    print("\n抽查 15 条：")
    for r in new_rows[:15]:
        print(f'  [{r["aug_from"]}] {r["sentence1"]}  ||  {r["sentence2"]}')


if __name__ == "__main__":
    main()

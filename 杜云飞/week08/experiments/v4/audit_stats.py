import csv, json
from collections import Counter
rows = list(csv.DictReader(open("experiments/v4/audit/list.csv", encoding="utf-8-sig")))
j = json.load(open("experiments/v4/audit/judged.json", encoding="utf-8"))
# 输出逐条审计表
with open("experiments/v4/audit/judged.csv","w",encoding="utf-8-sig",newline="") as fh:
    w=csv.DictWriter(fh,fieldnames=["audit_id","split","kind","sim","label","judge","verdict","s1","s2"])
    w.writeheader()
    for r in rows:
        g=j.get(r["audit_id"],"")
        verdict = {"1":"应改为1","0":"应改为0","ok":"标注正确","u":"拿不准"}.get(g,"")
        w.writerow({**{k:r[k] for k in ("audit_id","split","kind","sim","label","s1","s2")},"judge":g,"verdict":verdict})
def rate(sel):
    c=Counter(sel); n=len(sel)
    return {k:(v,round(v/n*100,1)) for k,v in c.items()}, n
for split in ("train","val"):
    for kind in ("FP","FN"):
        sub=[r for r in rows if r["split"]==split and r["kind"]==kind]
        if not sub: continue
        rr,n=rate([j[r["audit_id"]] for r in sub])
        print(f"{split}-{kind}: n={n} {dict(sorted(rr.items()))}")
# 分档（FP 按 sim）
fp=[r for r in rows if r["split"]=="train" and r["kind"]=="FP"]
for lo,hi in ((0.98,1.01),(0.95,0.98),(0.92,0.95),(0.88,0.92),(0.79,0.88)):
    sub=[r for r in fp if lo<=float(r["sim"])<hi]
    if sub: print(f"  train-FP sim[{lo},{hi}): n={len(sub)} judge={dict(sorted(Counter(j[r['audit_id']] for r in sub).items()))}")
fn=[r for r in rows if r["split"]=="train" and r["kind"]=="FN"]
for lo,hi in ((0.0,0.3),(0.3,0.4),(0.4,0.5),(0.5,0.6),(0.6,0.8)):
    sub=[r for r in fn if lo<=float(r["sim"])<hi]
    if sub: print(f"  train-FN sim[{lo},{hi}): n={len(sub)} judge={dict(sorted(Counter(j[r['audit_id']] for r in sub).items()))}")

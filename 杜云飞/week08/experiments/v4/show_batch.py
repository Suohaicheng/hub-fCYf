import csv, sys
lo, hi = int(sys.argv[1]), int(sys.argv[2])
rows = list(csv.DictReader(open("experiments/v4/audit/list.csv", encoding="utf-8-sig")))
for r in rows[lo-1:hi]:
    print(f'{r["audit_id"]}|{r["kind"]}|{float(r["sim"]):.3f}|{r["s1"]}|{r["s2"]}')

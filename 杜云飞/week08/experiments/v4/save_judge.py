import json, sys
from pathlib import Path
batch = json.loads(Path(sys.argv[1]).read_text(encoding="utf-8"))
p = Path("experiments/v4/audit/judged.json")
cur = json.loads(p.read_text(encoding="utf-8")) if p.exists() else {}
cur.update(batch)
p.write_text(json.dumps(cur, ensure_ascii=False, indent=0), encoding="utf-8")
print("total judged:", len(cur))

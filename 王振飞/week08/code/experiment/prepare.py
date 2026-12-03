from pathlib import Path
import random, json, shutil
root=Path(__file__).resolve().parents[1]
for dataset, filename in [('lcqmc','train_sample_30k.jsonl'),('bq_corpus','train_sample_10k.jsonl')]:
    source=root/'data'/dataset
    dest=root/'experiment'/'data'/dataset
    dest.mkdir(parents=True,exist_ok=True)
    rows=(source/filename).read_text(encoding='utf-8').splitlines()
    if len(rows)>10000:
        rows=random.Random(42).sample(rows,10000)
    (dest/'train.jsonl').write_text('\n'.join(rows)+'\n',encoding='utf-8')
    for split in ['validation','test']:
        shutil.copyfile(source/(split+'.jsonl'),dest/(split+'.jsonl'))
    for split in ['train','validation','test']:
        items=[json.loads(x) for x in (dest/(split+'.jsonl')).read_text(encoding='utf-8').splitlines()]
        labels={str(k):sum(int(x['label'])==k for x in items) for k in [0,1]}
        assert sum(labels.values())==len(items)
        print(dataset, split, len(items), labels)

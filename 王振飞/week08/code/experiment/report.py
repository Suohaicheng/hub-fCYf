from pathlib import Path
from datetime import datetime
import json

ROOT = Path(__file__).resolve().parents[1]
LOG = ROOT / 'outputs' / 'logs'
DATA = ROOT / 'experiment' / 'data'

def read(path):
    return json.loads(path.read_text(encoding='utf-8'))

def counts(dataset, split):
    labels = [int(json.loads(line)['label']) for line in (DATA/dataset/(split+'.jsonl')).read_text(encoding='utf-8').splitlines()]
    return len(labels), sum(labels)

records = []
for ds in ('bq_corpus', 'lcqmc'):
    for arch in ('biencoder_cosine', 'crossencoder'):
        train = read(LOG/f'{arch}_{ds}_train.json')
        evaluation = read(LOG/f'{arch}_{ds}_test_eval.json')
        assert train['finished'] and evaluation['split'] == 'test'
        if arch == 'biencoder_cosine':
            assert evaluation['threshold_source'] == 'checkpoint'
        records.append((ds,arch,train,evaluation))

out = ['# 第八周：文本匹配双塔与交叉编码器对比实验', '', f'生成时间：{datetime.now():%Y-%m-%d %H:%M}。', '', '## 一、实验目标', '', '使用老师提供的两个新数据集训练 BiEncoder 和 CrossEncoder，比较同一数据集上的匹配效果，并分析两个结构的应用场景。', '', '## 二、数据和实验设置', '', 'LCQMC 为通用中文问句匹配数据；BQ Corpus 为金融领域问句匹配数据。两个数据集均来自老师提供的文件。LCQMC 从老师提供的 3 万条训练样本中使用随机种子 42 抽取 1 万条，BQ 使用提供的全部 1 万条。训练样本数一致，但标签比例和数据内容不同。', '', '| 数据集 | 划分 | 条数 | 正例数 | 正例占比 |', '|---|---|---:|---:|---:|']
for ds in ('bq_corpus','lcqmc'):
    for split in ('train','validation','test'):
        n,p=counts(ds,split);out.append(f'| {ds} | {split} | {n:,} | {p:,} | {p/n:.2%} |')
a=records[0][2]['args']; env=records[0][2]['env']
out += ['', f"四组实验均使用本地 bert-base-chinese 的前 {a['num_hidden_layers']} 层，训练 {a['epochs']} 轮，批大小 {a['batch_size']}，学习率 {a['lr']}，随机种子 {a['seed']}。环境：{env.get('gpu','CPU')}，PyTorch {env.get('torch','')}，Transformers {env.get('transformers','')}。BiEncoder 使用 mean pooling 和 CosineEmbeddingLoss；CrossEncoder 使用交叉熵。BiEncoder 单句最大长度 64，CrossEncoder 句对最大长度 128。", '', '每轮使用各自验证集的 weighted F1 选择最佳 checkpoint；BiEncoder 同时在验证集搜索余弦阈值。测试时直接读取训练保存的阈值，不在测试集调参。CrossEncoder 使用分类概率最大的类别。以下结果来自单独的测试集；但原数据划分存在少量重复句对，详见实验分析。', '', '## 三、测试结果', '', '| 数据集 | 模型 | Accuracy | F1 weighted | F1 正例 | 最佳轮次 | 训练耗时（秒） | 阈值 |', '|---|---|---:|---:|---:|---:|---:|---:|']
for ds,arch,t,e in records:
    m=e['metrics']; threshold=f"{m['threshold']:.2f}" if 'threshold' in m else '—'
    out.append(f"| {ds} | {'BiEncoder' if arch.startswith('bi') else 'CrossEncoder'} | {m['accuracy']:.4f} | {m['f1_weighted']:.4f} | {m['f1_pos']:.4f} | {t['best_epoch']} | {t['train_elapsed_s']:.1f} | {threshold} |")
out += ['', '## 四、实验分析', '']
for ds in ('bq_corpus','lcqmc'):
    bi=next(e['metrics'] for d,a,t,e in records if d==ds and a.startswith('bi'))
    cross=next(e['metrics'] for d,a,t,e in records if d==ds and a=='crossencoder')
    diff=cross['f1_weighted']-bi['f1_weighted']; pdiff=cross['f1_pos']-bi['f1_pos']
    out.append(f"- {ds}：CrossEncoder 相比 BiEncoder，weighted F1 {'高' if diff>=0 else '低'} {abs(diff)*100:.2f} 个百分点；正例 F1 {'高' if pdiff>=0 else '低'} {abs(pdiff)*100:.2f} 个百分点。")
out += ['', 'BiEncoder 对两句分别编码，候选文本向量可以提前计算，适合大规模召回；CrossEncoder 把句对一起输入，让两句充分交互，适合对少量候选进行精排。模型结构、损失函数、阈值和最大输入长度共同影响结果，因此以上差异不能单独归因于某一个因素。', '', '按无序句对精确匹配检查，BQ 的训练/验证、训练/测试分别重合 1 对，验证/测试重合 0 对；LCQMC 分别重合 14、6、7 对。实验沿用原始划分，少量重合可能使测试结果略显乐观。不同数据集的样本分布、难度和标注标准不同，不能直接用跨数据集的分数判断哪一个数据集或模型更好。此处每组只有一次随机种子实验，也没有实测线上吞吐和召回指标；结论属于本配置下的分类实验观察。', '', '老师已有的 AFQMC 日志使用 AFQMC 验证集、不同训练数据量和批大小，且教师机器不同；可以作为课堂历史参考，不能与本次测试集结果直接排名。', '', '## 五、复现与产物', '', '在项目根目录运行 `experiment/run.ps1`。脚本准备数据、训练四组模型、评估测试集，并生成本报告。训练日志与评测 JSON 位于 `outputs/logs/`，模型权重位于 `outputs/checkpoints/`。重复运行会覆盖本实验同名产物。', '']
path=ROOT/'experiment'/'实验报告.md';path.write_text('\n'.join(out),encoding='utf-8');print(path)

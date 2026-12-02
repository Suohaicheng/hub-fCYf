# tools/ —— 数据下载与探索

**一句话定位**：把数据搞进来、先看清楚数据长什么样，再谈建模。

| 脚本 | 职责 | 命令 |
|---|---|---|
| `download_data.py` | 下载 AFQMC / LCQMC / BQ Corpus 三个中文句对数据集 | `python tools/download_data.py` |
| `explore_data.py` | 数据统计 + 4 张分布图（长度、标签、长度差、token 数） | `python tools/explore_data.py` |
| `mine_hard_negatives.py` | 用训好的 BiEncoder 召回 Top-K，挖掘 CrossEncoder 难负例 | `python tools/mine_hard_negatives.py --ckpt outputs/checkpoints/biencoder_cosine_best.pt` |

> **本项目的数据已经落盘在 `data/` 下**（afqmc / lcqmc / bq_corpus 各含 train/validation/test.jsonl），
> 正常情况下**不需要再跑 `download_data.py`**。它保留是为了学生换机器/重建环境时能复现。

## 为什么"先探索数据"这一步不能跳

1. **max_length 该设多少？** 看 token 长度分布：
   AFQMC 句子均值 13.4 字，`max_length=64` 已覆盖 99.9% —— 所以 BiEncoder 用 64、CrossEncoder 拼接后用 128。
   不探索就拍一个 512，训练会慢好几倍还没收益。
2. **类别有多不均衡？** AFQMC 正例只占 31%。
   这直接决定了：要用 F1(正例) 而不只看 Acc、训练集要做正负平衡采样、checkpoint 要按什么指标挑。
3. **有没有"长度捷径"？** 如果正负样本的长度分布差异很大，模型可能学会"长句判不相似"这种
   与语义无关的捷径，指标虚高。`length_diff_distribution.png` 就是查这个的。

## 产物

`outputs/figures/` 下四张图：

| 图 | 看什么 |
|---|---|
| `label_distribution.png` | 正负比（31:69） |
| `char_length_distribution.png` | 字符长度分布（决定 max_length） |
| `token_length_distribution.png` | BERT token 数分布（含 [CLS]/[SEP]） |
| `length_diff_distribution.png` | 正负样本内的长度差分布（查长度捷径） |

## 依赖

```bash
pip install datasets matplotlib transformers
```

- `download_data.py` 用 HuggingFace 的 **parquet 版数据集仓库**（`clue/afqmc`、`C-MTEB/LCQMC`、
  `FinanceMTEB/bq_corpus`），因为 `datasets 4.0` 已经移除了对 dataset script 的支持。
- BQ Corpus 的 HF 仓库没有 train split，脚本按 8:1:1 对 test split 随机切分（seed 固定 42）。
- 下载大文件若卡住（0 字节），换镜像源或改用根目录的并行下载器，别反复重试。

## 难负例挖掘（BiEncoder → CrossEncoder 级联）

`mine_hard_negatives.py` 用训好的 BiEncoder 在**训练集内部**检索 Top-K，剔除正例与近似重复句后，
把「很像但不是正例」的句子作为难负例，和原始训练集合并输出到新目录：

```bash
python tools/mine_hard_negatives.py \
    --ckpt outputs/checkpoints/biencoder_cosine_best.pt \
    --data_dir data/bq_corpus --out_dir data/bq_corpus_hard \
    --top_k 30 --hard_per_query 3

# 输出目录可直接用于 CrossEncoder 训练
python crossencoder/train.py --data_dir data/bq_corpus_hard --epochs 3 \
    --num_hidden_layers 4 --batch_size 32 --seed 42
```

产物：`train.jsonl`（原始 + 难负例）、`hard_negatives.jsonl`、`mine_stats.json`，
以及复制过来的 `validation.jsonl` / `test.jsonl`。注意候选库只来自训练集，避免验证集泄漏。

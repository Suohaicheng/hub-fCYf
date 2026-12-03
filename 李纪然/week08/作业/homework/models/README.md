# models/ 说明：三个基模

三个模型**结构完全一致**（12 层 / 768 隐层 / 12 头 / 21128 词表，均 `model_type=bert`），
唯一变量是预训练权重 —— 这是最干净的「换基模」对比：数据、切分、超参、层数都不动。

| 目录 | HF 名称 | 来源 | 预训练方式 | 大小 |
|---|---|---|---|---:|
| `bert-base-chinese/` | `bert-base-chinese` | Google | 中文维基 · 字级 MLM | 393 MB |
| `chinese-roberta-wwm-ext/` | `hfl/chinese-roberta-wwm-ext` | HFL | 维基+百科+新闻+社区问答 ≈5.4B tokens · 全词掩码 + 动态 masking | 393 MB |
| `chinese-macbert-base/` | `hfl/chinese-macbert-base` | HFL | MacBERT · MLM as correction（纠错式掩码） | 393 MB |

训练脚本里用 alias 指定基模，不需要写长路径：

```bash
python train_biencoder.py --model bert      # 课程基线
python train_biencoder.py --model roberta   # 换更强的预训练
python train_biencoder.py --model macbert   # 换预训练目标
```

## 权重从哪来 / 丢了怎么补

课程包里没有随包分发权重。缺哪个就下哪个（hf-mirror 镜像，单文件约 411 MB）：

```bash
cd homework
export HF_ENDPOINT=https://hf-mirror.com
python -c "from huggingface_hub import snapshot_download as d; d('hfl/chinese-macbert-base', local_dir='models/chinese-macbert-base')"
```

或直接 curl 六个文件（config.json / vocab.txt / tokenizer.json /
tokenizer_config.json / special_tokens_map.json / pytorch_model.bin）：

```bash
mkdir -p models/chinese-macbert-base && cd models/chinese-macbert-base
for f in config.json vocab.txt tokenizer.json tokenizer_config.json special_tokens_map.json pytorch_model.bin; do
  curl -L -o "$f" "https://hf-mirror.com/hfl/chinese-macbert-base/resolve/main/$f"
done
```

目录里必须有 `pytorch_model.bin`（或 `*.safetensors`）才会被 `common/paths.py` 认作模型；
半下载的空目录会直接报错，不会静默回退到联网。

> 作业提交时 `models/` 可以不带上（约 1.2 GB），按上面命令重新下载即可；
> `common/paths.py` 会给出明确提示。

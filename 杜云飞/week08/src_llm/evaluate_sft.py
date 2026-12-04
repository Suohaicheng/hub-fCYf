#region 0. 文件说明与依赖导入
"""
加载 SFT checkpoint（LoRA / 全量微调），在验证集上评估文本匹配 Accuracy / F1，
与 BiEncoder / CrossEncoder / LLM API 多方对比

教学重点：
  1. 生成式文本匹配的评估：generate → 解析"相似"/"不相似" → 与 gold label 比较
  2. 与 BERT 方案（判别式）使用相同指标（Accuracy + F1），直接横向可比
  3. LoRA 自动识别：目录含 adapter_config.json → LoRA，否则 → 全量

使用方式：
  python evaluate_sft.py                              # 评估 LoRA（默认）
  python evaluate_sft.py --ckpt_dir ../outputs/sft_full_ckpt  # 评估全量微调
  python evaluate_sft.py --demo                       # 5 条示例快速演示

依赖：
  pip install torch transformers peft scikit-learn
"""

import os
import argparse
import json
import random
import time
from pathlib import Path

import torch
from sklearn.metrics import accuracy_score, f1_score, classification_report

# 规避部分环境下的 OpenMP 重复加载库冲突
os.environ.setdefault("KMP_DUPLICATE_LIB_OK", "TRUE")

# peft 为可选依赖：只有评估 LoRA adapter 时才必须
try:
    from peft import PeftModel
    PEFT_AVAILABLE = True
except ImportError:
    PEFT_AVAILABLE = False

from transformers import AutoTokenizer, AutoModelForCausalLM
#endregion

#region 1. 全局路径与提示词配置
ROOT        = Path(__file__).parent.parent
DATA_DIR    = ROOT / "data" / "afqmc"
MODEL_PATH  = ROOT.parent.parent / "pretrain_models" / "Qwen2-0.5B-Instruct"
ADAPTER_DIR = ROOT / "outputs" / "sft_adapter"
LOG_DIR     = ROOT / "outputs" / "logs"

# 系统提示词：固定输出空间，便于后续解析为 0/1
SYSTEM_PROMPT = (
    "你是一个语义匹配助手。判断两句话语义是否相同，"
    "只输出【相似】或【不相似】，不要输出其他内容。"
)
#endregion


# ══════════════════════════════════════════════════════════════════════════════
# 模型加载
# ══════════════════════════════════════════════════════════════════════════════
#region 2. 模型加载 【函数:load_model(model_path,ckpt_dir,device),return (model,tokenizer)】
def load_model(model_path: str, ckpt_dir: str, device: torch.device):
    """加载 SFT checkpoint 并返回 (model, tokenizer)；自动识别 LoRA 与全量微调。"""
    ckpt_path = Path(ckpt_dir)                         # checkpoint 目录对象，便于探测文件
    is_lora   = (ckpt_path / "adapter_config.json").exists()  # 含 adapter_config.json 即视为 LoRA

    if is_lora:
        if not PEFT_AVAILABLE:
            raise ImportError("加载 LoRA adapter 需要 peft 库：pip install peft>=0.14.0")
        print(f"检测到 LoRA adapter，加载 base model: {model_path}")
        # 加载 base model 的 tokenizer 与模型权重
        tokenizer  = AutoTokenizer.from_pretrained(
            str(Path(model_path).resolve()), trust_remote_code=True
        )
        base_model = AutoModelForCausalLM.from_pretrained(
            str(Path(model_path).resolve()),
            dtype=torch.float16 if device.type == "cuda" else torch.float32,
            device_map="auto" if device.type == "cuda" else None,
            trust_remote_code=True,
        )
        print(f"加载 LoRA adapter: {ckpt_dir}")
        # 先挂载 LoRA adapter，再合并回 base model，得到可直接推理的完整模型
        model = PeftModel.from_pretrained(base_model, str(ckpt_path))
        model = model.merge_and_unload()
    else:
        print(f"检测到全量微调 checkpoint，直接加载: {ckpt_dir}")
        # 全量微调：tokenizer 与模型都直接从 checkpoint 目录加载
        tokenizer = AutoTokenizer.from_pretrained(
            str(ckpt_path), trust_remote_code=True
        )
        model = AutoModelForCausalLM.from_pretrained(
            str(ckpt_path),
            dtype=torch.float16 if device.type == "cuda" else torch.float32,
            device_map="auto" if device.type == "cuda" else None,
            trust_remote_code=True,
        )

    # CPU 场景下需要显式搬移；CUDA 场景由 device_map 负责
    if device.type != "cuda":
        model = model.to(device)
    model.eval()                                       # 切换到推理模式，关闭 dropout 等训练行为
    ckpt_type = "LoRA adapter 已合并" if is_lora else "全量微调模型"
    print(f"模型加载完成（{ckpt_type}）\n")
    return model, tokenizer
#endregion


# ══════════════════════════════════════════════════════════════════════════════
# 推理与解析
# ══════════════════════════════════════════════════════════════════════════════
#region 3. 推理与解析
#region 3.1 函数：单条句对推理 【函数:classify_pair(s1,s2,model,tokenizer,device,max_new_tokens),return 原始输出字符串】
def classify_pair(s1: str, s2: str, model, tokenizer,
                  device: torch.device, max_new_tokens: int = 8) -> str:
    """单条句对 → 模型原始输出字符串；构造 chat 模板、generate、解码新 token。"""
    # 按 ChatML 风格组织 system/user 消息，user 内给出待判断的两句
    messages = [
        {"role": "system", "content": SYSTEM_PROMPT},
        {"role": "user",   "content": f"句子A：{s1}\n句子B：{s2}\n是否相似："},
    ]
    # 应用 chat 模板并 tokenize，返回 input_ids 与 attention_mask
    encoding = tokenizer.apply_chat_template(
        messages, tokenize=True, add_generation_prompt=True,
        return_tensors="pt", return_dict=True,
    )
    input_ids      = encoding["input_ids"].to(device)        # 输入 token ID：(1, prompt_len)
    attention_mask = encoding["attention_mask"].to(device)   # 注意力掩码：(1, prompt_len)
    prompt_len     = input_ids.shape[-1]                     # 记录 prompt 长度，用于截取新生成 token

    with torch.no_grad():                                    # 推理阶段不需要梯度
        output_ids = model.generate(
            input_ids, attention_mask=attention_mask,
            max_new_tokens=max_new_tokens,
            do_sample=False,                                 # 贪心解码，保证评估可复现
            pad_token_id=tokenizer.eos_token_id,
        )
    new_tokens = output_ids[0][prompt_len:]                  # 只取 prompt 之后新生成的部分
    return tokenizer.decode(new_tokens, skip_special_tokens=True).strip()
#endregion

#region 3.2 函数：解析模型输出为 0/1/-1 【函数:parse_prediction(raw_output),return 预测标签】
def parse_prediction(raw_output: str) -> int:
    """
    解析模型输出：
      含【不相似】→ 0  （需先检查，避免【相似】被误匹配）
      含【相似】  → 1
      其他        → -1（parse_fail）
    """
    if "不相似" in raw_output:      # 先检查“不相似”，避免“相似”子串误命中
        return 0
    if "相似" in raw_output:        # 命中“相似”记为正例 1
        return 1
    return -1                       # 其他输出视为解析失败 -1
#endregion
#endregion


# ══════════════════════════════════════════════════════════════════════════════
# Main
# ══════════════════════════════════════════════════════════════════════════════
#region 4. 命令行参数解析 【函数:parse_args(),return argparse.Namespace】
def parse_args():
    """解析评估脚本命令行参数；--demo 控制是否只跑 5 条示例。"""
    parser = argparse.ArgumentParser(description="LLM SFT 文本匹配评估")
    # base model 路径，LoRA 场景下加载 base model 使用
    parser.add_argument("--model_path",  default=str(MODEL_PATH))
    # checkpoint 目录：含 adapter_config.json → LoRA，否则 → 全量
    parser.add_argument("--ckpt_dir",    default=str(ADAPTER_DIR),
                        help="checkpoint 目录；含 adapter_config.json → LoRA，否则 → 全量")
    # 验证集所在目录
    parser.add_argument("--data_dir",    default=str(DATA_DIR))
    # 非 demo 模式下的验证集采样数
    parser.add_argument("--num_samples", default=200, type=int,
                        help="验证集采样数")
    # 数据划分：与 evaluate.py 保持同名参数，便于把「换 split」当成实验维度
    parser.add_argument("--split",       default="validation",
                        choices=["validation", "test"],
                        help="数据划分（默认 validation；test 需 data_dir 下有 test.jsonl）")
    # 随机种子，控制采样可复现
    parser.add_argument("--seed",        default=42,  type=int)
    parser.add_argument("--outdir",      default="",  type=str,
                        help="结果目录（默认项目 outputs/logs/）；批量实验时传独立目录")
    # 快速演示开关：只取 5 条样本
    parser.add_argument("--demo",        action="store_true",
                        help="只跑 5 条示例，快速演示")
    return parser.parse_args()
#endregion

#region 5. 主流程 【函数:main(),return None】
def main():
    """执行完整评估流程：检查目录、采样、加载模型、逐条推理、计算指标并保存。"""
    args = parse_args()
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"使用设备: {device}")

    # 产物隔离：--outdir 传了就把结果写到该目录，不覆盖 outputs/logs 下的原始记录
    if args.outdir:
        global LOG_DIR
        LOG_DIR = Path(args.outdir).resolve()

    ckpt_dir = Path(args.ckpt_dir)
    # 先检查 checkpoint 目录，避免后续报错信息不直观
    if not ckpt_dir.exists():
        print(f"[错误] checkpoint 目录不存在：{ckpt_dir}")
        print("请先运行 train_sft.py 完成训练。")
        print("  LoRA（默认）保存到:   outputs/sft_adapter/")
        print("  全量微调保存到:        outputs/sft_full_ckpt/")
        return

    #region 5.1 数据加载与采样
    # ── 加载数据 ──────────────────────────────────────────────────────────────
    data_path = Path(args.data_dir) / f"{args.split}.jsonl"
    if not data_path.exists():                       # 换 split 但文件缺失时给出明确提示
        print(f"[错误] 数据文件不存在：{data_path}")
        return
    # 逐行读取 JSONL，过滤空行
    val_data  = [json.loads(l) for l in open(data_path, encoding="utf-8") if l.strip()]

    random.seed(args.seed)
    n = 5 if args.demo else args.num_samples
    # 从验证集中随机采样，样本不足时取全量
    samples = random.sample(val_data, min(n, len(val_data)))
    print(f"评估样本数: {len(samples)}\n")
    #endregion

    #region 5.2 模型加载
    # ── 加载模型 ──────────────────────────────────────────────────────────────
    model, tokenizer = load_model(args.model_path, str(ckpt_dir), device)
    #endregion

    #region 5.3 逐条推理
    # ── 推理 ──────────────────────────────────────────────────────────────────
    gold_labels, pred_labels = [], []                  # 只收集解析成功的样本，用于计算指标
    parse_fail = 0                                     # 解析失败计数
    detail_records = []                                # 保存逐条明细，便于排查
    t0 = time.time()

    for i, item in enumerate(samples, 1):
        s1, s2   = item["sentence1"], item["sentence2"]  # 取出待比较的两句
        gold     = item["label"]                         # gold label：0/1
        raw      = classify_pair(s1, s2, model, tokenizer, device)  # 模型原始输出
        pred     = parse_prediction(raw)                 # 解析为 0/1/-1

        if pred == -1:
            parse_fail += 1                              # 解析失败不计入指标
        else:
            gold_labels.append(gold)
            pred_labels.append(pred)

        detail_records.append({
            "sentence1": s1, "sentence2": s2,
            "label": gold, "pred": pred, "raw_output": raw,
        })

        gold_str = "相似" if gold == 1 else "不相似"
        pred_str = "相似" if pred == 1 else ("不相似" if pred == 0 else "解析失败")
        status   = "✓" if pred == gold else ("?" if pred == -1 else "✗")
        print(f"[{i:3d}/{len(samples)}] {status}  真实:{gold_str}  预测:{pred_str}"
              f"  |  {s1[:20]} / {s2[:20]}")

    elapsed = time.time() - t0
    #endregion

    #region 5.4 计算指标
    # ── 计算指标 ──────────────────────────────────────────────────────────────
    if gold_labels:
        acc = accuracy_score(gold_labels, pred_labels)
        f1  = f1_score(gold_labels, pred_labels, average="weighted", zero_division=0)
        f1_pos = f1_score(gold_labels, pred_labels, average="binary", zero_division=0)
    else:
        acc = f1 = f1_pos = 0.0
    #endregion

    #region 5.5 读取已有结果做多方对比
    # ── 读取已有结果做多方对比 ─────────────────────────────────────────────────
    def read_log_f1(path, key="f1"):
        """从日志 JSON 中读取 F1；训练日志取最后一条，评估结果取指定 key。"""
        if Path(path).exists():
            with open(path, encoding="utf-8") as f:
                data = json.load(f)
            # 训练日志是 list，取最后一条；评估结果是 dict
            if isinstance(data, list):
                return data[-1].get("val_f1", data[-1].get("f1", "?"))
            return data.get(key, data.get("metrics", {}).get(key, "?"))
        return "?"

    bi_cosine_f1  = read_log_f1(LOG_DIR / "biencoder_cosine_log.json")
    bi_triplet_f1 = read_log_f1(LOG_DIR / "biencoder_triplet_log.json")
    cross_f1      = read_log_f1(LOG_DIR / "crossencoder_log.json")

    llm_api_acc = "?"
    llm_api_f1  = "?"
    llm_log     = LOG_DIR / "llm_compare_results.json"
    if llm_log.exists():
        with open(llm_log, encoding="utf-8") as f:
            llm_data = json.load(f)
        llm_api_acc = f"{llm_data['metrics'].get('accuracy', '?'):.4f}"
        llm_api_f1  = f"{llm_data['metrics'].get('f1_pos', '?'):.4f}"

    # 辅助函数：格式化 F1（可能是 float 或字符串）
    def fmt(v):
        """格式化指标值：float 保留 4 位小数，其他原样转字符串。"""
        return f"{v:.4f}" if isinstance(v, float) else str(v)

    # 打印多方对比表与思考题
    print(f"\n{'='*65}")
    print(f"LLM SFT 文本匹配评估结果")
    print(f"{'='*65}")
    print(f"  样本数      : {len(samples)}（有效: {len(gold_labels)}，parse_fail: {parse_fail}）")
    print(f"  Accuracy    : {acc:.4f}")
    print(f"  F1 (weighted): {f1:.4f}")
    print(f"  F1 (正例)    : {f1_pos:.4f}")
    print(f"  均值耗时     : {elapsed/len(samples):.2f}s/条（GPU）")

    print(f"""
多方对比（AFQMC validation 集，所有方案均使用 Accuracy + F1，直接可比）
  ┌──────────────────────────────────────────┬──────────┬──────────┐
  │ 方法                                     │ Accuracy │ F1(pos)  │
  ├──────────────────────────────────────────┼──────────┼──────────┤
  │ BiEncoder + CosineEmbeddingLoss          │ （见日志）│ {fmt(bi_cosine_f1):<8} │
  │ BiEncoder + TripletLoss                  │ （见日志）│ {fmt(bi_triplet_f1):<8} │
  │ CrossEncoder + CrossEntropyLoss          │ （见日志）│ {fmt(cross_f1):<8} │
  │ Qwen API zero-shot                       │ {llm_api_acc:<8} │ {llm_api_f1:<8} │
  │ Qwen2-0.5B SFT（LoRA）                   │ {acc:.4f}   │ {f1_pos:.4f}   │
  └──────────────────────────────────────────┴──────────┴──────────┘

思考题：
  1. SFT 的 Accuracy 与 BERT 方案相比如何？用了多少训练数据？
  2. 生成式方法 parse_fail 率有多高？与 NER 任务相比为什么更低？
  3. BERT BiEncoder 可以做向量检索，SFT 方法可以吗？各自适合什么场景？
  4. 文本匹配的 SFT TARGET 只有 2~3 个 token，与 NER（20~150 token）相比训练有什么不同？
""")
    #endregion

    #region 5.6 保存评估结果
    # ── 保存结果 ──────────────────────────────────────────────────────────────
    out_path = LOG_DIR / "sft_results.json"
    LOG_DIR.mkdir(parents=True, exist_ok=True)
    with open(out_path, "w", encoding="utf-8") as f:
        json.dump({
            "accuracy": acc, "f1_weighted": f1, "f1_pos": f1_pos,
            "n_samples": len(samples), "parse_fail": parse_fail,
            # 追溯用：哪个基座 + 哪个 adapter + 多少样本，缺这三项结果无法复现
            "base_model": str(args.model_path), "adapter_dir": str(ckpt_dir),
            "detail": detail_records,
        }, f, ensure_ascii=False, indent=2)
    print(f"结果已保存 → {out_path}")
    #endregion
#endregion


if __name__ == "__main__":
    main()

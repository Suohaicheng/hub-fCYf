#region 0. 模块说明
"""
LLM API 文本匹配对比（DashScope）

教学重点：
  1. Zero-shot prompt 做文本匹配 vs Fine-tuned BERT 的对比
  2. LLM 的优势：无需训练，直接泛化；劣势：慢、贵、无法批量检索
  3. 为什么不跑全部验证集：LLM 调用有成本，100 条足以说明效果差异
  4. 如何设计 prompt：让模型只输出"是"或"否"，降低解析难度

使用方式：
  export DASHSCOPE_API_KEY="sk-xxx"
  python llm_compare.py
  python llm_compare.py --num_samples 50 --model qwen-plus

依赖：
  pip install openai
"""
#endregion

#region 1. 导入库与全局配置
#region 1.1 导入标准库
import argparse                    # 命令行参数解析
import json                        # JSON 读写
import os                          # 环境变量读取
import random                      # 随机采样
import time                        # 调用间隔 sleep
from pathlib import Path           # 路径拼接与文件操作
#endregion

#region 1.2 随机种子与路径常量
random.seed(42)                                      # 固定随机种子，保证采样可复现

ROOT     = Path(__file__).parent.parent              # 项目根目录：src_llm 的上一级
DATA_DIR = ROOT / "data" / "afqmc"                   # AFQMC 数据目录
#endregion

#region 1.3 LLM 接口地址与 Prompt 模板
# 默认走 DeepSeek（OpenAI 兼容协议）；--base_url 可切到别的兼容端点（如 DashScope）。
DEEPSEEK_URL = "https://api.deepseek.com/v1"         # DeepSeek OpenAI 兼容接口
DASHSCOPE_URL = "https://dashscope.aliyuncs.com/compatible-mode/v1"  # 备用：DashScope 兼容接口

# Prompt 模板：要求只回「相似 / 不相似」。比「是 / 否」更不容易和推理模型的解释混在一起，
# 解析侧两种都认（见 call_llm），换模型时不必改提示词。
PROMPT_TEMPLATE = """请判断以下两个问题是否表达相同的意思。只回答「相似」或「不相似」，不要有任何其他内容。

问题1：{s1}
问题2：{s2}

回答："""
#endregion
#endregion


# ── 单次 LLM 调用 ─────────────────────────────────────────────────────────

#region 3. 单次 LLM 调用
#region 3.1 函数：调用 LLM 判断两句是否相似   【函数:call_llm(client,s1,s2,model),return (pred,raw)】
def call_llm(client, s1, s2, model, max_tokens=600):
    """调用 DashScope Chat Completions 做单次匹配判断。返回：(pred, raw)，pred 为 1/0/-1。"""
    prompt = PROMPT_TEMPLATE.format(s1=s1, s2=s2)                                  # 填充 Prompt 模板
    # deepseek-flash 是推理模型：先出 reasoning_content 再出 content，两者共用一个 token 预算。
    # 预算给小了会被思考过程吃光、content 返回空串（finish_reason=length），那条样本就成了解析失败。
    # 因此给足 600，并在 content 为空时用更大预算重试一次——空答案不是「模型答错」，不该混进准确率。
    budget = max_tokens
    for attempt in (1, 2):
        try:
            resp = client.chat.completions.create(                                 # 发起 Chat Completions 请求
                model=model,                                                       # 指定模型名
                messages=[{"role": "user", "content": prompt}],                    # 单轮 user 消息
                max_tokens=budget,                                                 # token 预算
                temperature=0.0,                                                   # 温度 0，减少随机性
            )
        except Exception as e:
            return -1, str(e)                                                      # 调用异常也记为解析失败

        choice = resp.choices[0]
        answer = (choice.message.content or "").strip()                            # 取首个回答并去除首尾空白
        if answer:
            break                                                                  # 拿到内容就不再重试
        if attempt == 1:
            budget = max(max_tokens * 2, 1200)                                     # 被思考过程吃光 → 加预算重试
            continue
        return -1, f"[empty content, finish={choice.finish_reason}]"               # 两次都空才判失败

    # 解析顺序很重要：先判「不相似」——它包含「相似」子串，反过来判会把否定句判成肯定。
    # 不同模型习惯不同：有的答「是/否」，有的答「【相似】/【不相似】」，两种都认。
    if "不相似" in answer or "不同" in answer or answer.startswith("否"):
        return 0, answer                                                           # 判为不相似
    if "相似" in answer or "相同" in answer or answer.startswith("是"):
        return 1, answer                                                           # 判为相似
    return -1, answer                                                              # 解析失败
#endregion
#endregion


# ── 批量评估 ─────────────────────────────────────────────────────────────

#region 4. 批量评估
#region 4.1 函数：批量调用并记录每次预测   【函数:evaluate_llm(samples,client,model,sleep_sec),return (results,parse_fail)】
def evaluate_llm(samples, client, model, sleep_sec=0.2, max_tokens=600):
    """批量调用 LLM 并记录结果。返回：(results, parse_fail)，results 为逐条记录。"""
    results = []                                                                   # 逐条结果列表
    parse_fail = 0                                                                 # 解析失败计数

    for i, r in enumerate(samples):                                                # 逐条样本评估
        pred, raw = call_llm(client, r["sentence1"], r["sentence2"], model, max_tokens)  # 单条调用 LLM
        if pred == -1:
            parse_fail += 1                                                        # 解析失败则累加
        results.append({                                                           # 构造单条结果记录
            "sentence1": r["sentence1"],                                           # 句子 1
            "sentence2": r["sentence2"],                                           # 句子 2
            "label":     r["label"],                                               # 真实标签
            "pred":      pred,                                                     # 预测标签：1/0/-1
            "raw":       raw,                                                      # LLM 原始回答
        })
        if (i + 1) % 10 == 0:                                                      # 每 10 条打印一次进度
            done = [x for x in results if x["pred"] != -1]                         # 仅统计有效预测
            if done:
                acc_so_far = sum(1 for x in done if x["pred"] == x["label"]) / len(done)  # 当前有效预测准确率
                print(f"  [{i+1}/{len(samples)}] 当前准确率（有效预测）: {acc_so_far:.3f}  "
                      f"解析失败: {parse_fail}")
        time.sleep(sleep_sec)                                                      # 控制调用间隔，避免限流

    return results, parse_fail                                                     # 返回全部结果与失败数
#endregion
#endregion


# ── 统计指标 ──────────────────────────────────────────────────────────────

#region 5. 统计指标
#region 5.1 函数：计算准确率、正例 P/R/F1   【函数:compute_metrics(results),return metrics 字典】
def compute_metrics(results):
    """计算准确率与正例 P/R/F1。返回：metrics 字典，含 accuracy/f1_pos/n_valid/n_fail 等。"""
    valid = [r for r in results if r["pred"] != -1]                                # 过滤解析失败的样本
    if not valid:
        # 兜底也必须给全键：下游会逐键打印，缺一个就是 KeyError，整个 run 直接失败。
        return {"accuracy": 0.0, "precision_pos": 0.0, "recall_pos": 0.0,
                "f1_pos": 0.0, "n_valid": 0, "n_fail": len(results)}  # 无有效预测时返回兜底指标

    labels = [r["label"] for r in valid]                                           # 有效样本真实标签
    preds  = [r["pred"]  for r in valid]                                           # 有效样本预测标签

    tp = sum(1 for l, p in zip(labels, preds) if l == 1 and p == 1)                # TP：真 1 预测 1
    fp = sum(1 for l, p in zip(labels, preds) if l == 0 and p == 1)                # FP：真 0 预测 1
    fn = sum(1 for l, p in zip(labels, preds) if l == 1 and p == 0)                # FN：真 1 预测 0
    acc = sum(1 for l, p in zip(labels, preds) if l == p) / len(valid)             # Accuracy
    prec = tp / max(tp + fp, 1)                                                    # 正例精确率，分母兜底 1
    rec  = tp / max(tp + fn, 1)                                                    # 正例召回率，分母兜底 1
    f1   = 2 * prec * rec / max(prec + rec, 1e-9)                                  # 正例 F1，分母兜底 1e-9

    return {                                                                       # 返回指标字典
        "accuracy": acc,                                                           # 准确率
        "precision_pos": prec,                                                     # 正例精确率
        "recall_pos":    rec,                                                      # 正例召回率
        "f1_pos":        f1,                                                       # 正例 F1
        "n_valid":       len(valid),                                               # 有效预测数
        "n_fail":        len(results) - len(valid),                                # 解析失败数
    }
#endregion
#endregion


# ── 主流程 ────────────────────────────────────────────────────────────────

#region 6. 参数解析
#region 6.1 函数：解析命令行参数   【函数:parse_args(),return args】
def parse_args():
    """解析命令行参数。返回：args，包含 data_dir/split/num_samples/model/sleep_sec。"""
    parser = argparse.ArgumentParser(description="LLM zero-shot 文本匹配评估")     # 创建参数解析器
    parser.add_argument("--data_dir",    default=str(DATA_DIR), type=str)          # 数据目录
    parser.add_argument("--split",       default="validation",
                        choices=["validation", "test"])                            # 数据划分
    parser.add_argument("--num_samples", default=100, type=int,
                        help="评估样本数（默认 100，全集太贵；AFQMC val 共 4316 条）")  # 采样数量
    parser.add_argument("--model",       default="deepseek-flash", type=str)      # 模型名（DeepSeek 推理型轻量版）
    parser.add_argument("--base_url",    default=DEEPSEEK_URL, type=str,
                        help="OpenAI 兼容接口地址（默认 DeepSeek；切 DashScope 传其 compatible-mode 地址）")  # 接口地址
    parser.add_argument("--sleep_sec",   default=0.2, type=float,
                        help="每次调用后等待时间（秒），避免触发限流")              # 调用间隔
    parser.add_argument("--max_tokens",   default=600, type=int,
                        help="单次回答 token 预算（推理模型会把 reasoning 也算进来，给小了 content 为空）")  # token 预算
    parser.add_argument("--outdir",      default="", type=str,
                        help="产物目录（默认项目 outputs/logs/）；批量实验时传独立目录")  # 产物隔离
    return parser.parse_args()                                                     # 返回解析结果
#endregion
#endregion


#region 7. 主流程
#region 7.1 函数：主流程入口   【函数:main(),return None】
def main():
    """串联参数解析、采样、LLM 评估、指标打印与结果保存。"""
    #region 7.1.1 解析参数与检查 API Key
    args = parse_args()                                                            # 读取命令行参数

    # Key 优先取 DeepSeek（默认端点）；用 --base_url 切到别家时仍可回退到 DASHSCOPE_API_KEY。
    api_key = os.getenv("DEEPSEEK_API_KEY") or os.getenv("DASHSCOPE_API_KEY")      # 从环境变量读取 API Key
    if not api_key:
        print("❌ 未设置 DEEPSEEK_API_KEY（或 DASHSCOPE_API_KEY）环境变量")         # 提示缺少环境变量
        print("   请先: set DEEPSEEK_API_KEY=sk-xxx")                              # 给出设置示例
        return
    #endregion

    #region 7.1.2 读取数据
    # 读取数据
    data_path = Path(args.data_dir) / f"{args.split}.jsonl"                        # 拼接数据文件路径
    rows = []                                                                      # 存放全部样本
    with open(data_path, encoding="utf-8") as f:                                   # 打开 JSONL 文件
        for line in f:
            line = line.strip()                                                    # 去除行尾空白
            if line:
                rows.append(json.loads(line))                                      # 逐行解析 JSON 并追加
    #endregion

    #region 7.1.3 随机采样（保持正负比例）
    # 随机采样（保持正负比例）
    pos_rows = [r for r in rows if r["label"] == 1]                                # 正样本集合
    neg_rows = [r for r in rows if r["label"] == 0]                                # 负样本集合
    n_pos = min(args.num_samples // 3, len(pos_rows))                              # 约 1/3 正样本
    n_neg = args.num_samples - n_pos                                               # 剩余为负样本数
    samples = random.sample(pos_rows, n_pos) + random.sample(neg_rows, min(n_neg, len(neg_rows)))  # 采样并拼接
    random.shuffle(samples)                                                        # 打乱样本顺序
    #endregion

    #region 7.1.4 打印配置与 Prompt 示例
    print(f"数据集: {data_path.name}  样本数: {len(samples)}")                     # 打印数据集与样本数
    print(f"  正样本: {n_pos}  负样本: {len(samples) - n_pos}")                    # 打印正负样本数
    print(f"模型: {args.model}")                                                   # 打印模型名
    print(f"\nPrompt 示例：")                                                      # 打印 Prompt 示例标题
    ex = samples[0]                                                                # 取第一条样本做示例
    print(PROMPT_TEMPLATE.format(s1=ex["sentence1"], s2=ex["sentence2"]))          # 打印填充后的 Prompt
    print("─" * 50)                                                                # 分隔线
    #endregion

    #region 7.1.5 创建 client 并执行批量评估
    from openai import OpenAI                                                      # 延迟导入，避免无依赖时影响其他逻辑
    client = OpenAI(api_key=api_key, base_url=args.base_url)                       # 创建 OpenAI 兼容客户端

    print(f"\n开始评估（共 {len(samples)} 条，预计 {len(samples) * (0.5 + args.sleep_sec):.0f}s）...")  # 打印预计耗时
    results, parse_fail = evaluate_llm(samples, client, args.model, args.sleep_sec, args.max_tokens)  # 批量调用 LLM 评估

    metrics = compute_metrics(results)                                             # 计算评估指标
    #endregion

    #region 7.1.6 打印指标与对比参考
    print(f"\n{'='*55}")                                                           # 分隔线
    print(f"LLM 评估结果（{args.model}，{len(samples)} 条样本）")                  # 打印结果标题
    print(f"  准确率 (Accuracy)  : {metrics['accuracy']:.4f}")                    # 打印准确率
    print(f"  正例精确率         : {metrics['precision_pos']:.4f}")               # 打印正例精确率
    print(f"  正例召回率         : {metrics['recall_pos']:.4f}")                  # 打印正例召回率
    print(f"  正例 F1            : {metrics['f1_pos']:.4f}")                      # 打印正例 F1
    print(f"  有效预测数         : {metrics['n_valid']}")                          # 打印有效预测数
    print(f"  解析失败数         : {metrics['n_fail']}")                           # 打印解析失败数

    print(f"\n{'─'*55}")                                                           # 对比区分隔线
    print("对比参考（来自 BiEncoder/CrossEncoder 训练结果，val 集全量）：")        # 打印对比说明
    print("  指标            | BiEncoder | CrossEncoder | LLM zero-shot")         # 打印表头
    print("  Accuracy        |  (见训练日志)  |  (见训练日志)  | "
          f"{metrics['accuracy']:.4f} ({len(samples)} 样本)")                      # 打印 Accuracy 对比
    print("  推理速度        |   毫秒级       |   秒级         |  秒级+网络延迟") # 打印推理速度对比
    print("  可检索（向量）  |    ✓           |    ✗           |   ✗")            # 打印可检索对比
    print("  需要训练        |    ✓           |    ✓           |   ✗")            # 打印训练需求对比
    #endregion

    #region 7.1.7 打印失败案例
    # 保存失败案例
    fail_cases = [r for r in results if r["pred"] != r["label"]][:10]              # 取前 10 条错误样本
    if fail_cases:
        print(f"\n前 {len(fail_cases)} 条预测错误样本：")                          # 打印错误样本标题
        for r in fail_cases:
            label_str = "相似" if r["label"] == 1 else "不相似"                    # 真实标签转中文
            pred_str  = "相似" if r["pred"] == 1 else ("不相似" if r["pred"] == 0 else "解析失败")  # 预测转中文
            print(f"  [真:{label_str} | 预:{pred_str}]")                           # 打印真值与预测
            print(f"    {r['sentence1']!r}  ||  {r['sentence2']!r}")               # 打印两个句子
    #endregion

    #region 7.1.8 保存结果文件
    # 保存结果到文件，供 evaluate_sft.py 读取比较
    log_dir = Path(args.outdir).resolve() if args.outdir else (ROOT / "outputs" / "logs")  # 产物目录（可隔离）
    log_dir.mkdir(parents=True, exist_ok=True)                                     # 创建目录，已存在则忽略
    out_path = log_dir / "llm_compare_results.json"                                # 结果文件路径
    save_data = {                                                                  # 待保存结果字典
        "model": args.model,                                                       # 模型名
        "base_url": args.base_url,                                                 # 接口地址（便于追溯是哪家）
        "n_samples": len(samples),                                                 # 样本数
        "metrics": {k: float(v) if isinstance(v, float) else v
                    for k, v in metrics.items()},                                  # 指标，float 转原生 float
        "results": results,                                                        # 逐条预测结果
    }
    with open(out_path, "w", encoding="utf-8") as f:                               # 打开结果文件写模式
        json.dump(save_data, f, ensure_ascii=False, indent=2)                      # 写入 JSON，保留中文
    print(f"\n结果已保存 → {out_path}")                                            # 打印保存路径
    #endregion
#endregion
#endregion


#region 8. 脚本入口
if __name__ == "__main__":
    main()                                                                         # 执行主流程
#endregion

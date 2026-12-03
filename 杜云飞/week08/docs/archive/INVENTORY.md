# INVENTORY.md — bert_text_matching 实验完备性盘点（Phase 0）

> 盘点时间：2026-11-28 02:40（队列已于 02:00 开跑；本表为 v1 审计结论，v2 回填见 `5）
> 证据一律指向**产物文件 + 字段名**，不引用文档自述。
> 只读输入：ARCHITECTURE.md、USAGE_GUIDE.md、RESUME_GUIDE.md、experiments/v1/plan.json、
> experiments/v1/dataset_compare.json、experiments/v1/runs/*/MANIFEST.json、outputs/logs/*.json、src/*.py、src_llm/*.py。

## 1. 判定标准（硬标准，不看文档怎么说）

| 状态 | 定义 |
|---|---|
| **完成** | ① cmd.txt ② MANIFEST.json（seed/超参/sha256）③ 指标 json ④ 一句结论，且**口径（数据集/epoch/样本量）标注清楚** |
| **部分完成** | 有脚本或开关但无数字；或只有单点无对照；或只有 1 epoch 口径；或数字来自不同 batch/阈值导致不可直接比 |
| **未完成** | 脚本、开关、数字三者缺任一 |
| **假完成** | 文档写了结论，但 outputs/logs/ 与 experiments/*/runs/ 里找不到对应产物 |

## 2. 主盘点表

| ID | 实验 | 状态 | 证据（文件/字段） | 缺口 | 是否需补 |
|---|---|---|---|---|---|
| — | BiEncoder cosine 基线 | 完成 | runs/baseline-e1/MANIFEST.json: metrics.best_val_acc=0.6645、elapsed_s=166.5 | 仅 1ep | 否 |
| — | BiEncoder cosine 3ep / 5ep | 完成 | ablation-epochs-3（0.6701 / f1 0.6739）、ablation-epochs-5（0.6925 / 0.6877） | 5ep 最优出现在 epoch4 | 否 |
| — | 池化 mean/cls/max | 完成 | ablation-pool-cls 0.6487、ablation-pool-max 0.6462 | — | 否 |
| — | margin 0.1/0.3/0.5 | 完成 | ablation-margin-0.1 0.6603、baseline 0.6645、-0.5 0.6620 | 仅 1ep | 否 |
| — | Triplet 1ep | 完成 | ablation-loss-triplet 0.6423 / thr 0.79 / 74s | 无 3ep | 是（D2 对照） |
| — | 三数据集同口径 | 完成 | dataset_compare.json:runs[].auc（AFQMC 0.657 / LCQMC 0.835 / BQ 0.884） | 只 1ep | 部分（G1） |
| — | 难负例（离线挖矿） | 完成 | ablation-neg-hard 0.6330；dataset_compare AUC 0.5742；data/afqmc_hardneg/MINING.json | 无显著性检验 | 是（B4） |
| — | CrossEncoder 1ep | 完成 | crossencoder-e1 acc 0.6911 / f1 0.5805（argmax） | 无 3ep 产物 | 是（B1） |
| — | 12层×1ep、8层×1ep | 完成 | ablation-num_hidden_layers-12 0.6768、-8 0.6446 | 无 8/12 层 3ep | 是（A3/H1） |
| — | 12层×5ep(batch16) | 完成（多变量） | layers12-e5-b16 0.7224 / f1 0.7241 / 2409s | 三变量同动，不能归因 | 是（A3） |
| — | LLM zero-shot（DeepSeek API） | **部分完成** | runs/llm-compare-deepseek/llm_compare_results.json: metrics{n=30, acc=0.8667, f1_pos=0.75, n_fail=0} | n=30 无 CI；无 few-shot；4.1 表仍为空格 | 是（A1） |
| — | LLM SFT 5K 3ep | 完成（口径待并清） | outputs/logs/sft_results.json（n=200, acc 0.64, f1w 0.6535, f1_pos 0.5556, parse_fail 0） | 表头写 3ep，USAGE_GUIDE `11 写 1ep | 是（E） |
| — | LLM SFT 1K 1ep | 完成（反例） | runs/eval-sft/sft_results.json（n=100, acc **0.38**, f1_pos 0.5231, parse_fail 0） | 100 条无 CI；退化为"偏正例"未解释 | 是（E） |
| A1 | LLM API zero-shot 补 4.1 空格 | 部分完成 | 同上（30 条） | 样本量太小、无 few-shot；**API key 当前未配置**（DEEPSEEK_API_KEY / DASHSCOPE_API_KEY 均空） | 是（本地 zero-shot 替代） |
| A2 | 冻结 backbone（只训头）1ep+3ep | **未完成** | src/train_biencoder.py 无 --freeze* / --proj* 开关；src_llm/train_sft.py:194 的 --full_ft 是 LLM 的，与此无关；无 run | 代码 + 数字全缺 | 是 |
| A3 | 12 层×3ep | **未完成** | 只有 12L@1ep 与 12L@5ep(bs16)；plan.json 未列 12L@3ep | 该格空缺 | 是 |
| A4 | 12 层×5ep | 完成 | layers12-e5-b16 | batch16 ≠ 32，需在报告注明 | 否 |
| B1 | 3 seed × 3 方法 @3ep，mean±std | **未完成** | 全部 24 个 run 的 MANIFEST.json: args 都是 --seed 42 | 无方差估计 | 是 |
| B2 | 阈值-F1/ACC 全扫曲线 | **未完成** | src/evaluate.py:95 _find_best_threshold 只返回 argmax，不落盘曲线 | 曲线缺 | 是 |
| B3 | 混淆矩阵 + 校准曲线 | **部分完成** | evaluate.py 打印 classification_report（可推混淆矩阵）；outputs/figures/biencoder_validation_sim_dist.png 有分布 | 无 reliability diagram、无 ECE、混淆矩阵未落盘 | 是 |
| B4 | bootstrap 95% CI | **未完成** | 全仓库无 bootstrap/CI 代码 | — | 是 |
| C1 | max_length 32/64/128 | 部分完成 | 开关存在（train_biencoder.py:328），只有 64 档有 run | 32/128 缺 | 是 |
| C2 | batch 16/32/64 | 部分完成 | 开关存在；只有 32 档（1ep）与 12L@5ep 的 16 档 | 16/64 缺 | 是 |
| C3 | lr 1e-5/2e-5/5e-5 | 部分完成 | 开关存在；只有 2e-5 | 两端缺 | 是 |
| C4 | 训练集 25/50/100% | **未完成** | train_biencoder.py 无 --num_train，无法抽样 | 代码 + 数字缺 | 是 |
| D1 | 课程式难负例（1ep→挖矿→2ep） | **未完成** | 只有"一次性挖矿 1ep"（ablation-neg-hard）；无 --init_ckpt 续训开关 | 代码 + 数字缺 | 是 |
| D2 | Online Hard Negative @3ep | **部分完成** | 只有离线挖矿（data/afqmc_hardneg）1ep；无 online 实现、无 3ep | 实现 + 数字缺 | 是 |
| D3 | SimCSE | **未完成** | 无对应 loss 分支 | 代码 + 数字缺 | 是 |
| E1 | API few-shot 4/8/16-shot | **未完成** | src_llm/llm_compare.py 无 --n_shot；无 API key | 代码 + 凭证缺 | 降级 limitation |
| E2 | SFT 样本量 1K/5K/34K | 部分完成 | 1K（runs/eval-sft）、5K（outputs/logs/sft_results.json）有；34K 无 | 34K 缺 | 部分 |
| E3 | LoRA vs full_ft 同口径 | **未完成** | train_sft.py:194 --full_ft 存在；无 run 目录、outputs/sft_full_ckpt 不存在 | 显存墙（8GB） | 降级 limitation |
| E4 | 100/500 条极低样本 | **未完成** | --num_train 支持，但无 run | 数字缺 | 是（时间允许） |
| F1 | 推理延迟 P50/P99 | **未完成** | 全仓库无计时 benchmark；文档写"毫秒级"无实测 | 实测缺 | 是（便宜） |
| F2 | 参数量实测 | **部分完成** | src/model.py: _print_param_info 会打印；实测 4L=45.56M / 8L=73.92M / 12L=**102.27M**（文档写 110M）；LoRA 1,081,344 | 数字未进报告 | 是（便宜） |
| F3 | 两阶段级联 Recall@K/MRR/NDCG | **未完成** | 无脚本 | 代码 + 数字缺 | 是 |
| F4 | FAISS IndexFlatIP 一致性 | **未完成** | 依赖此前未装；现已装 faiss 1.16.0 | 代码 + 数字缺 | 是 |
| G1 | AFQMC 3ep→LCQMC 零样本 | 部分完成 | dataset_compare.json: transfer（1ep：AUC 0.745、ACC 54.31%）；3ep 无 | 3ep 缺 | 是（便宜） |
| G2 | LCQMC 预训练→AFQMC 微调 | **未完成** | 6.1 承诺、无 run | 代码（需 init_ckpt）+ 数字缺 | 是（时间允许） |
| H1 | 8 层 < 4 层（1ep） | 完成（现象）/缺佐证 | 0.6446 vs 0.6645 | 无 8L@3ep、无 lr 敏感性 | 是 |
| H2 | 难负例负收益 | 完成（现象） | AUC 0.657→0.574、F1pos 0.391→0.328 | 无 CI，无法说"显著" | 是（B4/D2） |
| H3 | CrossEncoder 1ep Acc 虚高/F1 低 | 部分完成 | 1ep acc 0.6911 / f1w 0.5805；**但阈值调到 0.36 时 f1w=0.6458**（本次盘点实测） | 混淆矩阵 + 阈值敏感性缺 | 是（B2/B3） |
| H4 | SFT 不平衡 F1=0 | 完成（文档） | 平衡采样前后对比在 ARCHITECTURE 3.6 / 踩坑表 | 1K 反例（acc 0.38）方向相反，缺解释 | 是 |
| H5 | AFQMC 1ep ACC < 多数类 | 完成 | dataset_compare.json: acc_minus_majority = -0.0255 | — | 否 |
| H6 | 差值是否落在 CI 内 | **未完成** | 无 CI | — | 是（B4） |

## 3. "假完成"与口径问题清单（本次审计新增）

| # | 问题 | 证据 | 影响 |
|---|---|---|---|
| 1 | **4.1 表的「F1(正例)」列其实是 weighted F1 抄了一遍** | ARCHITECTURE.md:193-196 中 BiEncoder 0.6765/0.6765、CrossEncoder 0.6750/0.6750 两列同值；dataset_compare.json 里 3ep 的 f1_pos 实为 **0.5017** | 4.2 节"BERT 比 SFT 高 12 个点"是 **weighted-F1 − 正类-F1** 的跨口径相减；按同口径，SFT 正类 F1(0.5556) 反而**高于** 3ep BiEncoder(0.5017) |
| 2 | CrossEncoder 3ep 的 0.6750 **没有产物** | outputs/logs/crossencoder_log.json 只有 1 个 epoch；runs/crossencoder-e1 只有 1ep | 4.1 第三行不可复现 → B1 补 3ep |
| 3 | SFT 的 epoch 口径两处不一致 | ARCHITECTURE 4.1 写 3ep；USAGE_GUIDE `11 的实测写 1ep；outputs/logs/sft_results.json 无 epoch 字段 | "SFT 1ep 已最优"只能靠 train_sft.json 的 val_loss 曲线支撑 |
| 4 | 12 层参数量 110M vs 实测 102.27M | _print_param_info 实跑 | RESUME_GUIDE 的"全量 110M"需改口径（110M 是含 pooler 的常见口径，本项目只统计 BertModel 内的 12 层） |
| 5 | RESUME_GUIDE 有"训练后填入"占位 | RESUME_GUIDE.md:17-19 | 典型假完成信号，报告里不得沿用 |
| 6 | 1ep CrossEncoder 的 acc 有两版 | outputs/logs 0.6907/0.5655 vs runs/crossencoder-e1 0.6911/0.5805 | 差 0.01~0.015，来自 batch/取整；报告必须并列并注明来源 |
| 7 | SFT 1K 的退化方向与文档相反 | runs/eval-sft/sft_results.json acc=0.38 < 多数类 0.69，且 f1_pos=0.52（预测偏正例） | 文档只说"不平衡→全预测负类"；1K 平衡样本会退化成"偏正类"，这是**第二个反例**，要进 H4 |

## 4. 缺口 → v2 补全映射

见 experiments/v2/plan.json（38 条 run，按优先级顺序执行，--deadline 08:00 到点停）。
P0：A1（本地 zero-shot）/A2/A3/B1/B4/H6；P1：C1–C4、D1–D3、F1–F4、G1、E2/E4 增量；
P2：G2、E4 全档。E1（API few-shot）与 E3（full_ft）因**无凭证 / 8GB 显存墙**降级为 limitation，写入 LIMITATIONS.md。

## 5. v2 完成情况（回填，2026-11-28 05:40）

**总账**：experiments/v2 共 **42 条 run**（plan 38 + 补跑 4），**36 条 ok、6 条非 ok**（原因见下）。
逐条 cmd / MANIFEST / stdout / sha256 在 §experiments/v2/runs/<id>/§；汇总台账见 §experiments/v2/tables.md§ §12 节。

| 非 ok 的 6 条 | status | 原因 | 处置 |
|---|---|---|---|
| eval-sft5k-500 / eval-sft1k-500 / eval-sft100 / eval-sft500 | failed（5.5 s） | §src_llm/evaluate_sft.py§ 的 §--model_path§ 默认值指向已失效路径 | 失败记录保留；用 §plan_addendum.json§ 以 §-b§ 后缀重跑成功 |
| e4-sft100 / e4-sft500 | missing_artifacts | plan 的 §expect§ 写成 §adapter_config.json§，实际在 §sft_adapter/§ 下 | 训练成功，产物齐全，plan 已修正 |

**关键回填（每条都能在 runs/<id>/MANIFEST.json 里查到）**

| 项 | 结果 | 对 v1 文档的影响 |
|---|---|---|
| A2 冻结 BERT + 线性头 3ep | ACC 0.6650 / F1(正) 0.4225 vs 全量微调 0.6682 / 0.5017 | **新增结论**：ACC 上微调不显著（CI 跨 0），正类 F1 上微调显著必要 |
| A3 12 层 × 3ep | ACC 0.7187 / F1(正) 0.5370 / AUC 0.7594 | 印证 6.2 的"+3~8 点"（+4.9），但只在 3ep 成立（1ep 只 +1.2） |
| B1 3 seed × 3 方法 | cosine 0.6705±0.0011、triplet 0.6672±0.0065、CE 0.6928±0.0017 | **推翻**"Cosine 显著优于 Triplet"（ΔACC 不显著）；**推翻**"CE 显著更优"（ΔACC 不显著） |
| B4/H6 配对 bootstrap | 12 组对比，4 组 ΔACC 显著、8 组不显著 | 把"ACC 差 1~2 点"的结论全部降级 |
| C1 max_length | 32 / 64 / 128 = 0.6566 / 0.6645 / 0.6566 | 128 无收益；32 可省 40% 时间 |
| C2 batch | 16 / 32 / 64 = 0.6576 / 0.6645 / 0.6629 | 差异在噪声内 |
| C3 lr | 1e-5 / 2e-5 / 5e-5 = 0.6701 / 0.6645 / **0.6814** | **与文档"2e-5 最优"相反**（1ep 口径） |
| C4 训练集规模 | 25/50/100% = 0.6432 / 0.6622 / 0.6645 | 50% 就饱和 |
| D1 课程式难负例 | ACC 0.6404 / AUC 0.5699 | **比一次性挖矿更差**，"先易后难"救不了 |
| D2 在线难负例 3ep | ACC 0.6631 / AUC 0.6713 | 仍负收益（ΔF1(正) −0.070，显著） |
| D3 SimCSE 3ep | ACC 0.6441 / AUC 0.6136 | 负收益（与"改善 FN"的预期相反） |
| F1 延迟 | BE 6.26 ms / CE 3.03 ms（P50, batch=1） | 修正"CE 数十毫秒" |
| F2 参数量 | 4L 45.56M / 8L 73.92M / 12L **102.27M** / LoRA 1.08M(0.2189%) | 修正"12 层 110M" |
| F3 级联 | Recall@20 0.671；端到端 F1w 0.6285 vs 单阶段 0.6458 | 级联是成本手段，不是精度手段 |
| F4 FAISS | Top-5 与 numpy 完全一致，范数=1.0 | "可直接接向量库"从口说变断言 |
| G1 3ep→LCQMC | AUC 0.7451→0.7554；重搜阈值 ACC 0.5318→0.6862 | 阈值不移植代价 13~15 点 |
| G2 LCQMC 预热→AFQMC | ACC 0.6696 vs 从零 3ep 0.6682；ΔF1(正) −0.021（显著负） | **6.1 的"预热"承诺被证伪**（本规模下） |
| E4 100/500 条 LoRA | 100 条 ACC 0.385；500 条 ACC 0.685 但 **F1(正)=0.000** | 0.5B 的 few-shot 门槛在 5K；parse_fail=0 会骗人 |
| A1 本地 zero-shot | Qwen2-0.5B ACC 0.3700（低于多数类） | 生成式能力由规模主导 |

**仍未完成（详见 LIMITATIONS.md）**：E1（API few-shot，无 key）、E3（full_ft，8GB 显存墙）、E2 的 34K 档（时间墙）、G2 的多 seed 与更长训练。

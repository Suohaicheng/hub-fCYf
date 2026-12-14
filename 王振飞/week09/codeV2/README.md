# 金融公告事件 Agent：Model + Harness

本作业在 `codeV2` 中独立实现。用户输入金融公告或相关问题，大模型决定是否调用工具、调用哪个工具、是否继续；Harness 执行调用、记录轨迹、限制步数和处理失败。网页可切换 Function Calling、CLI、MCP 三种**真实接入路径**。

代码按业务工具、接入方式、共享循环和使用入口分层；文件职责及调用顺序见 [ARCHITECTURE.md](ARCHITECTURE.md)。

## 模型和工具

- **决策模型**：OpenAI 兼容的聊天模型，由 `LLM_*` 环境变量指定。它负责工具选择和最终回答，不重新训练。
- **任务模型**：`week07/diyCode/outputs/bert_linear.pt` 或 `bert_crf.pt`；`extract_events` 使用第 7 周现有权重和事件 schema。
- **检索方法**：`search_similar_events` 复用第 8 周字符 BM25 的方法，在第 7 周开发集抽取的固定小型公告库上做词面检索。它**不是**第 8 周训练的 BiEncoder；当前现有 checkpoint 文件名与服务默认路径不匹配，且来自其他数据集，不把它的分数冒充金融事件语义相似度。
- **其他工具**：`get_event_schema` 查事件类型/角色；`compare_texts` 给两段文本的字符与双字 Jaccard 词面分数，无“同一事件”判定阈值。

无关问题、寒暄和功能介绍允许模型直接回答，轨迹应为零工具调用。抽取结果存在警告或没有事件时应提示人工复核。

## 运行

在本目录执行，建议使用包含第 7 周 PyTorch、Transformers 的 Python 环境：

本机已有完整依赖的环境是 `D:\miniconda3\envs\py312`。用该环境启动网页或运行自检即可；MCP 模式会用当前 Python 自动启动独立的 stdio 服务进程，不需要另开终端。也可以在其他环境中先安装 `requirements.txt`。

```powershell
python -m pip install -r requirements.txt
# 在本目录 .env 中填写 LLM_API_KEY；按所用服务调整 LLM_BASE_URL、LLM_MODEL
python -m uvicorn web.app:app --host 127.0.0.1 --port 8022
```

浏览器打开 `http://127.0.0.1:8022`。网页按轮展示传给模型的完整消息、可用工具定义、模型返回、工具观察、耗时、token 用量和最终答案，也可下载完整 JSON 轨迹。新轨迹的 `model_calls` 把每次请求与响应配成一组；`model_turns` 为兼容旧读取脚本而保留。轨迹不包含模型内部隐藏推理，也不包含 API Key。

命令行也能运行：

```powershell
python main.py "请分析公告：甲公司拟回购股份。" --mode function_call
python main.py "股份回购允许哪些角色？" --mode cli --json
python main.py "查找与公司回购股份相似的历史公告" --mode mcp
```

`.env` 已被 Git 忽略；`.env.example` 是可分享的空白模板。系统环境变量如已设置同名值，会优先于 `.env`。如果未填写大模型密钥，网页健康状态仍可访问，但真实 Agent 无法生成回答。`eval/transport_selftest.py` 使用脚本模型，仅用于检查三条工具接入路径，不代表大模型效果。

## 测评实验

`eval/cases.json` 固定 12 题，包含事件抽取、检索、文本比较、schema 查询与无关问题。运行：

```powershell
python eval/transport_selftest.py
python eval/harness_selftest.py
python eval/run_eval.py
```

`run_eval.py` 依次跑 Function Calling、CLI、MCP 和无工具对照组；结果保存到 `outputs/eval/agent_eval_*.json` 和 `.md`。自动指标包括完成题数、预期工具是否调用、零工具边界题、有无最终回答、工具错误数；JSON 保留每题完整轨迹，供人工核对答案的原文依据和是否臆造。**工具选择正确不等于事实正确**。没有 API Key 时脚本直接退出，不生成虚构分数。

## 设计说明

| 模式 | 模型看到的工具 | 实际执行路径 |
|---|---|---|
| Function Calling | 四个结构化工具 | 当前进程调用 Python 函数 |
| CLI | 一个 `run_cli(command)` | 白名单子命令，经独立 Python 子进程执行，`shell=False` |
| MCP | MCP 服务自动发现的四个工具 | 独立 stdio MCP 进程，经 JSON-RPC 调用 |

三条路径最终共享 `agent_app/tools/` 的业务实现、`agent_app/harness.py` 的循环和同一份轨迹格式。CLI 白名单拒绝未知子命令；MCP 返回结构化结果的 JSON 字符串，避免错误类型在传输中丢失。

## 边界

- 第 7 周 BERT 主要用句级单事件数据训练，长文、多事件和无事件文本均可能失败；输出不应当视为已核实事实。
- 历史库是固定的本地教学样本，不是实时公告；BM25 与 Jaccard 是词面方法，不具备金融事件同一性判定能力。
- 本项目默认读取同级 `week07` 目录中的模型与数据；移动项目时需要一并调整路径。
- 真实模型 API 的费用、配额、可用模型名由所选服务决定；本项目不在代码中保存密钥。

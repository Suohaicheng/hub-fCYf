# FitAgent · 第九周作业「自己设计工具让大模型完成工具调用」

一个**刻意做小、但把坑踩全**的 Agent 作业：七个纯本地工具 + 一条手写 ReAct 循环 +
三种接入方式 + 一套规则化评测 + 五个对照实验。

- 业务很轻：个人健康记录（体重、体脂、睡眠、静息心率、步数、运动、食物热量），
  一份 100 天的本地 JSON，零外网依赖，`seed` 固定，任何人任何时间重跑结果一致。
- harness 很全：PPT 里讲到的每一个点——最小循环、三个坑、四类病、失败三态、
  三种接法、返回即提示词、L1~L4 评测、双轨指标、溯源率、判分器自检——都在这套代码里有一个位置。

先看结论和完整分析，读 [`REPORT.md`](REPORT.md)。报告里有：四组基线（0 分 vs 93.8~100 分）、
同一配置连跑三次的方差（32/32/30）、五个对照实验的真实数据、九个我自己踩的坑，
以及一份「对照 PPT 逐条核对、包括没做到的」清单。

---

## 一、五分钟跑起来

```bash
conda activate py312
pip install -r requirements.txt

# DeepSeek 的 key（环境变量已有就跳过）
export DEEPSEEK_API_KEY=sk-xxxx

python cli.py tools                          # 1. 看七个工具的 schema
python cli.py ask "我今天体重多少"            # 2. 跑一道题，看轨迹逐步打出来
python cli.py selftest                       # 3. 判分器自检：10 条坏轨迹必须全判失败
python cli.py eval --modes function_call     # 4. 跑 32 条评测，出双轨分数
python cli.py exp all                        # 5. 五个对照实验
```

Windows 下如果中文乱码，先 `set PYTHONIOENCODING=utf-8`（代码里也做了兜底）。

## 二、目录

```
作业/
├─ cli.py                    统一入口（ask / tools / eval / selftest / exp）
├─ fitagent/                 核心：Agent 的「骨架」
│  ├─ loop.py                ★ ReAct 主循环 + ToolProvider 契约 + 步数收尾
│  ├─ messages.py            ★ 四个消息构造器 + terse/plain/full 三档
│  ├─ tools.py               七个工具的实现、schema、分发、失败注入
│  ├─ providers.py           三种接法：FunctionCall / CLI / MCP
│  ├─ mcp_server.py          MCP server（能力声明一次，所有客户端复用）
│  ├─ toolcli.py             CLI 模式的工具本体（可脱离 Agent 单独用）
│  ├─ store.py               本地数据层 + 失败注入
│  ├─ llm.py                 统一 LLM 客户端（只依赖 OpenAI 兼容接口）
│  ├─ trajectory.py          轨迹结构（三种接法共用一份）
│  ├─ runner.py              选一个 Provider，跑同一条循环
│  └─ config.py              环境变量与路径
├─ data/
│  ├─ generate_data.py       确定性生成器（seed 固定）
│  └─ records.json           100 天记录 / 37 条运动 / 40 种食物
├─ eval/
│  ├─ cases.json             32 条用例：L1~L4 各 8 条
│  ├─ judge.py               ★ 规则判分 + 溯源率 + 双轨汇总
│  ├─ selftest.py            判分器自检（10 条坏轨迹）
│  └─ run_eval.py            跑评测、出报告
├─ experiments/
│  ├─ e1_message_style.py    错误消息三档 → 行为差异
│  ├─ e2_tool_description.py 描述含糊 vs 清晰 → 选择准确率
│  ├─ e3_context_budget.py   同一段数据的 token 开销
│  ├─ e4_pitfalls.py         三个坑：错误写法 vs 正确写法
│  └─ e5_three_modes.py      三种接法同题对比 + 纯调用开销
└─ outputs/                  评测与实验产物（json + md + log）
```

## 三、七个工具

| 工具 | 作用 | 为什么需要它 |
| --- | --- | --- |
| `get_daily_record(date)` | 某一天的体征快照 | 与下一个构成「近义工具对」，演示乱选工具 |
| `list_daily_records(start,end,limit)` | 区间体征列表 | 长列表 → 演示上下文膨胀与截断 |
| `list_workouts(start,end,limit)` | 区间运动 + 合计 | 多步编排里的第二步 |
| `calc_stats(start,end,metric,operation)` | 平均/合计/最值/变化量 | 让模型别心算（心算错会被判编造） |
| `calc_bmi(height,weight)` | BMI + 中国成人分级 | 「计算器」路线 |
| `calc_energy_gap(intake,burn)` | 热量缺口 → 每周体重变化 | 计算型问题 |
| `search_food_calorie(keyword,limit)` | 食物热量检索 | 知识检索，能造「查不到」与超时 |

失败可在两处稳定复现，不用等接口碰巧挂：

```bash
# 真实空结果：这天没称重
python cli.py ask "2026年11月25日我的体重是多少"

# 注入故障：503 / 超时
python cli.py ask "查一下我12月9日的体重" --inject daily:exec_error
python cli.py ask "鸡胸肉热量" --inject food:timeout
```

## 四、常用命令

```bash
# 三种接法，同一个问题
python cli.py ask "我今天体重多少" --mode function_call
python cli.py ask "我今天体重多少" --mode cli
python cli.py ask "我今天体重多少" --mode mcp
python cli.py ask "我今天体重多少" --mode no_tools        # 对照组：不给工具

# 消息措辞三档（业务逻辑不动，只换文案）
MESSAGE_STYLE=terse python cli.py ask "2026年11月25日我的体重是多少"
MESSAGE_STYLE=full  python cli.py ask "2026年11月25日我的体重是多少"

# 评测
python cli.py eval --modes function_call,no_tools
python cli.py eval --modes cli --limit 8

# CLI 模式下的工具本体可以单独用（调试点友好）
python fitagent/toolcli.py stats --start 2026-11-01 --end 2026-11-30 --op mean
```

## 五、环境变量

| 变量 | 默认 | 说明 |
| --- | --- | --- |
| `DEEPSEEK_API_KEY` / `LLM_API_KEY` | — | 必填，二选一 |
| `LLM_BASE_URL` | `https://api.deepseek.com` | 换网关只改这里 |
| `LLM_MODEL` | `deepseek-flash` | 可换任意 OpenAI 兼容模型 |
| `MESSAGE_STYLE` | `full` | 工具消息档位：`terse` / `plain` / `full` |
| `FIT_FAIL_INJECT` | — | 失败注入，如 `daily:exec_error,food:timeout` |

## 六、三个设计取舍（为什么这么写）

1. **业务做小，边界做全。** 工具本身没什么业务复杂度，复杂度全放在「消息怎么写」上。
   这一讲真正要练的是「返回值即提示词」，不是业务系统。
2. **数据本地化、确定性。** 评测要求「同一条题今天过、明天还过」。数据用固定 seed 生成，
   「今天」锚定在数据截止日，几个月后重跑仍是同一批数。
3. **接法做成薄壳。** 循环一行不改，只换 `ToolProvider`。这样前端与评测只写一遍，
   三种接法的分数才可比——否则差的那部分分不清是能力还是接法。

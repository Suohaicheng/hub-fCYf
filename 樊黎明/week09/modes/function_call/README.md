# modes/function_call —— 进程内函数调用（最短路径）

**一句话定位**：把工具 schema 原样交给模型，模型返回 `tool_calls`，我们在同一个进程里直接调 Python 函数。

**怎么跑**

```powershell
python main.py "5+3 等于几" --mode function_call
python main.py "帮我判断这两句话是不是一个意思：'贵州茅台发布年报' 和 '茅台公布年度报告'" --mode function_call
```

**这一层只有 29 行**：`openai_tools()` 返回 `registry.get_specs()`；`call()` 直接 `registry.dispatch()`。
没有子进程、没有协议层、没有序列化 —— 所以它最快（实测热连接 17 ms），也最适合起步。

**代价**：工具清单每轮都要进 prompt，工具越多越贵；schema 写不严谨时模型会「自己凑参数」。

**产物**：终端打印轨迹；`--json` 输出完整轨迹 JSON。

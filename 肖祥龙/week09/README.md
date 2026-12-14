# 文本匹配工具

三个入口调用同一个 BiEncoder，使用 `week08/study/model_hard_negatives` 下的最佳检查点和 `week08/pretrain_models/bert-base-chinese`。首次调用时加载本地模型。检测到 CUDA 时使用 GPU，否则使用 CPU。

## 安装和验证

在仓库根目录用同一个 Python 3.11+ 环境运行。GPU 推理需要当前环境里的 PyTorch 支持 CUDA。

```powershell
python -m pip install -r week09/requirements.txt
python week09/main.py
```

`main()` 启动后会提示输入两句话，每输入一句按一次回车。CLI、MCP 和函数调用会处理同一组输入，程序会输出并比较三路结果。任一路失败或结果不一致时返回非零退出码。异常分支可以用以下命令单独验证。

```powershell
python -m unittest discover -s week09 -v
```

## 三种调用方式

**函数调用**可在 `week09` 下导入 `function_call.TOOLS` 作为 OpenAI 兼容的 `tools`，并将消息字典中的 `tool_calls` 列表交给 `dispatch_tool_calls()`。`main.py` 用你输入的句子构造示例消息，整个演示只运行本地模型。

**CLI** 接收两个非空文本。成功时标准输出是一条 JSON，失败信息写入标准错误。

```powershell
python week09/cli.py "花呗怎么还款" "如何修改登录密码"
```

**MCP** 通过 stdio 注册 `match_texts`，接收 `sentence1` 和 `sentence2`。在支持 stdio 的客户端中配置 Python 与脚本的绝对路径，以下是 Windows 示例。

```json
{
  "mcpServers": {
    "week09-text-matching": {
      "command": "C:/Users/LONG/.conda/envs/py312/python.exe",
      "args": ["-X", "utf8", "D:/workspace/study/project/test/week09/mcp_server.py"]
    }
  }
}
```

三个入口都返回 `score`（余弦相似度，范围 `[-1, 1]`）、`threshold`（检查点中的阈值）、`label`（分数达到阈值为 `1`，否则为 `0`）和 `model`（模型标识）。

## 常见失败

- 子进程启动失败或 MCP 断连时，检查解释器、脚本路径和当前环境中的依赖。`main.py` 会指出失败的入口和操作。
- `main.py` 给 CLI 子进程以及 MCP 的启动、握手、工具发现和每次调用分别设置 120 秒上限。直接连接 MCP 服务时，超时由所用客户端设置。首次调用包含模型加载时间。
- CLI 输出为空、JSON 无效或 MCP 缺少结构化结果时，`main.py` 会将该入口标记为失败。模型文件缺失时，错误会显示相应路径。

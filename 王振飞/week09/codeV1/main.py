"""项目入口：python main.py 启动网页服务；带 --question 时运行单次模型计算。"""
import argparse

if __name__ == "__main__":
    import uvicorn

    parser = argparse.ArgumentParser(description="工具驱动的网页版计算器")
    parser.add_argument("--port", type=int, default=8023)
    parser.add_argument("--question", help="直接运行一次模型计算，并保存轨迹")
    parser.add_argument("--mode", choices=["function_call", "mcp", "cli"], default="function_call")
    args = parser.parse_args()
    if args.question:
        # 命令行计算同样走完整 Agent 循环，并保存与网页一致的轨迹文件。
        from calculator.agent import run_agent
        trace = run_agent(args.question, mode=args.mode)
        print(trace["final_answer"] or trace.get("error", ""))
        print(f"mode={trace['mode']} status={trace['status']} trace_id={trace['id']}")
        raise SystemExit(0 if trace["status"] == "completed" else 1)
    else:
        # 监听本机地址；浏览器访问 http://127.0.0.1:8023（端口可用 --port 修改）。
        uvicorn.run("calculator.server:app", host="127.0.0.1", port=args.port)

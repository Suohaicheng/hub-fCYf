"""等待搜索服务就绪（供 start_search.bat 调用）。成功 exit 0，超时 exit 1。"""
import sys, time, urllib.request

url = f"http://127.0.0.1:{sys.argv[1] if len(sys.argv) > 1 else '8008'}/stats"
deadline = time.time() + (int(sys.argv[2]) if len(sys.argv) > 2 else 120)
while time.time() < deadline:
    try:
        with urllib.request.urlopen(url, timeout=2) as r:
            if r.status == 200:
                print("ready")
                sys.exit(0)
    except Exception:
        pass
    time.sleep(1.5)
print("timeout")
sys.exit(1)

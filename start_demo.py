"""Start the local demo independently of Codex and open it once it is ready."""
import argparse
import os
from pathlib import Path
import socket
import subprocess
import sys
import time
import urllib.error
import urllib.request
import webbrowser

ROOT = Path(__file__).resolve().parent
URL = "http://127.0.0.1:8501"


def healthy():
    try:
        opener = urllib.request.build_opener(urllib.request.ProxyHandler({}))
        with opener.open(URL + "/_stcore/health", timeout=1) as response:
            return response.status == 200 and response.read(128).strip() == b"ok"
    except (OSError, urllib.error.URLError):
        return False


def open_page(no_browser):
    print("课程评价系统已就绪：" + URL, flush=True)
    if not no_browser:
        if not webbrowser.open(URL):
            print("浏览器未能自动打开，请手动访问上方网址。", flush=True)


def main(no_browser=False):
    app = ROOT / "outputs" / "app.py"
    if not app.is_file():
        print(f"找不到页面程序：{app}", flush=True)
        return 1
    if healthy():
        open_page(no_browser)
        return 0
    with socket.socket() as probe:
        if probe.connect_ex(("127.0.0.1", 8501)) == 0:
            print("8501 端口被其他服务占用，请关闭占用程序后重试。", flush=True)
            return 1
    env = os.environ.copy()
    env["STREAMLIT_BROWSER_GATHER_USAGE_STATS"] = "false"
    env["PYTHONIOENCODING"] = "utf-8"
    command = [sys.executable, "-X", "utf8", "-m", "streamlit", "run", str(app),
               "--server.address", "127.0.0.1", "--server.port", "8501",
               "--server.headless", "true"]
    print("正在启动课程评价系统，请稍候…", flush=True)
    print("使用期间保留此窗口；按 Ctrl+C 或关闭窗口可停止服务。", flush=True)
    child = subprocess.Popen(command, cwd=ROOT, env=env, stdin=subprocess.DEVNULL)
    try:
        deadline = time.monotonic() + 90
        while time.monotonic() < deadline:
            if child.poll() is not None:
                print("启动失败，请查看上方错误信息。", flush=True)
                return child.returncode or 1
            if healthy():
                open_page(no_browser)
                return child.wait()
            time.sleep(0.3)
        print("服务启动超时，请查看上方错误信息。", flush=True)
        return 1
    except KeyboardInterrupt:
        print("正在停止服务…", flush=True)
        return 0
    finally:
        if child.poll() is None:
            child.terminate()
            try:
                child.wait(timeout=10)
            except subprocess.TimeoutExpired:
                child.kill()
                child.wait()


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--no-browser", action="store_true")
    args = parser.parse_args()
    sys.exit(main(args.no_browser or os.environ.get("COURSE_SENTIMENT_NO_BROWSER") == "1"))

"""一键部署脚本：检查 Docker、生成 .env、构建并启动服务、等待健康检查。

用法（Windows / macOS / Linux 通用）：
    python scripts/quickstart.py
    python scripts/quickstart.py --open

说明：
- 默认不会自动打开浏览器，只打印访问地址；加 --open 才会打开。
- 没有 .env 时会自动从 .env.example 生成，并写入随机数据库密码与随机 API Key。
- 已经启动过时再次运行会直接提示访问地址，不会重复构建。
"""

from __future__ import annotations

import argparse
import json
import re
import secrets
import socket
import subprocess
import sys
import time
import urllib.request
import webbrowser
from pathlib import Path
from typing import Dict, List, Optional, Tuple

BASE_DIR = Path(__file__).resolve().parent.parent
ENV_FILE = BASE_DIR / ".env"
ENV_EXAMPLE = BASE_DIR / ".env.example"
APP_URL = "http://127.0.0.1:8000"
HEALTH_URL = f"{APP_URL}/api/health"

PLACEHOLDER_DB_PASSWORDS = {"", "your_postgres_password_here"}
PLACEHOLDER_DEEPSEEK_KEYS = {
    "",
    "your_deepseek_api_key_here",
    "sk-xxxxxxxxxxxxxxxx",
    "change-me",
}


def _setup_console() -> None:
    """尽量让 Windows 控制台正常显示中文。"""
    for stream in (sys.stdout, sys.stderr):
        if hasattr(stream, "reconfigure"):
            try:
                stream.reconfigure(encoding="utf-8", errors="replace")
            except Exception:
                pass


def info(message: str) -> None:
    print(f"[信息] {message}", flush=True)


def warn(message: str) -> None:
    print(f"[提示] {message}", flush=True)


def error(message: str) -> None:
    print(f"[错误] {message}", flush=True)


def _run(cmd: List[str], *, capture: bool = False, timeout: Optional[float] = None) -> subprocess.CompletedProcess:
    return subprocess.run(
        cmd,
        cwd=str(BASE_DIR),
        capture_output=capture,
        text=True,
        encoding="utf-8",
        errors="replace",
        timeout=timeout,
    )


def _docker_ready() -> bool:
    try:
        version = _run(["docker", "--version"], capture=True, timeout=20)
    except FileNotFoundError:
        error("没有检测到 Docker。请先安装 Docker Desktop（Windows / macOS）或 Docker Engine（Linux），安装后重新运行本脚本。")
        return False
    except subprocess.TimeoutExpired:
        error("执行 docker --version 超时，请检查 Docker 是否正常。")
        return False
    if version.returncode != 0:
        error("Docker 命令不可用。请确认已安装 Docker 并已加入系统 PATH。")
        return False

    try:
        daemon = _run(["docker", "info"], capture=True, timeout=30)
    except subprocess.TimeoutExpired:
        error("Docker 服务没有响应。请先打开 Docker Desktop，等它启动完成后再运行本脚本。")
        return False
    if daemon.returncode != 0:
        error("Docker 已安装但服务没有启动。请先打开 Docker Desktop（或启动 Docker 服务），等状态变成运行中后再试。")
        return False
    return True


def _compose_cmd() -> Optional[List[str]]:
    for candidate in (["docker", "compose"], ["docker-compose"]):
        try:
            result = _run(candidate + ["version"], capture=True, timeout=20)
        except Exception:
            continue
        if result.returncode == 0:
            return candidate
    return None


def _port_in_use(port: int, host: str = "127.0.0.1") -> bool:
    try:
        with socket.create_connection((host, port), timeout=0.6):
            return True
    except OSError:
        return False


def _health(timeout: float = 2.0) -> Optional[Dict]:
    try:
        with urllib.request.urlopen(HEALTH_URL, timeout=timeout) as response:
            raw = response.read().decode("utf-8", errors="replace")
            data = json.loads(raw)
            return data if isinstance(data, dict) else None
    except Exception:
        return None


def _env_key_pattern(key: str) -> re.Pattern:
    return re.compile(rf"^\s*{re.escape(key)}\s*=")


def _get_env_value(lines: List[str], key: str) -> str:
    pattern = _env_key_pattern(key)
    for line in lines:
        if pattern.match(line):
            return line.split("=", 1)[1].strip()
    return ""


def _set_env_value(lines: List[str], key: str, value: str) -> List[str]:
    pattern = _env_key_pattern(key)
    for index, line in enumerate(lines):
        if pattern.match(line):
            newline = "\n" if line.endswith("\n") else ""
            lines[index] = f"{key}={value}{newline}"
            return lines
    if lines and not lines[-1].endswith("\n"):
        lines[-1] += "\n"
    lines.append(f"{key}={value}\n")
    return lines


def _random_password() -> str:
    return secrets.token_urlsafe(18)


def _random_api_key() -> str:
    return "np-" + secrets.token_urlsafe(24)


def _prompt_deepseek_key() -> str:
    try:
        return input("请输入 DeepSeek API Key（直接回车跳过，之后可在 .env 里补填）：").strip()
    except (EOFError, KeyboardInterrupt):
        print()
        return ""


def _ensure_env() -> Tuple[str, bool]:
    """生成或补全 .env，返回 (API Key, 是否已配置 DeepSeek Key)。"""
    if ENV_FILE.exists():
        lines = ENV_FILE.read_text(encoding="utf-8").splitlines(keepends=True)
        info("检测到已有 .env，将保留现有配置并补全缺失项。")
    else:
        if not ENV_EXAMPLE.exists():
            raise RuntimeError(f"缺少配置模板：{ENV_EXAMPLE}")
        lines = ENV_EXAMPLE.read_text(encoding="utf-8").splitlines(keepends=True)
        info("未找到 .env，已根据 .env.example 生成。")

    db_password = _get_env_value(lines, "NOVEL_DB_PASSWORD")
    if db_password in PLACEHOLDER_DB_PASSWORDS:
        db_password = _random_password()
        lines = _set_env_value(lines, "NOVEL_DB_PASSWORD", db_password)
        info("已生成随机数据库密码并写入 .env。")

    api_keys_raw = _get_env_value(lines, "AGENT_API_KEYS")
    api_key = ""
    if not api_keys_raw or "change-me" in api_keys_raw:
        api_key = _random_api_key()
        lines = _set_env_value(lines, "AGENT_API_KEYS", f"{api_key}:local")
        info("已生成随机 API Key 并写入 .env。")
    else:
        api_key = api_keys_raw.split(",", 1)[0].split(":", 1)[0].strip()

    deepseek_key = _get_env_value(lines, "DEEPSEEK_API_KEY").strip()
    if deepseek_key.lower() in PLACEHOLDER_DEEPSEEK_KEYS:
        entered = _prompt_deepseek_key()
        if entered:
            lines = _set_env_value(lines, "DEEPSEEK_API_KEY", entered)
            deepseek_key = entered
            info("已写入 DeepSeek API Key。")
        else:
            lines = _set_env_value(lines, "DEEPSEEK_API_KEY", "")
            deepseek_key = ""
            warn("没有填写 DeepSeek Key：服务仍可启动和浏览，但暂时不能润色。之后在 .env 填好 DEEPSEEK_API_KEY 并重启即可。")
    else:
        info("已读取 .env 中的 DeepSeek Key。")

    ENV_FILE.write_text("".join(lines), encoding="utf-8")
    return api_key, bool(deepseek_key)


def _running_services(compose: List[str]) -> set:
    try:
        result = _run(compose + ["ps", "--status", "running", "--services"], capture=True, timeout=30)
    except Exception:
        return set()
    if result.returncode != 0:
        return set()
    return {line.strip() for line in result.stdout.splitlines() if line.strip()}


def _print_summary(api_key: str, deepseek_configured: bool) -> None:
    print()
    print("=" * 56)
    print("启动完成")
    print(f"访问地址：{APP_URL}")
    print(f"API Key（脚本/高级接口用）：{api_key or '（未生成，请查看 .env 的 AGENT_API_KEYS）'}")
    if deepseek_configured:
        print("DeepSeek Key：已配置，可以开始润色。")
    else:
        print("DeepSeek Key：未配置，暂时不能润色；请在 .env 填写 DEEPSEEK_API_KEY 后重启 api/worker。")
    print("停止服务：docker compose down")
    print("重新启动：python scripts/quickstart.py")
    print("=" * 56)
    print("浏览器不会自动打开；请手动打开上面的地址，或运行 python scripts/quickstart.py --open")
    print()


def main() -> int:
    parser = argparse.ArgumentParser(description="一键部署小说润色系统（Docker Compose）")
    parser.add_argument("--open", action="store_true", help="启动完成后自动打开浏览器")
    parser.add_argument("--timeout", type=int, default=600, help="等待服务就绪的最长秒数（默认 600）")
    args = parser.parse_args()

    # 端口 8000 已被占用：先判断是不是本系统已经在运行
    if _port_in_use(8000):
        health = _health()
        if health and health.get("status") in ("ok", "degraded"):
            api_key = ""
            if ENV_FILE.exists():
                lines = ENV_FILE.read_text(encoding="utf-8").splitlines(keepends=True)
                raw_keys = _get_env_value(lines, "AGENT_API_KEYS")
                api_key = raw_keys.split(",", 1)[0].split(":", 1)[0].strip()
            info("检测到服务已经在运行，无需重复启动。")
            _print_summary(api_key, bool(health.get("api_key_configured")))
            if args.open:
                webbrowser.open(APP_URL)
            return 0
        error("本机 8000 端口已被其他程序占用，无法启动服务。请关闭占用 8000 端口的程序后重试。")
        return 1

    if not _docker_ready():
        return 1

    compose = _compose_cmd()
    if not compose:
        error("没有找到 docker compose 命令。请升级 Docker Desktop，或确认已安装 Docker Compose 插件。")
        return 1

    if _port_in_use(5433) and "db" not in _running_services(compose):
        error("本机 5433 端口已被占用（可能是本机已有的 PostgreSQL 或其他容器）。请先释放 5433 端口，或在 .env 中调整数据库端口映射后重试。")
        return 1

    try:
        api_key, deepseek_configured = _ensure_env()
    except Exception as exc:  # noqa: BLE001
        error(f"准备配置文件失败：{exc}")
        return 1

    info("正在构建并启动数据库、API 和 Worker。")
    info("首次构建会下载 Python 依赖并可能拉取镜像；终端长时间停在某一步通常是正在下载，具体耗时取决于网络，请耐心等待。")
    info("如果想看更详细的构建进度，可以另开终端执行：docker compose build --progress plain")
    try:
        result = _run(compose + ["up", "-d", "--build"], timeout=None)
    except KeyboardInterrupt:
        print()
        warn("已取消启动。")
        return 130
    except Exception as exc:  # noqa: BLE001
        error(f"执行 docker compose 失败：{exc}")
        return 1
    if result.returncode != 0:
        error("Docker Compose 启动失败。可以运行下面的命令查看详细日志：")
        print("    docker compose logs --tail 100 api worker db")
        return 1

    print()
    info("容器已启动，正在等待服务就绪。首次启动会自动下载 BGE 向量模型，下载快慢取决于网络，请耐心等待...")
    deadline = time.time() + max(30, int(args.timeout))
    last_dot = time.time()
    health: Optional[Dict] = None
    while time.time() < deadline:
        health = _health()
        if health and health.get("status") == "ok":
            break
        if time.time() - last_dot >= 3:
            print(".", end="", flush=True)
            last_dot = time.time()
        time.sleep(1.5)
    else:
        print()
        error(f"等待服务就绪超时（{args.timeout} 秒）。可能是数据库还没起来、端口冲突，或向量模型下载失败。")
        print("请运行下面的命令查看日志：")
        print("    docker compose logs --tail 100 api worker db")
        return 1
    print()

    deepseek_configured = bool(health.get("api_key_configured"))
    _print_summary(api_key, deepseek_configured)
    if args.open:
        webbrowser.open(APP_URL)
    return 0


if __name__ == "__main__":
    _setup_console()
    try:
        raise SystemExit(main())
    except KeyboardInterrupt:
        print("\n已取消。")
        raise SystemExit(130)
    except Exception as exc:  # noqa: BLE001
        error(f"启动失败：{exc}")
        raise SystemExit(1)

"""一键备份脚本：把 PostgreSQL、data/、core_assets/ 打包到 backup/ 目录。

用法：
    python scripts/backup.py

说明：
- 依赖正在运行的 Docker Compose 数据库容器（db 服务）。
- 不会把 .env（含密钥）打进备份包；换电脑恢复时请另外保留 .env。
- 备份文件默认保存在项目根目录的 backup/ 下，文件名带时间戳。
"""

from __future__ import annotations

import argparse
import json
import subprocess
import sys
import zipfile
from datetime import datetime
from pathlib import Path
from typing import Dict, List, Optional

BASE_DIR = Path(__file__).resolve().parent.parent
ENV_FILE = BASE_DIR / ".env"
BACKUP_DIR = BASE_DIR / "backup"
DEFAULT_DB_USER = "postgres"
DEFAULT_DB_NAME = "novel_polisher"


def _setup_console() -> None:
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
        timeout=timeout,
    )


def _read_env() -> Dict[str, str]:
    values: Dict[str, str] = {}
    if not ENV_FILE.exists():
        return values
    for line in ENV_FILE.read_text(encoding="utf-8", errors="replace").splitlines():
        text = line.strip()
        if not text or text.startswith("#") or "=" not in text:
            continue
        key, value = text.split("=", 1)
        values[key.strip()] = value.strip().strip('"').strip("'")
    return values


def _compose_cmd() -> Optional[List[str]]:
    for candidate in (["docker", "compose"], ["docker-compose"]):
        try:
            result = _run(candidate + ["version"], capture=True, timeout=20)
        except Exception:
            continue
        if result.returncode == 0:
            return candidate
    return None


def _db_service_running(compose: List[str]) -> bool:
    try:
        result = _run(compose + ["ps", "--status", "running", "--services"], capture=True, timeout=30)
    except Exception:
        return False
    if result.returncode != 0:
        return False
    services = result.stdout.decode("utf-8", errors="replace").splitlines()
    return "db" in {line.strip() for line in services if line.strip()}


def _dump_database(compose: List[str], db_user: str, db_name: str) -> bytes:
    cmd = compose + [
        "exec", "-T", "db",
        "pg_dump", "-U", db_user, "-d", db_name,
        "--clean", "--if-exists", "--no-owner", "--no-privileges",
    ]
    result = _run(cmd, capture=True, timeout=600)
    if result.returncode != 0:
        detail = result.stderr.decode("utf-8", errors="replace").strip()
        raise RuntimeError(f"pg_dump 执行失败：{detail[:500]}")
    if not result.stdout:
        raise RuntimeError("pg_dump 没有输出任何内容")
    return result.stdout


def _collect_files(folder: Path) -> List[Path]:
    if not folder.exists():
        return []
    files: List[Path] = []
    for path in sorted(folder.rglob("*")):
        if not path.is_file():
            continue
        if "__pycache__" in path.parts or path.suffix in {".pyc", ".pyo"}:
            continue
        files.append(path)
    return files


def main() -> int:
    parser = argparse.ArgumentParser(description="备份小说润色系统的数据库、data/ 和 core_assets/")
    parser.add_argument("--output", help="备份 zip 文件路径（默认放到 backup/ 下）")
    args = parser.parse_args()

    compose = _compose_cmd()
    if not compose:
        error("没有找到 docker compose 命令。请确认已安装并启动 Docker Desktop / Docker Engine。")
        return 1
    if not _db_service_running(compose):
        error("数据库容器（db）没有在运行。请先运行 python scripts/quickstart.py 或 docker compose up -d db，再执行备份。")
        return 1

    env = _read_env()
    db_user = env.get("NOVEL_DB_USER") or DEFAULT_DB_USER
    db_name = env.get("NOVEL_DB_NAME") or DEFAULT_DB_NAME

    info("正在导出 PostgreSQL 数据库（可能需要一点时间）...")
    try:
        dump_bytes = _dump_database(compose, db_user, db_name)
    except Exception as exc:  # noqa: BLE001
        error(f"数据库备份失败：{exc}")
        print("建议：确认数据库容器正在运行（docker compose ps），或查看日志：docker compose logs db --tail 50")
        return 1

    data_files = _collect_files(BASE_DIR / "data")
    asset_files = _collect_files(BASE_DIR / "core_assets")

    BACKUP_DIR.mkdir(parents=True, exist_ok=True)
    if args.output:
        zip_path = Path(args.output).expanduser().resolve()
        zip_path.parent.mkdir(parents=True, exist_ok=True)
    else:
        stamp = datetime.now().strftime("%Y%m%d-%H%M%S")
        zip_path = BACKUP_DIR / f"novel-polisher-backup-{stamp}.zip"

    manifest = {
        "format": "novel-polisher-backup-v1",
        "created_at": datetime.now().astimezone().isoformat(timespec="seconds"),
        "database": {"name": db_name, "user": db_user, "file": "db/novel_polisher.sql", "bytes": len(dump_bytes)},
        "data_files": len(data_files),
        "core_assets_files": len(asset_files),
        "note": "本备份不包含 .env；恢复时请使用你自己的 .env。",
    }

    info("正在打包备份文件...")
    try:
        with zipfile.ZipFile(zip_path, "w", compression=zipfile.ZIP_DEFLATED, compresslevel=6) as archive:
            archive.writestr("db/novel_polisher.sql", dump_bytes)
            archive.writestr("manifest.json", json.dumps(manifest, ensure_ascii=False, indent=2).encode("utf-8"))
            for path in data_files:
                archive.write(path, Path("data") / path.relative_to(BASE_DIR / "data"))
            for path in asset_files:
                archive.write(path, Path("core_assets") / path.relative_to(BASE_DIR / "core_assets"))
    except Exception as exc:  # noqa: BLE001
        error(f"写入备份文件失败：{exc}")
        print("建议：检查 backup/ 目录是否有写入权限，或磁盘空间是否足够。")
        return 1

    size_mb = zip_path.stat().st_size / (1024 * 1024)
    print()
    print("=" * 56)
    print("备份完成")
    print(f"备份文件：{zip_path}")
    print(f"文件大小：{size_mb:.2f} MB")
    print(f"数据库导出：{len(dump_bytes) / 1024:.1f} KB")
    print(f"data/ 文件：{len(data_files)} 个；core_assets/ 文件：{len(asset_files)} 个")
    print("恢复方法见 README「备份与恢复」。")
    print("=" * 56)
    return 0


if __name__ == "__main__":
    _setup_console()
    try:
        raise SystemExit(main())
    except KeyboardInterrupt:
        print("\n已取消备份。")
        raise SystemExit(130)
    except Exception as exc:  # noqa: BLE001
        error(f"备份失败：{exc}")
        raise SystemExit(1)

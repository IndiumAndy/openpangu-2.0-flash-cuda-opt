#!/usr/bin/env python3
"""Colab foreground kernel keepalive & health watchdog for llama-server + cloudflared."""

import datetime
import json
import os
import re
import subprocess
import time
import urllib.request

STOP_FILE = "/tmp/stop_keepalive"
MODELS_URL = "http://localhost:8000/v1/models"
CF_LOG = "/tmp/cloudflared.log"
INTERVAL_SEC = 60
URL_RE = re.compile(r"https://[a-zA-Z0-9.-]+\.trycloudflare\.com")


def now_str() -> str:
    return datetime.datetime.now(datetime.timezone.utc).strftime("%Y-%m-%d %H:%M:%S UTC")


def check_server() -> str:
    try:
        with urllib.request.urlopen(MODELS_URL, timeout=5) as resp:
            data = json.loads(resp.read().decode("utf-8", errors="replace"))
            models = [m.get("id", "?") for m in data.get("data", [])]
            return f"OK({','.join(models) or 'empty'})"
    except Exception as exc:
        return f"DOWN({type(exc).__name__}: {exc})"


def get_tunnel_url() -> str:
    try:
        with open(CF_LOG, "r", encoding="utf-8", errors="replace") as f:
            matches = URL_RE.findall(f.read())
            return matches[-1] if matches else "pending"
    except OSError:
        return "unknown"


def check_or_restart_cloudflared() -> tuple[str, str]:
    res = subprocess.run(
        ["pgrep", "-f", "cloudflared tunnel --url http://localhost:8000"],
        capture_output=True,
        text=True,
    )
    if res.returncode == 0 and res.stdout.strip():
        pid = res.stdout.strip().splitlines()[0]
        return f"UP(pid={pid})", get_tunnel_url()

    try:
        if os.path.exists(CF_LOG):
            os.remove(CF_LOG)
    except OSError:
        pass

    with open(CF_LOG, "wb") as log_f, open(os.devnull, "rb") as devnull:
        proc = subprocess.Popen(
            ["cloudflared", "tunnel", "--url", "http://localhost:8000"],
            stdin=devnull,
            stdout=log_f,
            stderr=subprocess.STDOUT,
            start_new_session=True,
        )

    new_url = "pending"
    for _ in range(15):
        time.sleep(1)
        url = get_tunnel_url()
        if url.startswith("https://"):
            new_url = url
            break

    print(
        f"[{now_str()}] [WARN] cloudflared restarted pid={proc.pid}, new URL: {new_url}",
        flush=True,
    )
    return f"RESTARTED(pid={proc.pid})", new_url


def get_gpu_mem() -> str:
    try:
        out = subprocess.check_output(
            [
                "nvidia-smi",
                "--query-gpu=memory.used,memory.total,utilization.gpu",
                "--format=csv,noheader,nounits",
            ],
            text=True,
            timeout=5,
        ).strip()
        used, total, util = [x.strip() for x in out.splitlines()[0].split(",")]
        return f"VRAM={used}/{total}MiB GPU={util}%"
    except Exception as exc:
        return f"VRAM=err({type(exc).__name__})"


def main() -> None:
    print(
        f"[{now_str()}] [KEEPALIVE] Started foreground kernel watchdog (interval={INTERVAL_SEC}s, stop_file={STOP_FILE})",
        flush=True,
    )
    beat = 0
    while True:
        if os.path.exists(STOP_FILE):
            print(f"[{now_str()}] [KEEPALIVE] Detected {STOP_FILE}; exiting cleanly.", flush=True)
            break

        beat += 1
        srv_status = check_server()
        cf_status, tunnel_url = check_or_restart_cloudflared()
        gpu_info = get_gpu_mem()
        print(
            f"[{now_str()}] [HB #{beat}] server={srv_status} | cloudflared={cf_status} | {gpu_info} | url={tunnel_url}",
            flush=True,
        )

        for _ in range(INTERVAL_SEC // 5):
            if os.path.exists(STOP_FILE):
                break
            time.sleep(5)


if __name__ == "__main__":
    main()

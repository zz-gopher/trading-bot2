#!/usr/bin/env bash
set -euo pipefail

# V5-E Safe Zero-Missed-Opportunity Rolling Deploy
# Usage:
#   ./deploy.sh            # 默认：旧实盘零中断预检 -> 等进入 15m 最后 300s 静默尾盘无感 Drain 切换（0 漏单/0 孤儿单）
#   ./deploy.sh --now      # 紧急修复：预检通过后立即 Drain 撤单并 3 秒切换

APP_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
SERVICE_NAME="v5e-live"
MODE_NOW=0
if [ "${1:-}" = "--now" ]; then
    MODE_NOW=1
fi

cd "$APP_DIR"
PREV_SHA="$(git rev-parse HEAD)"

rollback_on_fail() {
    echo "❌ 门禁校验失败！自动回滚代码至 ${PREV_SHA:0:8}，线上实盘进程零中断！"
    git reset --hard "$PREV_SHA" >/dev/null 2>&1 || true
    exit 1
}

echo "=== [1/6] 拉取私有仓库最新代码 (旧实盘继续运行零中断) ==="
git pull --ff-only
chmod +x "${APP_DIR}/deploy.sh" "${APP_DIR}/setup_ubuntu.sh" || true

echo "=== [2/6] 更新虚拟环境依赖 ==="
.venv/bin/pip install -q -r requirements.txt || rollback_on_fail

echo "=== [3/6] 离线门禁校验：AST + 全量单元测试（失败自动回滚，绝不重启线上实盘）==="
.venv/bin/python -B -c "import ast, pathlib; files=[p for p in sorted(pathlib.Path('.').rglob('*.py')) if '.venv' not in p.parts]; [ast.parse(p.read_text(encoding='utf-8'), filename=str(p)) for p in files]; print(f'AST OK: {len(files)} files')" || rollback_on_fail
.venv/bin/python -B -m unittest discover -s tests || rollback_on_fail

# Helper: read local console endpoint from .env via config.parse_dotenv without ever echoing secrets
_env_val() {
    .venv/bin/python -c 'from pathlib import Path; from config import parse_dotenv; import sys; d=parse_dotenv(Path(".env")); print(next((d[k] for k in sys.argv[1:] if d.get(k)), ""))' "$@" 2>/dev/null || true
}
CONSOLE_ON="$(_env_val WEB_CONSOLE_ENABLED)"
CONSOLE_ON="${CONSOLE_ON:-true}"
HOST="$(_env_val WEB_CONSOLE_HOST)"
if [ -z "$HOST" ] || [ "$HOST" = "0.0.0.0" ] || [ "$HOST" = "::" ]; then
    HOST="127.0.0.1"
fi
PORT="$(_env_val WEB_CONSOLE_PORT PORT)"
PORT="${PORT:-8788}"
TOKEN="$(_env_val WEB_TOKEN)"
TOKEN="${TOKEN#/}"
TOKEN="${TOKEN%/}"
CKEY="$(_env_val WEB_CONTROL_KEY)"
PREFIX=""
if [ -n "$TOKEN" ]; then
    PREFIX="/p/${TOKEN}"
fi
API_BASE="http://${HOST}:${PORT}${PREFIX}"
HEALTH_URL="http://${HOST}:${PORT}/health"
CAN_PROBE_CONSOLE=1
case "${CONSOLE_ON,,}" in
    0|false|no|off|n) CAN_PROBE_CONSOLE=0 ;;
esac
if [ "$PORT" = "0" ]; then
    CAN_PROBE_CONSOLE=0
fi

_curl_state() {
    if [ -n "$CKEY" ]; then
        curl -fsS --max-time 3 -H "X-Control-Key: ${CKEY}" "${API_BASE}/api/state" 2>/dev/null || true
    else
        curl -fsS --max-time 3 "${API_BASE}/api/state" 2>/dev/null || true
    fi
}

_curl_drain() {
    if [ -n "$CKEY" ]; then
        curl -fsS --max-time 15 -X POST -H "Content-Type: application/json" -H "X-Control-Key: ${CKEY}" \
            -d '{"action":"drain"}' "${API_BASE}/api/action" >/dev/null 2>&1 || true
    else
        curl -fsS --max-time 15 -X POST -H "Content-Type: application/json" \
            -d '{"action":"drain"}' "${API_BASE}/api/action" >/dev/null 2>&1 || true
    fi
}

IS_ACTIVE=0
if systemctl is-active --quiet "${SERVICE_NAME}"; then
    IS_ACTIVE=1
fi

echo "=== [4/6] 窗口缝隙无感排空 (Drain) ==="
if [ "$IS_ACTIVE" -eq 1 ] && [ "$CAN_PROBE_CONSOLE" -eq 1 ]; then
    if [ "$MODE_NOW" -eq 0 ]; then
        echo "  等待当前 15m 窗口进入静默尾盘 (left_s < 300s，V5-E 本身禁止开新单，做到 0 漏单切换)..."
        echo "  （如需紧急立刻切换，可按 Ctrl+C 后改用 ./deploy.sh --now）"
        WAIT_START="$(date +%s)"
        while true; do
            RAW_ST="$(_curl_state)"
            if [ -z "$RAW_ST" ]; then
                echo "  控制台暂未响应，直接进入 Drain 切换"
                break
            fi
            READY_SEAM="$(.venv/bin/python -c 'import json,sys; d=json.loads(sys.argv[1]); ls=float(d.get("min_left_s",0)); n=int((d.get("metrics") or {}).get("active_orders_n",0)); print("1" if (ls < 298.0 or d.get("paused") or d.get("draining")) and n == 0 else f"0:{ls:.0f}:{n}")' "$RAW_ST" 2>/dev/null || echo "1")"
            if [ "$READY_SEAM" = "1" ]; then
                echo "  已进入静默尾盘且当前无活跃挂单，执行无感切换！"
                break
            fi
            NOW_S="$(date +%s)"
            ELAPSED="$((NOW_S - WAIT_START))"
            if [ "$ELAPSED" -ge 620 ]; then
                echo "  等待超时，转入主动 Drain 切换"
                break
            fi
            echo "  活跃做市段 (${READY_SEAM})，已等 ${ELAPSED}s，继续守候静默尾盘..."
            sleep 10
        done
    fi
    echo "  发送 Drain 指令：停止开新仓 + 撤光挂单 + 等待在途请求落账..."
    _curl_drain
    for _ in 1 2 3 4 5 6 7 8 9 10; do
        RAW_ST="$(_curl_state)"
        DR="$(.venv/bin/python -c 'import json,sys; d=json.loads(sys.argv[1]); print("1" if d.get("drain_ready") else "0")' "$RAW_ST" 2>/dev/null || echo "1")"
        if [ "$DR" = "1" ]; then
            echo "  Drain 排空完成 (0 挂单 / 0 在途)！"
            break
        fi
        sleep 1
    done
else
    echo "  服务当前未运行或未开启控制台，跳过 Drain 直接启动。"
fi

echo "=== [5/6] systemd 无缝交接启动新版本 ==="
sudo systemctl restart "${SERVICE_NAME}"

echo "=== [6/6] 健康检查 ==="
if [ "$CAN_PROBE_CONSOLE" -eq 1 ]; then
    OK=0
    for i in 1 2 3 4 5 6 7 8 9 10; do
        if curl -fsS "${HEALTH_URL}" >/dev/null 2>&1; then
            echo "✅ Web 控制台健康检查通过 (${HOST}:${PORT}, ${i}s)"
            OK=1
            break
        fi
        sleep 1
    done
    if [ "$OK" -ne 1 ]; then
        echo "⚠️ 10s 内未连上 ${HEALTH_URL}，请检查下方服务状态（若已触发 50U 止损锁会自动退出）"
    fi
fi
sudo systemctl --no-pager -n 15 status "${SERVICE_NAME}" || true

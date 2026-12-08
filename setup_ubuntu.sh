#!/usr/bin/env bash
set -euo pipefail

APP_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
APP_USER="$(id -un)"
SERVICE_NAME="v5e-live"

echo "=== [1/5] 检查基础环境 (Python3 / venv / git / curl) ==="
if ! command -v python3 >/dev/null 2>&1 || ! python3 -m venv --help >/dev/null 2>&1; then
    sudo apt-get update -y
    sudo apt-get install -y python3 python3-venv python3-pip git curl
fi

echo "=== [2/5] 创建虚拟环境并安装依赖 ==="
cd "$APP_DIR"
if [ ! -d ".venv" ]; then
    python3 -m venv .venv
fi
.venv/bin/pip install --upgrade pip >/dev/null
.venv/bin/pip install -r requirements.txt

echo "=== [3/5] 准备 .env（若不存在则复制安全模板并锁权限 600） ==="
if [ ! -f ".env" ]; then
    cp .env.example .env
    chmod 600 .env
    echo "  已生成 .env（默认 MODE=paper / LIVE_TRADING_ALLOWED=false），请编辑填入 PREDICT_API_KEY / PREDICT_PRIVATE_KEY / PREDICT_ACCOUNT / WEB_TOKEN / WEB_CONTROL_KEY！"
else
    chmod 600 .env
    echo "  检测到已有 .env，保持不动（权限已锁 600）。"
fi

echo "=== [4/5] 运行全量离线单元测试门禁 ==="
.venv/bin/python -B -m unittest discover -s tests

echo "=== [5/5] 安装 systemd 服务 (${SERVICE_NAME}.service) ==="
TMP_SVC="$(mktemp)"
sed -e "s|__WORKDIR__|${APP_DIR}|g" -e "s|__USER__|${APP_USER}|g" "${APP_DIR}/deploy/v5e-live.service" > "$TMP_SVC"
sudo mv "$TMP_SVC" "/etc/systemd/system/${SERVICE_NAME}.service"
sudo systemctl daemon-reload
sudo systemctl enable "${SERVICE_NAME}"
chmod +x "${APP_DIR}/deploy.sh" "${APP_DIR}/setup_ubuntu.sh"

echo "=== 时钟同步检查 ==="
timedatectl status | grep -E "System clock synchronized|NTP service" || true

echo ""
echo "✅ V5-E 实盘微仓环境初始化完成！请按顺序操作："
echo "  1) 编辑 .env：nano ${APP_DIR}/.env"
echo "  2) 实盘链上体检：${APP_DIR}/.venv/bin/python ${APP_DIR}/bot.py --live-check"
echo "  3) 如标准 5 项授权缺失：${APP_DIR}/.venv/bin/python ${APP_DIR}/bot.py --approve"
echo "  4) 实测真实撤单延迟：${APP_DIR}/.venv/bin/python ${APP_DIR}/bot.py --bench-cancel"
echo "  5) 只读行情与物理盾探针：${APP_DIR}/.venv/bin/python ${APP_DIR}/bot.py --probe"
echo "  6) 确认无误后在 .env 设置 MODE=live 与 LIVE_TRADING_ALLOWED=true，启动服务："
echo "     sudo systemctl start ${SERVICE_NAME}"
echo "  7) 实时日志：journalctl -u ${SERVICE_NAME} -f"
echo "  8) 后续无感更新：./deploy.sh（窗口缝隙 0 漏单切）或 ./deploy.sh --now（紧急立刻 Drain 切）"

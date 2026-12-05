# Predict.fun V5-E Live Micro-Trader (`v5_e_xex_adapt`)

专为 **AWS Tokyo (`ap-northeast-1`, `t8i.small`)** 打造的 Predict.fun `V5-E` 纯 15m 实盘微仓执行器。
策略数学、事前 Fail-Closed 物理盾、毫秒级急撤盾及 15s 固定 TTL 与本地影子盘 `model_vs_book_lab` (`v5_e_xex_adapt`) **100% 锁死一致**，用于实盘与本地影子盘 1:1 对账验证。

## 核心风控与架构特性

1. **策略 1:1 锁死 `V5-E`（严禁漂移）**：
   - 仅交易 `BTC-15M`, `ETH-15M`, `BNB-15M`（永久禁用 `5m`）。
   - 0 参数跨所大脑 `p_xex_lead`（Deribit 100ms ATM IV + OKX/Bybit 去基差 50/50 领跑），单测强断言与 `models_lab.py` 误差 `< 1e-12`。
   - Fail-Closed 事前物理盾：`left_s >= 300s`、`0.05 < sigma_har <= 1.50`、`0 < iv_ratio <= 1.35`、`0 <= l1_pull <= 0.25`（任何缺失或 NaN 严格拒单）。
   - 毫秒级急撤盾（`xex <= -1.2bp`、`perp <= -1.5bp`、`perp_obi <= -0.50 & ofi <= -0.35`、`mom3 <= -2.0bp / dp <= -1.8¢`、`edge < 1.2¢`、`drift >= 2¢`、固定 `15s` TTL）、Post-Only、在途即撤、2s 撤单盲窗锁。
   - **底层工程升级**：币安永续 `@bookTicker` 拆成独立轻量 WS，与 `@depth20@100ms` 物理隔离，杜绝强平脉冲阻塞急撤信号。
2. **微仓风控笼子（方案 C 默认）**：
   - `BTC-15M`：`$1.50 / 笔 × 最多 2 笔`（上限 `$3.00`，仓位最大）
   - `ETH-15M`：`$1.02 / 笔 × 最多 2 笔`（上限 `$2.04`）
   - `BNB-15M`：`$1.02 / 笔 × 最多 2 笔`（上限 `$2.04`）
   - 份额自动按 5 位有效数字**向上取整**，确保任何价格下名义金额严格 `>= $1.00`，永不因精度截断被交易所拒单。
   - 同 15m 窗口三币总风险硬锁 `MAX_SLOT_RISK_USD=7.20`；跨窗口总敞口硬锁 `MAX_OPEN_USD=14.50`。
3. **`$50` 累计总止损硬停机（绝不自动重启）**：
   - 累计已实现亏损 `<= -$50.00`（且开单前校核最坏亏损不砸穿 `-$50.00`）时，立刻全撤所有挂单 + 交易所扫单 → 写入 `data/STOP_LOSS_LOCK.json` → 以 **exit code `0`** 退出。
   - `systemd` 配置 `Restart=on-failure`，因此崩溃会自动拉起，但 `$50` 止损停机**绝不会自动重启**；必须排查后人工运行 `python bot.py --reset-stop-loss` 解锁。
4. **私有 Git 仓库 + 窗口缝隙无感热更新（`./deploy.sh`）**：
   - 拉取代码、更新依赖、AST 校验与全量离线单元测试均在**旧实盘持续运行期间**完成；门禁一旦失败自动 `git reset` 回滚，线上实盘零中断。
   - 默认模式自动等待当前 15m 周期进入最后 300s 静默尾盘（`V5-E` 本身禁止开新单）后执行 `Drain` 排空并 2~3 秒无感交接（0 漏单、0 孤儿单、0 双开撞单）；紧急修复可执行 `./deploy.sh --now` 立刻排空切换。

## 首次部署（AWS Tokyo Ubuntu）

### 1. 本地推送到你的私有 Git 仓库
```bash
cd D:\claude\predict_v5e_live
git init
git add .
git commit -m "init: Predict.fun V5-E live micro-trader"
git branch -M main
git remote add origin <你的私有仓库SSH或HTTPS地址>
git push -u origin main
```

### 2. AWS 服务器拉取并初始化
```bash
git clone <你的私有仓库地址> ~/predict_v5e_live
cd ~/predict_v5e_live
bash setup_ubuntu.sh
```

### 3. 填写 `.env`（5 项核心凭据）并完成 4 步实盘前体检
```bash
nano ~/predict_v5e_live/.env
```
需填写的 5 项核心变量（严禁提交到 Git，仅存于服务器 `.env`，权限 `600`）：
- `PREDICT_API_KEY`：Predict.fun 申请的 API Key（**实盘必填**）
- `PREDICT_PRIVATE_KEY`：签名钱包 64 位十六进制私钥（**实盘必填**；智能钱包填绑定的 Signer/Privy 私钥）
- `PREDICT_ACCOUNT`（兼容别名 `PREDICT_ADDRESS`）：Predict 智能账户地址 `0x...`（**使用 Predict 智能钱包时必填**，普通 EOA 留空）
- `WEB_TOKEN`：隐藏路径口令（8~64 位字母/数字/`_`/`-`，推荐填写；填了后控制台地址为 `/p/<WEB_TOKEN>/control`，根路径返回 404）
- `WEB_CONTROL_KEY`：控制台解锁与操作密码（绑定 `0.0.0.0` 或经反代时**必填**）

先保持 `MODE=paper` / `LIVE_TRADING_ALLOWED=false` 跑完 4 步体检：
```bash
.venv/bin/python bot.py --live-check
# 若标准轨道 5 项授权缺失，一键补齐：
.venv/bin/python bot.py --approve
# 零风险测速真实 Predict 撤单 Keep-Alive 延迟：
.venv/bin/python bot.py --bench-cancel
# 只读探针检查 8 条行情 WS 与 V5-E 物理盾状态：
.venv/bin/python bot.py --probe
```

### 4. 正式切实盘并启动服务
```bash
# 编辑 .env 改为：
#   MODE=live
#   LIVE_TRADING_ALLOWED=true
sudo systemctl start v5e-live
journalctl -u v5e-live -f
```

### 5. 本地电脑 HTTP 直连 Web 控制台 & 一键导出日志压缩包
1. 在 AWS 控制台 → EC2 → **安全组（Security Group）→ 入站规则** 添加一条：
   - 类型：`自定义 TCP`，端口：`8788`，来源：**建议选「我的 IP」**（最安全；若 IP 会变也可先放行 `0.0.0.0/0`，程序自带隐藏路径 + 口令 + 5 次爆破封禁三重防护）。
2. 确保 `.env` 中已填：
   ```ini
   WEB_CONSOLE_HOST=0.0.0.0
   WEB_CONSOLE_PORT=8788
   WEB_TOKEN=你的8到64位随机令牌
   WEB_CONTROL_KEY=你的强口令
   ```
3. 本地电脑浏览器直接打开：
   ```text
   http://<你的AWS公网IP>:8788/p/<你的WEB_TOKEN>/control
   ```
   输入 `WEB_CONTROL_KEY` 解锁后，点击顶部 **「📦 导出日志压缩包 (.zip)」** 即可直接下载 Windows 双击即开的 `.zip` 压缩包（内含在线热备 `ledger.sqlite3`、`fills.csv`、`orders.jsonl`、`fills.jsonl`、`markets.jsonl`、`bot.log`、`bot.log.1`、`snapshot_now.json`，绝不含 `.env`）。

### 6. 后续无感更新
```bash
cd ~/predict_v5e_live
./deploy.sh        # 窗口缝隙 0 漏单无感更新（推荐）
./deploy.sh --now  # 紧急修复立即 Drain 切换
```

### 7. 实盘 vs 本地影子盘 1:1 自动比对
从 Web 控制台点击 **「导出实盘日志包」** 下载解压出 `ledger.sqlite3` 后，在本地运行：
```bash
python bot.py --compare-shadow D:\claude\model_vs_book_lab\data\benchmark.sqlite3
```

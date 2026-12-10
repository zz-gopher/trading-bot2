"""Zero-Impact Background-Thread Web Control Console for Predict.fun V5-E Live Micro-Trader.

Security & Architecture (modeled directly on `crypto_tail_maker_m/console.py` & `huice`):
- Dedicated daemon-thread `ThreadingHTTPServer` (0ms impact on asyncio `express_loop`).
- `/api/state` serves an immutable memory snapshot refreshed in the background (zero lock contention).
- `/api/history` uses short-lived SQLite WAL read-only connection (`?mode=ro`) + tails `bot.log`.
- `/api/action` dispatches safely to the trading loop via `asyncio.run_coroutine_threadsafe`.
- Fail-Closed security: non-loopback host (e.g. `0.0.0.0`) without `WEB_CONTROL_KEY` returns 403 on all `/api/*`.
  Constant-time `hmac.compare_digest`, 5 tries/IP -> 10m lockout, 50 global tries -> 10m lockout,
  optional `/p/<WEB_TOKEN>` prefix, strict CSP & `no-store`.
- Intentionally NO strategy threshold editing buttons so live V5-E stays 100% locked to shadow `v5_e_xex_adapt`.
"""
from __future__ import annotations

import asyncio
import concurrent.futures
import contextlib
import datetime as dt
import gzip
import hmac
import io
import ipaddress
import json
import logging
import sqlite3
import tarfile
import tempfile
import threading
import time
import urllib.parse
import zipfile
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import Any

from config import BEIJING

LOG = logging.getLogger("v5e.console")

MAX_BODY_BYTES = 32768
GZIP_MIN_BYTES = 512
LOCK_TRIES_PER_IP = 5
LOCK_TRIES_GLOBAL = 50
LOCK_DURATION_S = 600.0
LOOPBACK_HOSTS = {"127.0.0.1", "localhost", "::1"}
EXPORT_LOG_FILES = (
    "bot.log",
    "bot.log.1",
    "fills.csv",
    "fills.jsonl",
    "orders.jsonl",
    "markets.jsonl",
    "STOP_LOSS_LOCK.json",
)
EXPORT_MAX_TEXT_BYTES = 32 * 1024 * 1024


def _is_loopback_host(host: str) -> bool:
    h = (host or "").strip().lower()
    if h in LOOPBACK_HOSTS:
        return True
    try:
        return ipaddress.ip_address(h).is_loopback
    except ValueError:
        return False


def _tail_lines(path: Path, max_lines: int = 100, max_bytes: int = 40960) -> list[str]:
    if not path.exists():
        return []
    try:
        size = path.stat().st_size
        with path.open("rb") as fh:
            if size > max_bytes:
                fh.seek(size - max_bytes)
            raw = fh.read().decode("utf-8", errors="replace")
        lines = raw.splitlines()
        if size > max_bytes and lines:
            lines = lines[1:]
        return lines[-max_lines:]
    except Exception:
        return []


def _read_history_ro(db_path: Path, mode: str, log_path: Path) -> dict[str, Any]:
    fills: list[dict[str, Any]] = []
    markets: list[dict[str, Any]] = []
    orders: list[dict[str, Any]] = []
    if db_path.exists():
        uri = f"file:{urllib.parse.quote(db_path.as_posix(), safe='/:')}?mode=ro"
        con = None
        try:
            con = sqlite3.connect(uri, uri=True, timeout=2.0)
            con.row_factory = sqlite3.Row
            f_cols = {str(r[1]) for r in con.execute("PRAGMA table_info(fills)").fetchall()}
            mo120_sel = "markout_120s_c" if "markout_120s_c" in f_cols else "NULL AS markout_120s_c"
            fills = [
                dict(r)
                for r in con.execute(
                    f"""
                    SELECT fill_id, fill_ms, slug, spec_key, side, shares, price, notional_u,
                           source, place_rtt_ms, slip_at_fill_c, is_hard_fill,
                           markout_5s_c, markout_30s_c, {mo120_sel}, outcome, realized_pnl_u
                    FROM fills WHERE mode = ?
                    ORDER BY fill_id DESC LIMIT 80
                    """,
                    (mode,),
                ).fetchall()
            ]
            markets = [
                dict(r)
                for r in con.execute(
                    """
                    SELECT m.slug, m.spec_key, m.start_ms, m.end_ms, m.line, m.settle_price,
                           m.final_outcome, m.official_outcome, m.settled_ms,
                           COALESCE(SUM(CASE WHEN f.side = 'up' THEN f.shares ELSE 0 END), 0.0) AS filled_up,
                           COALESCE(SUM(CASE WHEN f.side != 'up' THEN f.shares ELSE 0 END), 0.0) AS filled_dn,
                           COALESCE(SUM(f.notional_u), 0.0) AS cost_u,
                           COALESCE(SUM(CASE
                               WHEN f.outcome = 'tie' THEN f.shares * 0.5
                               WHEN f.outcome = f.side THEN f.shares
                               ELSE 0.0
                           END), 0.0) AS payout_u,
                           COALESCE(SUM(COALESCE(f.realized_pnl_u, 0.0)), 0.0) AS pnl_u
                    FROM markets m
                    LEFT JOIN fills f ON f.slug = m.slug AND f.mode = ?
                    GROUP BY m.slug
                    HAVING COUNT(f.fill_id) > 0 OR m.final_outcome IS NOT NULL
                    ORDER BY m.end_ms DESC LIMIT 48
                    """,
                    (mode,),
                ).fetchall()
            ]
            orders = [
                dict(r)
                for r in con.execute(
                    """
                    SELECT order_hash, order_id, spec_key, slug, side, price, shares, notional_u,
                           status, place_rtt_ms, cancel_rtt_ms, cancel_source, cancel_reason,
                           inflight_cancel, edge_at_place_c, filled_shares, created_ms, error
                    FROM orders WHERE mode = ?
                    ORDER BY created_ms DESC LIMIT 60
                    """,
                    (mode,),
                ).fetchall()
            ]
        except Exception as exc:
            LOG.debug("只读查询账本历史失败: %s", exc)
        finally:
            if con is not None:
                with contextlib.suppress(Exception):
                    con.close()
    return {
        "fills": fills,
        "markets": markets,
        "orders": orders,
        "logs": _tail_lines(log_path, max_lines=100),
    }


def _read_file_snapshot(path: Path, max_bytes: int = EXPORT_MAX_TEXT_BYTES) -> bytes:
    size = path.stat().st_size
    with path.open("rb") as fh:
        if size > max_bytes:
            fh.seek(size - max_bytes)
            raw = fh.read()
            nl = raw.find(b"\n")
            return raw[nl + 1:] if nl >= 0 else raw
        return fh.read()


def _collect_export_entries(
    db_path: Path, data_dir: Path, snapshot: dict[str, Any] | None = None
) -> list[tuple[str, bytes]]:
    """Collect WAL-safe SQLite snapshot + strict allowlisted logs + live snapshot JSON (NEVER .env!)."""
    entries: list[tuple[str, bytes]] = []
    if db_path.exists() and db_path.is_file() and not db_path.is_symlink():
        with tempfile.TemporaryDirectory(prefix="v5e_exp_") as tmp:
            snap_db = Path(tmp) / "ledger.sqlite3"
            src = dst = None
            try:
                src = sqlite3.connect(
                    f"file:{urllib.parse.quote(db_path.as_posix(), safe='/:')}?mode=ro",
                    uri=True,
                    timeout=10.0,
                )
                dst = sqlite3.connect(str(snap_db))
                src.backup(dst, pages=200, sleep=0.005)
            finally:
                if dst is not None:
                    with contextlib.suppress(Exception):
                        dst.close()
                if src is not None:
                    with contextlib.suppress(Exception):
                        src.close()
            if snap_db.exists():
                entries.append(("ledger.sqlite3", snap_db.read_bytes()))

    for fname in EXPORT_LOG_FILES:
        p = data_dir / fname
        if not p.exists() or not p.is_file() or p.is_symlink():
            continue
        try:
            raw = _read_file_snapshot(p)
        except Exception as exc:
            LOG.debug("读取导出文件 %s 失败: %s", fname, exc)
            continue
        entries.append((fname, raw))

    if snapshot is not None:
        try:
            entries.append(("snapshot_now.json", json.dumps(snapshot, ensure_ascii=False, indent=2, default=str).encode("utf-8")))
        except Exception:
            pass
    return entries


def _build_logs_archive(
    db_path: Path, data_dir: Path, *, fmt: str = "zip", snapshot: dict[str, Any] | None = None
) -> tuple[str, str, bytes]:
    """Create a self-contained .zip (default, Windows-friendly) or .tar.gz archive (NEVER .env!)."""
    entries = _collect_export_entries(db_path, data_dir, snapshot=snapshot)
    buf = io.BytesIO()
    if fmt == "tar.gz":
        now_ts = int(time.time())
        with tarfile.open(fileobj=buf, mode="w:gz", compresslevel=6) as tar:
            for name, raw in entries:
                info = tarfile.TarInfo(name=name)
                info.size = len(raw)
                info.mtime = now_ts
                info.mode = 0o644
                tar.addfile(info, io.BytesIO(raw))
        return "application/gzip", "tar.gz", buf.getvalue()

    with zipfile.ZipFile(buf, mode="w", compression=zipfile.ZIP_DEFLATED, compresslevel=6) as zf:
        for name, raw in entries:
            zf.writestr(name, raw)
    return "application/zip", "zip", buf.getvalue()


CONTROL_HTML = r"""<!doctype html>
<html lang="zh-CN"><head><meta charset="utf-8">
<meta name="viewport" content="width=device-width,initial-scale=1">
<meta name="robots" content="noindex">
<title>V5-E 实盘微仓控制台 (Predict.fun)</title>
<style>
:root{color-scheme:light;--bg:#f2f4f8;--card:#fff;--text:#151a22;--muted:#606976;--line:#e1e5ec;--chip:#eef1f6;--pri:#2563eb;--on-pri:#fff;--ok:#159a56;--ok-bg:#e3f6ec;--bad:#dc2626;--bad-bg:#fdeaea;--warn:#b4690e;--warn-bg:#fff4df;--shadow:0 1px 2px rgba(16,24,40,.05),0 2px 8px rgba(16,24,40,.05);--r:14px}
@media(prefers-color-scheme:dark){:root{color-scheme:dark;--bg:#0c1016;--card:#151b23;--text:#e6ebf2;--muted:#93a0b0;--line:#252d38;--chip:#1e2530;--pri:#60a5fa;--on-pri:#0c1016;--ok:#34d399;--ok-bg:#102f22;--bad:#f87171;--bad-bg:#381a1d;--warn:#fbbf24;--warn-bg:#33260f;--shadow:0 1px 3px rgba(0,0,0,.4)}}
*{box-sizing:border-box}
body{margin:0;background:var(--bg);color:var(--text);font:14px/1.45 -apple-system,BlinkMacSystemFont,"PingFang SC","Microsoft YaHei",sans-serif}
.wrap{max-width:1420px;margin:0 auto;padding:10px 14px 48px}
header{display:flex;flex-wrap:wrap;justify-content:space-between;align-items:center;gap:8px;padding:4px 0 8px}
h1{font-size:19px;margin:0;font-weight:750}h2{font-size:15px;margin:0 0 8px;font-weight:700}
.mut{color:var(--muted);font-size:12.5px}
.bar{position:sticky;top:0;z-index:8;display:flex;flex-wrap:wrap;gap:6px 12px;align-items:center;padding:8px 14px;margin:0 -14px 10px;background:var(--bg);border-bottom:1px solid var(--line);font-size:13px}
.bar .k{color:var(--muted);margin-right:3px}.bar b{font-weight:650}
.st{display:inline-flex;align-items:center;gap:4px;padding:2px 9px;border-radius:999px;font-size:12px;font-weight:600;background:var(--chip);color:var(--muted);white-space:nowrap}
.st.ok{background:var(--ok-bg);color:var(--ok)}.st.bad{background:var(--bad-bg);color:var(--bad)}.st.warn{background:var(--warn-bg);color:var(--warn)}.st.pri{background:var(--pri);color:var(--on-pri)}
.card{background:var(--card);border:1px solid var(--line);border-radius:var(--r);box-shadow:var(--shadow);padding:13px 15px;margin:10px 0}
.grid2{display:grid;grid-template-columns:1fr;gap:0 14px;align-items:start}@media(min-width:1060px){.grid2{grid-template-columns:1.15fr 0.85fr}}
.row{display:flex;flex-wrap:wrap;gap:7px;align-items:center;margin-top:8px}
button{font:inherit;border:1px solid var(--line);background:var(--card);color:var(--text);border-radius:9px;padding:6px 12px;cursor:pointer;transition:opacity .12s}
button:hover:not(:disabled){opacity:.86}button:disabled{opacity:.45;cursor:not-allowed}
button.pri{background:var(--pri);color:var(--on-pri);border-color:var(--pri);font-weight:600}
button.ok{background:var(--ok-bg);color:var(--ok);border-color:var(--ok);font-weight:600}
button.warn{background:var(--warn-bg);color:var(--warn);border-color:var(--warn);font-weight:600}
button.bad{background:var(--bad-bg);color:var(--bad);border-color:var(--bad);font-weight:600}
button.sm{padding:3px 8px;font-size:12px;border-radius:7px}
button.lnk{border:none;background:none;color:var(--pri);padding:3px 6px;font-size:12.5px}
input[type=password],input[type=number]{font:inherit;padding:6px 10px;border:1px solid var(--line);border-radius:8px;background:var(--bg);color:var(--text)}
.hd{display:flex;justify-content:space-between;align-items:center;gap:8px;margin-bottom:6px}.hd h2{margin:0}
.kv{display:grid;grid-template-columns:7.5em 1fr;gap:4px 10px;font-size:13px;margin-top:8px}.kv .k{color:var(--muted)}
.kv .v.ok{color:var(--ok)}.kv .v.bad{color:var(--bad)}.kv .v.warn{color:var(--warn)}
.tbl{overflow-x:auto;-webkit-overflow-scrolling:touch}
table{width:100%;border-collapse:collapse;font-size:12.5px;min-width:560px}
th,td{padding:5px 6px;border-bottom:1px solid var(--line);text-align:left;white-space:nowrap}
th{color:var(--muted);font-weight:500}
.num{font-variant-numeric:tabular-nums;font-family:ui-monospace,Menlo,Consolas,monospace}
.prog{height:8px;border-radius:999px;background:var(--chip);overflow:hidden;margin-top:6px}
.prog>div{height:100%;background:var(--ok);transition:width .25s}
.prog>div.warn{background:var(--warn)}.prog>div.bad{background:var(--bad)}
.tabs{display:flex;flex-wrap:wrap;gap:6px;margin:6px 0 8px}
.tab{border:1px solid var(--line);background:var(--card);color:var(--text);border-radius:999px;padding:4px 11px;font-size:12.5px}
.tab.sel{background:var(--text);color:var(--bg);border-color:var(--text);font-weight:600}
pre.log{background:var(--bg);border:1px solid var(--line);border-radius:10px;padding:10px;max-height:360px;overflow:auto;font:12px/1.45 ui-monospace,Menlo,Consolas,monospace;margin:6px 0 0;white-space:pre-wrap;word-break:break-all}
body.locked .main-area{display:none}
#toast{position:fixed;left:50%;bottom:20px;transform:translateX(-50%);max-width:92vw;padding:10px 15px;border-radius:10px;background:var(--card);border:1px solid var(--line);box-shadow:var(--shadow);display:none;z-index:20;font-size:13px}
#toast.ok{border-color:var(--ok);color:var(--ok)}#toast.bad{border-color:var(--bad);color:var(--bad)}
.pos{color:var(--ok)}.neg{color:var(--bad)}
.mkt-grid{display:grid;grid-template-columns:repeat(auto-fit,minmax(175px,1fr));gap:9px;margin-top:8px}
.mkt-card{border:1px solid var(--line);border-radius:11px;padding:10px 11px;background:var(--bg);display:flex;flex-direction:column;gap:6px;transition:border-color .15s,background .15s}
.mkt-card.on{border-color:var(--ok);background:var(--card)}
.mkt-card.off{opacity:.72}
.mkt-card .top{display:flex;justify-content:space-between;align-items:center;gap:6px}
.mkt-card .title{font-weight:750;font-size:14px}
.mkt-card .info{font-size:12px;color:var(--muted);min-height:18px}
.loss-grid{display:grid;grid-template-columns:repeat(auto-fit,minmax(102px,1fr));gap:8px;margin-top:8px}
.loss-card{border:1px solid var(--line);border-radius:10px;padding:8px 10px;background:var(--bg);display:flex;flex-direction:column;align-items:flex-start;gap:3px;text-align:left;cursor:pointer;transition:border-color .15s,background .15s,opacity .15s}
.loss-card:hover:not(:disabled){border-color:var(--pri);opacity:1}
.loss-card.on{border-color:var(--pri);background:var(--card);box-shadow:inset 0 0 0 1px var(--pri)}
.loss-card:disabled{opacity:.48;cursor:not-allowed}
.loss-card .amt{font-weight:750;font-size:15px}
.loss-card .tag{font-size:11.5px;color:var(--muted)}
.loss-card .sub{font-size:11px;color:var(--muted)}
</style></head>
<body><div class="wrap">
<header>
  <div><h1>V5-E 实盘微仓控制台 <span class="mut">v5_e_xex_adapt · 1:1 影子盘锁死版</span></h1><div class="mut" id="meta">连接中…</div></div>
  <div class="row" style="margin-top:0">
    <button id="btnTopExport" class="pri">📦 导出日志压缩包 (.zip)</button>
    <button id="btnRefresh">立即刷新</button>
  </div>
</header>
<div class="bar" id="bar"><span class="mut">加载中…</span></div>

<section class="card" id="authCard" style="display:none">
  <div class="row" style="margin-top:0">
    <b>控制口令</b>
    <input type="password" id="keyInput" autocomplete="off" placeholder="输入环境变量 WEB_CONTROL_KEY" style="min-width:240px;flex:1;max-width:380px">
    <button id="btnUnlock" class="pri">解锁</button>
    <label class="mut"><input type="checkbox" id="chkRemember"> 当前标签页记住口令</label>
  </div>
  <div class="mut" id="authMsg" style="margin-top:6px"></div>
</section>

<div class="main-area">
  <div class="grid2">
    <div>
      <section class="card">
        <div class="hd"><h2>快捷风控与运维 <span class="st" id="runBadge">—</span></h2><span class="mut" id="uptime"></span></div>
        <div class="row">
          <button id="btnPause" class="warn">⏸ 暂停开新仓</button>
          <button id="btnResume" class="ok">▶️ 恢复交易</button>
          <button id="btnDrain" class="warn">🔄 排空准备更新(Drain)</button>
          <button id="btnEmergency" class="bad">⛔ 紧急暂停并全撤</button>
          <button id="btnCancelAll" class="bad">🗑 仅全撤挂单</button>
        </div>
        <div class="row">
          <button id="btnCheck">🩺 刷新余额/授权自检</button>
          <button id="btnRedeem">💰 立即领奖</button>
          <button id="btnExport" class="pri">📦 导出实盘日志压缩包 (.zip，含SQLite)</button>
        </div>
        <div class="kv" id="acctKv"></div>
        <div style="margin-top:10px">
          <div style="display:flex;justify-content:space-between;font-size:12.5px">
            <span class="mut">累计真实总止损安全垫</span>
            <b class="num" id="slText">—</b>
          </div>
          <div class="prog"><div id="slBar" style="width:0%"></div></div>
        </div>
      </section>

      <section class="card">
        <div class="hd">
          <h2>市场动态开关 <span class="st" id="mktActiveBadge">—</span></h2>
          <span class="mut">实时热生效 · 重启按 .env 恢复</span>
        </div>
        <div class="mkt-grid" id="mktCards"></div>
        <div class="row" style="justify-content:space-between;margin-top:10px;padding-top:8px;border-top:1px solid var(--line)">
          <div class="row" style="margin-top:0">
            <button id="btnOnlyBtc" class="sm pri">仅开 BTC-15M</button>
            <button id="btnAllMkts" class="sm">全开三币 15m</button>
          </div>
          <div class="row" style="margin-top:0">
            <span class="mut">挂单模式：</span>
            <button id="btnToggleImprove" class="sm">—</button>
            <button id="btnToggleBid2" class="sm">—</button>
          </div>
        </div>
      </section>

      <section class="card">
        <div class="hd"><h2>15m 实时盘口与物理盾状态</h2><span class="mut">定价纯四尺度HAR · df=6.5 · IV/σ≤1.60 事件熔断</span></div>
        <div class="tbl" id="mktTable"></div>
      </section>

      <section class="card">
        <div class="hd"><h2>当前活跃挂单 <span class="mut" id="ordCnt"></span></h2></div>
        <div class="tbl" id="ordTable"></div>
      </section>
    </div>

    <div>
      <section class="card">
        <div class="hd">
          <h2>总止损亏损额度 <span class="st pri num" id="lossLimitBadge">-$50.00</span></h2>
          <span class="mut">实时热生效 · 重启按 .env 恢复</span>
        </div>
        <div class="mut" id="lossCustomNote">点击下方快捷卡片切换，或在底部自定义填入（$5 ~ $10,000）</div>
        <div class="loss-grid" id="lossCards"></div>
        <div class="row" style="margin-top:10px;padding-top:8px;border-top:1px solid var(--line)">
          <input type="number" id="customLossInput" min="5" max="10000" step="any" placeholder="自定义亏损额度 (5 ~ 10000 U)" style="flex:1;min-width:165px">
          <button id="btnApplyLoss" class="sm pri">应用自定义</button>
          <button id="btnResetEnvLoss" class="sm">恢复 .env 默认</button>
        </div>
      </section>

      <section class="card">
        <div class="hd"><h2>微仓风控笼子 (只读)</h2><span class="st pri">策略与影子盘 1:1 锁定</span></div>
        <div class="kv" id="riskKv"></div>
      </section>

      <section class="card">
        <div class="hd">
          <h2>实盘成交 / 订单 / 结算 / 实时日志</h2>
          <div>
            <button id="btnHistExport" class="lnk">📦 导出日志包</button>
            <button id="btnHistRefresh" class="lnk">刷新历史</button>
          </div>
        </div>
        <div class="tabs" id="histTabs"></div>
        <div id="histBody"></div>
      </section>
    </div>
  </div>
</div>
</div><div id="toast"></div>

<script>
const BASE = location.pathname.replace(/\/(?:control\/?)?$/, "");
const $ = id => document.getElementById(id);
let state = null, hist = null, busy = false, keyBad = false, histTab = "fills";
try {
  const k = sessionStorage.getItem("v5e_key");
  if (k) { $("keyInput").value = k; $("chkRemember").checked = true; }
  histTab = localStorage.getItem("v5e_histtab") || histTab;
} catch (e) {}

function saveKey() {
  try {
    if ($("chkRemember").checked) sessionStorage.setItem("v5e_key", $("keyInput").value);
    else sessionStorage.removeItem("v5e_key");
  } catch (e) {}
}
$("chkRemember").addEventListener("change", saveKey);
$("keyInput").addEventListener("input", () => { keyBad = false; saveKey(); });
$("keyInput").addEventListener("keydown", e => { if (e.key === "Enter") { keyBad = false; loadAll(true); } });
$("btnUnlock").addEventListener("click", () => { keyBad = false; loadAll(true); });
$("btnRefresh").addEventListener("click", () => loadAll(true));
$("btnHistRefresh").addEventListener("click", () => loadHistory());

function toast(msg, ok) {
  const t = $("toast");
  t.textContent = msg;
  t.className = ok ? "ok" : "bad";
  t.style.display = "block";
  clearTimeout(toast.tm);
  toast.tm = setTimeout(() => { t.style.display = "none"; }, 6000);
}
function el(tag, cls, txt) {
  const e = document.createElement(tag);
  if (cls) e.className = cls;
  if (txt !== undefined && txt !== null) e.textContent = String(txt);
  return e;
}
function money(v) {
  const n = Number(v || 0);
  return (n >= 0 ? "+" : "-") + "$" + Math.abs(n).toFixed(2);
}
function fmtTs(ms) {
  if (!ms) return "—";
  const d = new Date(Number(ms));
  const p = n => String(n).padStart(2, "0");
  return `${p(d.getMonth()+1)}-${p(d.getDate())} ${p(d.getHours())}:${p(d.getMinutes())}:${p(d.getSeconds())}`;
}
function authHeaders() {
  const k = $("keyInput").value.trim();
  return k ? { "X-Control-Key": k } : {};
}

async function loadState() {
  if (keyBad) return;
  try {
    const r = await fetch(BASE + "/api/state", { cache: "no-store", headers: authHeaders() });
    if (r.status === 403 || r.status === 429) {
      let j = {}; try { j = await r.json(); } catch (e) {}
      document.body.classList.add("locked");
      $("authCard").style.display = "";
      $("authMsg").textContent = j.message || ("HTTP " + r.status);
      $("meta").textContent = "已锁定：" + (j.message || ("HTTP " + r.status));
      $("bar").replaceChildren(el("span", "st warn", "需要控制口令"));
      if ($("keyInput").value.trim() || j.nokey) keyBad = true;
      return;
    }
    if (!r.ok) throw new Error("HTTP " + r.status);
    state = await r.json();
    document.body.classList.remove("locked");
    $("authCard").style.display = state.auth_required ? "" : "none";
    if (state.auth_required) $("authMsg").textContent = "已通过口令验证。";
    renderState();
  } catch (e) {
    $("meta").textContent = "连接失败：" + e.message;
  }
}

async function loadHistory() {
  if (keyBad || document.body.classList.contains("locked")) return;
  try {
    const r = await fetch(BASE + "/api/history", { cache: "no-store", headers: authHeaders() });
    if (!r.ok) return;
    hist = await r.json();
    renderHistory();
  } catch (e) {}
}

async function loadAll(forceHist) {
  await loadState();
  if (forceHist || !hist) await loadHistory();
}

async function sendAction(body, urgent) {
  if (busy && !urgent) return false;
  if (state && state.auth_required && !$("keyInput").value.trim()) {
    toast("请先输入控制口令", false);
    return false;
  }
  busy = true;
  let ok = false;
  try {
    const payload = { ...body };
    const k = $("keyInput").value.trim();
    if (k) payload.key = k;
    const r = await fetch(BASE + "/api/action", {
      method: "POST",
      headers: { "Content-Type": "application/json", ...authHeaders() },
      body: JSON.stringify(payload),
    });
    let j = {}; try { j = await r.json(); } catch (e) {}
    ok = !!j.ok;
    toast(j.message || ("HTTP " + r.status), ok);
    await loadAll(true);
  } catch (e) {
    toast("操作失败：" + e.message, false);
  } finally {
    busy = false;
  }
  return ok;
}

function renderState() {
  if (!state) return;
  const m = state.metrics || {}, ws = state.ws || {}, ac = state.account || {}, rk = state.risk || {};
  const modeStr = state.is_live ? "LIVE 实盘" : "PAPER 模拟";
  $("meta").textContent = `${modeStr} · ${state.strategy} · ${state.generated_at}`;
  const up = Number(state.uptime_s || 0);
  $("uptime").textContent = `已运行 ${Math.floor(up/3600)}h ${Math.floor((up%3600)/60)}m`;

  const maxLoss = Number(rk.max_total_loss_usd || 50);
  let badgeText = "运行中", badgeCls = "st ok";
  if (state.stop_loss_tripped) { badgeText = `🛑 ${maxLoss.toFixed(0)}U总止损已停机锁定`; badgeCls = "st bad"; }
  else if (state.draining) { badgeText = state.drain_ready ? "🔄 已排空(可安全更新)" : "🔄 正在排空挂单…"; badgeCls = "st warn"; }
  else if (state.paused) { badgeText = "⏸ 已暂停开新仓"; badgeCls = "st warn"; }
  $("runBadge").textContent = badgeText;
  $("runBadge").className = badgeCls;

  const bar = $("bar");
  bar.replaceChildren();
  const wsPill = (ok, label) => el("span", ok ? "st ok" : "st bad", label);
  bar.append(
    el("span", state.is_live ? "st pri" : "st", modeStr),
    el("span", badgeCls, badgeText),
    wsPill(ws.spot_bbo, "SpotBBO"),
    wsPill(ws.spot_flow, "SpotFlow"),
    wsPill(ws.perp_bbo, "PerpBBO"),
    wsPill(ws.perp_depth, "PerpL2"),
    wsPill(ws.okx, "OKX"),
    wsPill(ws.bybit, "Bybit"),
    wsPill(ws.deribit, "Deribit"),
    wsPill(ws.predict_ws, "PredictWS"),
  );
  const chip = (k, v, cls) => {
    const s = el("span");
    s.append(el("span", "k", k), el("b", "num" + (cls ? " " + cls : ""), v));
    return s;
  };
  const cpnl = Number(m.cum_realized_pnl || 0);
  bar.append(
    chip("累计已结", money(cpnl), cpnl >= 0 ? "pos" : "neg"),
    chip("本局三币", `$${Number(m.slot_risk_usd || 0).toFixed(2)} / $${Number(rk.max_slot_risk_usd || 0).toFixed(2)}`),
    chip("总在途", `$${Number(m.unsettled_risk_usd || 0).toFixed(2)} / $${Number(rk.max_open_usd || 0).toFixed(2)}`),
    chip("挂单", String(m.active_orders_n || 0)),
  );
  if (ac.usdt_u != null) bar.append(chip("USDT", "$" + Number(ac.usdt_u).toFixed(2)));
  if (ac.bnb_text) bar.append(chip("BNB", ac.bnb_text));

  const lossUsed = Math.max(0, -cpnl);
  const pct = Math.min(100, (lossUsed / Math.max(1, maxLoss)) * 100);
  $("slText").textContent = `已结 ${money(cpnl)} ｜ 已用止损额度 $${lossUsed.toFixed(2)} / $${maxLoss.toFixed(2)} (${pct.toFixed(1)}%)`;
  const slBar = $("slBar");
  slBar.style.width = pct.toFixed(1) + "%";
  slBar.className = pct >= 75 ? "bad" : (pct >= 40 ? "warn" : "");

  $("btnPause").disabled = state.paused || state.draining || state.stop_loss_tripped;
  $("btnResume").disabled = (!state.paused && !state.draining) || state.stop_loss_tripped;
  $("btnRedeem").disabled = !state.is_live;

  const kv = $("acctKv");
  kv.replaceChildren();
  const addKv = (box, k, v, tone) => box.append(el("div", "k", k), el("div", "v num" + (tone ? " " + tone : ""), v));
  if (ac.maker) {
    addKv(kv, "下单钱包", `${ac.maker} (${ac.is_kernel ? "Kernel智能账户" : "EOA"} / chain ${ac.chain_id})`);
    if (ac.is_kernel && ac.signer) addKv(kv, "签名钱包", ac.signer);
    if (ac.usdt_u != null) addKv(kv, "链上余额", `USDT $${Number(ac.usdt_u).toFixed(2)} ｜ BNB ${ac.bnb_text || "?"} (${ac.balance_at || ""})`);
    else addKv(kv, "链上余额", "正在后台拉取中（可点上方「刷新余额/授权自检」）");
    if (ac.approvals_std_ok != null) addKv(kv, "链上授权", `标准5项 ${ac.approvals_std_ok ? "✓ 正常" : "✗ 缺失"} ｜ 收益型5项 ${ac.approvals_yb_ok ? "✓ 正常" : "—"}`, ac.approvals_std_ok ? "ok" : "bad");
    if (ac.exchange_open_count != null) addKv(kv, "交易所挂单", `${ac.exchange_open_count} 张`);
    if (ac.last_check_err) addKv(kv, "自检提示", ac.last_check_err, "warn");
  } else if (state.is_live) {
    addKv(kv, "运行模式", "LIVE 实盘（正在加载钱包状态…）");
  } else {
    addKv(kv, "运行模式", "模拟盘 (PAPER)，未加载实盘私钥");
  }
  if (state.is_live) {
    addKv(kv, "BNB自动领奖", state.auto_redeem_enabled ? "已开启 (定时链上代领)" : "已关闭 (默认由Predict账号自动领取)");
  }
  if (state.last_redeem && state.last_redeem.at) {
    const r = state.last_redeem;
    addKv(kv, "最近领奖", `${r.at}｜新领 ${r.redeemed} 笔 (+$${Number(r.redeemed_usd || 0).toFixed(2)})｜可领 ${r.claimable}｜待确认 ${r.pending_tx}`);
  }

  const rkv = $("riskKv");
  rkv.replaceChildren();
  const lims = rk.assets || {};
  addKv(rkv, "BTC-15M", `$${Number((lims.BTC||{}).order_usd||0).toFixed(2)} / 笔 × 最多 ${(lims.BTC||{}).max_fills||2} 笔`);
  addKv(rkv, "ETH-15M", `$${Number((lims.ETH||{}).order_usd||0).toFixed(2)} / 笔 × 最多 ${(lims.ETH||{}).max_fills||2} 笔`);
  addKv(rkv, "BNB-15M", `$${Number((lims.BNB||{}).order_usd||0).toFixed(2)} / 笔 × 最多 ${(lims.BNB||{}).max_fills||2} 笔`);
  addKv(rkv, "单局三币上限", `$${Number(rk.max_slot_risk_usd||0).toFixed(2)} ｜ 跨窗口总敞口上限 $${Number(rk.max_open_usd||0).toFixed(2)}`);
  addKv(rkv, "总止损硬停机", `-$${Number(rk.max_total_loss_usd||50).toFixed(2)} (触发写锁文件 + exit 0，systemd 绝不自动重启)`);
  const impTxt = state.require_top_improve ? "仅+1¢抢新队首" : (state.allow_bid2_preposition ? "模型主导+买二占坑" : "模型主导(买一/+1¢抢队首)");
  addKv(rkv, "当前策略规则", `模型主导(margin=1.5¢ · 主动追新队首 · 钱包WS拒单秒退) · 模型-中价≤5.0¢ · ${impTxt} · IV/σ≤1.60 · left≥120s`);

  renderLossCards();
  renderMarketCards();
  renderMarkets();
  renderOrders();
}

const LOSS_PRESETS = [
  { v: 20, t: "超保守试跑" },
  { v: 50, t: "默认微仓" },
  { v: 100, t: "常规小额" },
  { v: 200, t: "进阶试盘" },
  { v: 500, t: "放量阶段" },
  { v: 1000, t: "高额上限" },
];

async function applyMaxLoss(val, label) {
  const rk = (state && state.risk) || {};
  const cur = Number(rk.max_total_loss_usd || 50);
  const cpnl = Number(((state && state.metrics) || {}).cum_realized_pnl || 0);
  const used = Math.max(0, -cpnl);
  if (!Number.isFinite(val) || val < 5 || val > 10000) {
    toast("亏损额度必须在 $5 ~ $10000 之间", false);
    return false;
  }
  const v2 = Math.round(val * 100) / 100;
  if (used >= v2) {
    toast(`新额度 $${v2.toFixed(2)} 必须大于当前已用亏损 $${used.toFixed(2)}`, false);
    return false;
  }
  const rem = Math.max(0, v2 - used);
  const tag = label ? ` (${label})` : "";
  if (!confirm(`确认将总止损亏损额度从 -$${cur.toFixed(2)} 调整为 -$${v2.toFixed(2)}${tag}？\n当前已用止损 $${used.toFixed(2)}，调整后剩余安全垫 $${rem.toFixed(2)}。\n（实时热生效，重启按 .env 恢复）`)) {
    return false;
  }
  return await sendAction({ action: "set_max_loss", max_total_loss_usd: v2 }, true);
}

function renderLossCards() {
  const box = $("lossCards");
  if (!box) return;
  const rk = (state && state.risk) || {};
  const m = (state && state.metrics) || {};
  const cur = Number(rk.max_total_loss_usd || 50);
  const envDef = Number(rk.env_max_total_loss_usd || cur);
  const cpnl = Number(m.cum_realized_pnl || 0);
  const used = Math.max(0, -cpnl);
  const locked = !!(state && state.stop_loss_tripped);
  const isPreset = LOSS_PRESETS.some(p => Math.abs(cur - p.v) < 0.005);

  const badge = $("lossLimitBadge");
  if (badge) {
    badge.textContent = `-$${cur.toFixed(2)}`;
    badge.className = "st num " + (locked ? "bad" : (Math.abs(cur - envDef) >= 0.005 ? "warn" : "pri"));
  }
  const note = $("lossCustomNote");
  if (note) {
    if (locked) {
      note.textContent = "已触发硬停机锁定，控制台不可调整额度（请使用 CLI --reset-stop-loss 解锁）";
    } else if (!isPreset) {
      note.textContent = `当前为自定义额度 -$${cur.toFixed(2)}（.env 默认 -$${envDef.toFixed(2)} · 剩余安全垫 $${Math.max(0, cur - used).toFixed(2)}）`;
    } else {
      note.textContent = `点击卡片快捷切换或自定义填入（.env 默认 -$${envDef.toFixed(2)} · 剩余安全垫 $${Math.max(0, cur - used).toFixed(2)}）`;
    }
  }

  const nodes = [];
  for (const p of LOSS_PRESETS) {
    const isOn = Math.abs(cur - p.v) < 0.005;
    const tooLow = used >= p.v;
    const card = el("button", "loss-card" + (isOn ? " on" : ""));
    card.type = "button";
    card.append(
      el("span", "amt num", `$${p.v}`),
      el("span", "tag", isOn ? "✓ 当前生效" : p.t),
      el("span", "sub num", tooLow ? "低于已用亏损" : `余 $${Math.max(0, p.v - used).toFixed(0)}`),
    );
    if (locked || tooLow) {
      card.disabled = true;
      card.title = locked ? "已触发硬停机锁定" : `已用亏损 $${used.toFixed(2)} >= $${p.v}`;
    } else if (!isOn) {
      card.addEventListener("click", () => applyMaxLoss(p.v, p.t));
    }
    nodes.push(card);
  }
  box.replaceChildren(...nodes);

  const btnApply = $("btnApplyLoss");
  const inp = $("customLossInput");
  if (btnApply) btnApply.disabled = locked;
  if (inp) inp.disabled = locked;
  const btnDef = $("btnResetEnvLoss");
  if (btnDef) {
    btnDef.textContent = `恢复 .env 默认 ($${envDef.toFixed(0)})`;
    btnDef.disabled = locked || Math.abs(cur - envDef) < 0.005 || used >= envDef;
  }
}

function renderMarketCards() {
  const box = $("mktCards");
  if (!box) return;
  const avail = (state && state.available_markets) || ["BTC-15M", "ETH-15M", "BNB-15M"];
  const active = (state && state.active_markets) || [];
  const activeSet = new Set(active);
  const byKey = {};
  for (const r of ((state && state.markets) || [])) byKey[r.spec_key] = r;
  const lims = ((state && state.risk && state.risk.assets) || {});
  const actOrdsByKey = {};
  for (const o of ((state && state.active_orders) || [])) {
    actOrdsByKey[o.spec_key] = (actOrdsByKey[o.spec_key] || 0) + 1;
  }

  $("mktActiveBadge").textContent = `已启用 ${active.length}/${avail.length}`;
  $("mktActiveBadge").className = active.length > 0 ? "st ok" : "st warn";

  const nodes = [];
  for (const k of avail) {
    const isOn = activeSet.has(k);
    const asset = k.split("-")[0];
    const lim = lims[asset] || {};
    const live = byKey[k];
    const ordN = actOrdsByKey[k] || 0;

    const card = el("div", "mkt-card " + (isOn ? "on" : "off"));
    const top = el("div", "top");
    top.append(
      el("span", "title num", k),
      el("span", isOn ? "st ok" : "st", isOn ? "运行中" : "已停用"),
    );
    const specLine = el("div", "info num", `单笔 $${Number(lim.order_usd || 0).toFixed(2)} × ${lim.max_fills || 2} 笔${ordN ? ` · 挂单 ${ordN}` : ""}`);
    let statTxt = "点击下方可随时热启用";
    if (isOn) {
      if (live && live.up_bid != null) {
        const edgeTxt = live.best_edge_c != null ? `Edge ${live.best_edge_c >= 0 ? "+" : ""}${Number(live.best_edge_c).toFixed(1)}¢` : "Edge —";
        statTxt = `UP ${(live.up_bid*100).toFixed(0)}/${(live.up_ask*100).toFixed(0)}¢ · ${edgeTxt} · ${Number(live.left_s||0).toFixed(0)}s`;
      } else {
        statTxt = (live && live.status_note) || "正在发现市场/订阅盘口…";
      }
    }
    const statLine = el("div", "info num", statTxt);

    const btn = el("button", "sm " + (isOn ? "warn" : "ok"), isOn ? "⏸ 停用此市场" : "▶️ 启用此市场");
    if (isOn && active.length <= 1) {
      btn.disabled = true;
      btn.title = "至少保留 1 个启用市场";
    } else {
      btn.addEventListener("click", () => {
        const next = isOn ? active.filter(x => x !== k) : avail.filter(x => activeSet.has(x) || x === k);
        if (isOn && ordN > 0) {
          if (!confirm(`停用 ${k} 将立即撤销该市场 ${ordN} 张活跃挂单，确定继续？`)) return;
        }
        sendAction({ action: "set_markets", markets: next }, true);
      });
    }
    card.append(top, specLine, statLine, btn);
    nodes.push(card);
  }
  box.replaceChildren(...nodes);

  const rti = !!(state && state.require_top_improve);
  const btnImp = $("btnToggleImprove");
  if (btnImp) {
    btnImp.textContent = rti ? "✅ 仅 +1¢ 抢新队首（点此允许退买一）" : "⚡ 模型主导抢队首/退买一（点此仅抢队首）";
    btnImp.className = "sm " + (rti ? "ok" : "warn");
  }
  const b2 = !!(state && state.allow_bid2_preposition);
  const btnB2 = $("btnToggleBid2");
  if (btnB2) {
    btnB2.textContent = b2 ? "🎯 买二占坑：开（点此关闭）" : "🛡 买二占坑：关（点此开启）";
    btnB2.className = "sm " + (b2 ? "ok" : "");
  }
}

function renderMarkets() {
  const box = $("mktTable");
  const rows = (state && state.markets) || [];
  if (!rows.length) { box.textContent = "等待市场发现…"; return; }
  const tbl = el("table");
  tbl.innerHTML = "<thead><tr><th>市场</th><th>剩余</th><th>盘口 UP</th><th>公允 UP</th><th>最佳Edge</th><th>σ_har</th><th>IV/σ</th><th>L1抽梯</th><th>本局笔数/风险</th><th>状态</th></tr></thead>";
  const tb = el("tbody");
  for (const r of rows) {
    const tr = el("tr");
    tr.append(
      el("td", "num", r.spec_key),
      el("td", "num", `${Number(r.left_s||0).toFixed(0)}s`),
      el("td", "num", r.up_bid != null ? `${(r.up_bid*100).toFixed(0)}/${(r.up_ask*100).toFixed(0)}¢` : "—"),
      el("td", "num", r.p_xex_up != null ? `${(r.p_xex_up*100).toFixed(1)}%` : "—"),
      el("td", "num " + ((r.best_edge_c||0) >= 0.5 && (r.best_edge_c||0) <= 8 ? "pos" : ""), r.best_edge_c != null ? `${r.best_edge_c >= 0 ? "+" : ""}${Number(r.best_edge_c).toFixed(1)}¢ (${r.best_side||""})` : "—"),
      el("td", "num " + ((r.sigma_har||0) > 1.5 ? "neg" : ""), r.sigma_har != null ? Number(r.sigma_har).toFixed(2) : "—"),
      el("td", "num " + (r.iv_ratio == null || r.iv_ratio > 1.60 ? "neg" : ""), r.iv_ratio != null ? Number(r.iv_ratio).toFixed(2) : "缺失"),
      el("td", "num " + (r.l1_pull == null || r.l1_pull > 0.25 ? "neg" : ""), r.l1_pull != null ? `${(r.l1_pull*100).toFixed(0)}%` : "缺失"),
      el("td", "num", `${r.fills_n||0}/${r.max_fills||2} ($${Number(r.market_risk_usd||0).toFixed(2)})`),
      el("td", "", r.status_note || "—"),
    );
    tb.append(tr);
  }
  tbl.append(tb);
  box.replaceChildren(tbl);
}

function renderOrders() {
  const rows = (state && state.active_orders) || [];
  $("ordCnt").textContent = `(${rows.length} 张)`;
  const box = $("ordTable");
  if (!rows.length) { box.textContent = "当前无活跃挂单"; return; }
  const tbl = el("table");
  tbl.innerHTML = "<thead><tr><th>单号</th><th>市场</th><th>方向</th><th>挂价</th><th>份额/成本</th><th>Edge</th><th>状态</th><th>操作</th></tr></thead>";
  const tb = el("tbody");
  for (const o of rows) {
    const tr = el("tr");
    const btn = el("button", "sm bad", "撤单");
    btn.addEventListener("click", () => sendAction({ action: "cancel_order", order_hash: o.order_hash }, true));
    const tdAct = el("td"); tdAct.append(btn);
    tr.append(
      el("td", "num", o.order_id ? "#" + o.order_id : o.order_hash.slice(0, 10)),
      el("td", "num", o.spec_key),
      el("td", "num", (o.side || "").toUpperCase()),
      el("td", "num", `${(Number(o.price||0)*100).toFixed(0)}¢`),
      el("td", "num", `${Number(o.shares||0).toFixed(2)} ($${Number(o.notional_u||0).toFixed(2)})`),
      el("td", "num", o.edge_at_place_c != null ? `${Number(o.edge_at_place_c).toFixed(1)}¢` : "—"),
      el("td", "num", o.status),
      tdAct,
    );
    tb.append(tr);
  }
  tbl.append(tb);
  box.replaceChildren(tbl);
}

function renderHistory() {
  const tabs = [["fills", "实盘成交"], ["orders", "近期订单"], ["markets", "窗口结算"], ["logs", "实时日志"]];
  const tbBox = $("histTabs");
  tbBox.replaceChildren();
  for (const [k, lbl] of tabs) {
    const b = el("button", "tab" + (histTab === k ? " sel" : ""), lbl);
    b.addEventListener("click", () => {
      histTab = k;
      try { localStorage.setItem("v5e_histtab", k); } catch (e) {}
      renderHistory();
    });
    tbBox.append(b);
  }
  const body = $("histBody");
  if (!hist) { body.textContent = "加载中…"; return; }
  if (histTab === "logs") {
    const pre = el("pre", "log", (hist.logs || []).join("\n") || "暂无日志");
    body.replaceChildren(pre);
    pre.scrollTop = pre.scrollHeight;
    return;
  }
  const tbl = el("table");
  const tb = el("tbody");
  if (histTab === "fills") {
    tbl.innerHTML = "<thead><tr><th>时间</th><th>市场</th><th>方向</th><th>成交价</th><th>成本</th><th>RTT</th><th>滑点/类型</th><th>5s MO</th><th>30s MO</th><th>120s MO</th><th>结果/PnL</th></tr></thead>";
    for (const f of (hist.fills || [])) {
      const tr = el("tr");
      const pnl = f.realized_pnl_u;
      tr.append(
        el("td", "num", fmtTs(f.fill_ms)),
        el("td", "num", f.spec_key),
        el("td", "num", (f.side||"").toUpperCase()),
        el("td", "num", `${(Number(f.price||0)*100).toFixed(1)}¢`),
        el("td", "num", `$${Number(f.notional_u||0).toFixed(2)}`),
        el("td", "num", f.place_rtt_ms != null ? `${f.place_rtt_ms}ms` : "—"),
        el("td", "num", f.slip_at_fill_c != null ? `${Number(f.slip_at_fill_c).toFixed(1)}¢ ${f.is_hard_fill ? "HARD" : "SOFT"}` : "—"),
        el("td", "num " + ((f.markout_5s_c||0) >= 0 ? "pos" : "neg"), f.markout_5s_c != null ? `${Number(f.markout_5s_c).toFixed(2)}¢` : "—"),
        el("td", "num " + ((f.markout_30s_c||0) >= 0 ? "pos" : "neg"), f.markout_30s_c != null ? `${Number(f.markout_30s_c).toFixed(2)}¢` : "—"),
        el("td", "num " + ((f.markout_120s_c||0) >= 0 ? "pos" : "neg"), f.markout_120s_c != null ? `${Number(f.markout_120s_c).toFixed(2)}¢` : "—"),
        el("td", "num " + (pnl != null ? (pnl >= 0 ? "pos" : "neg") : ""), pnl != null ? `${(f.outcome||"").toUpperCase()} ${money(pnl)}` : "未结"),
      );
      tb.append(tr);
    }
  } else if (histTab === "orders") {
    tbl.innerHTML = "<thead><tr><th>时间</th><th>市场</th><th>方向</th><th>价格</th><th>状态</th><th>下单/撤单RTT</th><th>原因</th></tr></thead>";
    for (const o of (hist.orders || [])) {
      const tr = el("tr");
      tr.append(
        el("td", "num", fmtTs(o.created_ms)),
        el("td", "num", o.spec_key),
        el("td", "num", (o.side||"").toUpperCase()),
        el("td", "num", `${(Number(o.price||0)*100).toFixed(0)}¢`),
        el("td", "num", o.status),
        el("td", "num", `${o.place_rtt_ms ?? "—"} / ${o.cancel_rtt_ms ?? "—"}ms`),
        el("td", "", (o.cancel_reason || o.error || "").slice(0, 48)),
      );
      tb.append(tr);
    }
  } else {
    tbl.innerHTML = "<thead><tr><th>窗口</th><th>结果</th><th>成本</th><th>赔付</th><th>PnL</th></tr></thead>";
    for (const m of (hist.markets || [])) {
      const tr = el("tr");
      const pnl = Number(m.pnl_u || 0);
      tr.append(
        el("td", "num", m.slug),
        el("td", "num", (m.official_outcome || m.final_outcome || "未结").toUpperCase()),
        el("td", "num", `$${Number(m.cost_u||0).toFixed(2)}`),
        el("td", "num", `$${Number(m.payout_u||0).toFixed(2)}`),
        el("td", "num " + (pnl >= 0 ? "pos" : "neg"), money(pnl)),
      );
      tb.append(tr);
    }
  }
  tbl.append(tb);
  const wrap = el("div", "tbl");
  wrap.append(tbl);
  body.replaceChildren(wrap);
}

$("btnPause").addEventListener("click", () => sendAction({ action: "pause" }));
$("btnResume").addEventListener("click", () => sendAction({ action: "resume" }));
$("btnDrain").addEventListener("click", () => {
  if (confirm("进入安全排空 (Drain) 模式：停止开新仓并立即撤光所有挂单，等待无感代码更新？")) {
    sendAction({ action: "drain" }, true);
  }
});
$("btnEmergency").addEventListener("click", () => {
  if (confirm("确定紧急暂停并撤光全部挂单？")) sendAction({ action: "emergency_stop", include_account: true }, true);
});
$("btnCancelAll").addEventListener("click", () => {
  if (confirm("确定撤销所有活跃挂单？")) sendAction({ action: "cancel_all", include_account: true }, true);
});
$("btnCheck").addEventListener("click", () => sendAction({ action: "check" }));
$("btnRedeem").addEventListener("click", () => sendAction({ action: "redeem" }));
$("btnOnlyBtc").addEventListener("click", () => {
  sendAction({ action: "set_markets", markets: ["BTC-15M"] }, true);
});
$("btnAllMkts").addEventListener("click", () => {
  const avail = (state && state.available_markets) || ["BTC-15M", "ETH-15M", "BNB-15M"];
  sendAction({ action: "set_markets", markets: avail }, true);
});
$("btnToggleImprove").addEventListener("click", () => {
  const cur = !!(state && state.require_top_improve);
  sendAction({ action: "set_markets", require_top_improve: !cur }, true);
});
$("btnToggleBid2").addEventListener("click", () => {
  const cur = !!(state && state.allow_bid2_preposition);
  sendAction({ action: "set_markets", allow_bid2_preposition: !cur }, true);
});
async function submitCustomLoss() {
  const inp = $("customLossInput");
  if (!inp) return;
  const raw = inp.value.trim();
  if (!raw) { toast("请输入自定义亏损额度 (5 ~ 10000)", false); inp.focus(); return; }
  const ok = await applyMaxLoss(Number(raw), "自定义");
  if (ok) inp.value = "";
}
$("btnApplyLoss").addEventListener("click", submitCustomLoss);
$("customLossInput").addEventListener("keydown", e => { if (e.key === "Enter") submitCustomLoss(); });
$("btnResetEnvLoss").addEventListener("click", () => {
  const envDef = Number(((state && state.risk) || {}).env_max_total_loss_usd || 50);
  applyMaxLoss(envDef, ".env 默认");
});

let exporting = false;
async function exportLogs() {
  if (exporting) return;
  exporting = true;
  const btns = [$("btnTopExport"), $("btnExport"), $("btnHistExport")].filter(Boolean);
  const oldTxt = btns.map(b => b.textContent);
  btns.forEach(b => { b.disabled = true; b.textContent = "⏳ 正在打包压缩…"; });
  try {
    const payload = { format: "zip" };
    const k = $("keyInput").value.trim();
    if (k) payload.key = k;
    const r = await fetch(BASE + "/api/export-logs", {
      method: "POST",
      headers: { "Content-Type": "application/json", ...authHeaders() },
      body: JSON.stringify(payload),
    });
    if (!r.ok) {
      let j = {}; try { j = await r.json(); } catch (e) {}
      toast(j.message || ("导出失败 HTTP " + r.status), false);
      return;
    }
    const blob = await r.blob();
    const cd = r.headers.get("Content-Disposition") || "";
    const m = cd.match(/filename="([^"]+)"/);
    const fname = (m && m[1]) ? m[1] : "v5e_live_logs.zip";
    const url = URL.createObjectURL(blob);
    const a = document.createElement("a");
    a.href = url; a.download = fname;
    document.body.appendChild(a); a.click(); a.remove();
    setTimeout(() => URL.revokeObjectURL(url), 5000);
    const sz = blob.size >= 1048576 ? `${(blob.size/1048576).toFixed(2)} MB` : `${(blob.size/1024).toFixed(1)} KB`;
    toast(`日志压缩包已下载：${fname} (${sz})`, true);
  } catch (e) {
    toast("导出失败：" + e.message, false);
  } finally {
    btns.forEach((b, i) => { b.disabled = false; b.textContent = oldTxt[i]; });
    exporting = false;
  }
}
$("btnTopExport").addEventListener("click", exportLogs);
$("btnExport").addEventListener("click", exportLogs);
$("btnHistExport").addEventListener("click", exportLogs);

loadAll(true);
setInterval(loadState, 2000);
setInterval(loadHistory, 6000);
</script></body></html>
"""


class WebConsoleServer:
    """Zero-impact daemon-thread HTTP server for V5-E live monitoring & safe ops control."""

    def __init__(
        self,
        bot: Any,
        loop: asyncio.AbstractEventLoop | None,
        *,
        host: str = "127.0.0.1",
        port: int = 8788,
        token: str = "",
        control_key: str = "",
    ):
        self.bot = bot
        self.loop = loop
        self.host = (host or "127.0.0.1").strip()
        self.port = int(port)
        self.token = (token or "").strip().strip("/")
        self.control_key = (control_key or "").strip()
        self.is_loopback = _is_loopback_host(self.host)

        self._page_bytes = CONTROL_HTML.encode("utf-8")
        self._page_gzip = gzip.compress(self._page_bytes, compresslevel=9)
        self._auth_lock = threading.Lock()
        self._export_lock = threading.Lock()
        self._fails_by_ip: dict[str, list[float]] = {}
        self._lock_until_ip: dict[str, float] = {}
        self._fails_global: list[float] = []
        self._lock_until_global: float = 0.0
        self._httpd: ThreadingHTTPServer | None = None
        self._thread: threading.Thread | None = None

    @property
    def auth_required(self) -> bool:
        return bool(self.control_key) or (not self.is_loopback)

    def _strip_prefix(self, raw_path: str) -> str | None:
        path = urllib.parse.urlsplit(raw_path).path or "/"
        if len(path) > 1:
            path = path.rstrip("/") or "/"
        if path == "/health":
            return "/health"
        if not self.token:
            return path
        parts = path.strip("/").split("/")
        if len(parts) < 2 or parts[0] != "p":
            return None
        if not parts[1].isascii() or not hmac.compare_digest(parts[1], self.token):
            return None
        return "/" + "/".join(parts[2:]) if len(parts) > 2 else "/"

    @staticmethod
    def _client_ip(headers: dict[str, str], peer_ip: str) -> str:
        try:
            proxied = not peer_ip or ipaddress.ip_address(peer_ip).is_private or ipaddress.ip_address(peer_ip).is_loopback
        except ValueError:
            proxied = False
        xff = headers.get("x-forwarded-for", "").strip()
        if proxied and xff:
            last = xff.split(",")[-1].strip()
            if last:
                return last[:64]
        return peer_ip or "-"

    def _record_auth_fail(self, client: str, now_m: float) -> None:
        fails = [t for t in self._fails_by_ip.get(client, []) if now_m - t < LOCK_DURATION_S] + [now_m]
        if len(fails) >= LOCK_TRIES_PER_IP:
            self._lock_until_ip[client] = now_m + LOCK_DURATION_S
            fails = []
        self._fails_by_ip[client] = fails
        self._fails_global = [t for t in self._fails_global if now_m - t < LOCK_DURATION_S] + [now_m]
        if len(self._fails_global) >= LOCK_TRIES_GLOBAL:
            self._lock_until_global = now_m + LOCK_DURATION_S
            self._fails_global = []
        if len(self._fails_by_ip) > 500:
            for old in list(self._fails_by_ip)[:-500]:
                self._fails_by_ip.pop(old, None)

    def _check_auth(self, headers: dict[str, str], body_key: str, peer_ip: str) -> tuple[int, dict[str, Any]] | None:
        client = self._client_ip(headers, peer_ip)
        if not self.control_key:
            if not self.is_loopback:
                return 403, {
                    "ok": False, "locked": True, "nokey": True,
                    "message": "非本机监听必须配置 WEB_CONTROL_KEY（环境变量）后重启，防止公网裸奔",
                }
            if client != "-" and not _is_loopback_host(client):
                return 403, {
                    "ok": False, "locked": True, "nokey": True,
                    "message": "检测到非本机反代请求，请设置 WEB_CONTROL_KEY 后访问",
                }
            return None

        now_m = time.monotonic()
        with self._auth_lock:
            if now_m < self._lock_until_global:
                rem = int(self._lock_until_global - now_m) + 1
                return 429, {"ok": False, "locked": True, "message": f"全站口令错误过多，请 {rem} 秒后再试"}
            if now_m < self._lock_until_ip.get(client, 0.0):
                rem = int(self._lock_until_ip[client] - now_m) + 1
                return 429, {"ok": False, "locked": True, "message": f"口令错误次数过多，请 {rem} 秒后再试"}
            supplied = (body_key or headers.get("x-control-key", "")).strip()
            if not supplied:
                return 403, {"ok": False, "locked": True, "message": "请输入控制口令 WEB_CONTROL_KEY"}
            if not supplied.isascii() or not hmac.compare_digest(supplied, self.control_key):
                self._record_auth_fail(client, now_m)
                return 403, {"ok": False, "locked": True, "message": "口令错误"}
            self._fails_by_ip.pop(client, None)
            return None

    def dispatch(
        self,
        method: str,
        raw_path: str,
        headers: dict[str, str],
        body: bytes = b"",
        peer_ip: str = "127.0.0.1",
    ) -> tuple[int, str, bytes]:
        m = method.upper()
        norm_hdrs = {str(k).lower(): str(v) for k, v in headers.items()}
        sub = self._strip_prefix(raw_path)
        if sub is None:
            return 404, "text/plain; charset=utf-8", b"not found"
        if sub == "/health":
            return (200, "text/plain; charset=utf-8", b"ok") if m in {"GET", "HEAD"} else (405, "text/plain; charset=utf-8", b"method not allowed")
        if sub in {"/", "/control"}:
            return (200, "text/html; charset=utf-8", self._page_bytes) if m in {"GET", "HEAD"} else (405, "text/plain; charset=utf-8", b"method not allowed")

        ctype_json = "application/json; charset=utf-8"
        if sub == "/api/state" and m in {"GET", "HEAD"}:
            if err := self._check_auth(norm_hdrs, "", peer_ip):
                return err[0], ctype_json, json.dumps(err[1], ensure_ascii=False).encode("utf-8")
            snap = dict(self.bot.get_console_snapshot())
            snap["auth_required"] = self.auth_required
            return 200, ctype_json, json.dumps(snap, ensure_ascii=False, default=str).encode("utf-8")

        if sub == "/api/history" and m in {"GET", "HEAD"}:
            if err := self._check_auth(norm_hdrs, "", peer_ip):
                return err[0], ctype_json, json.dumps(err[1], ensure_ascii=False).encode("utf-8")
            data = _read_history_ro(self.bot.ledger.db_path, self.bot.mode, self.bot.cfg.data_dir / "bot.log")
            return 200, ctype_json, json.dumps(data, ensure_ascii=False, default=str).encode("utf-8")

        if sub == "/api/export-logs" and m == "POST":
            if len(body) > MAX_BODY_BYTES:
                return 400, ctype_json, json.dumps({"ok": False, "message": "请求体过大"}, ensure_ascii=False).encode("utf-8")
            body_key = ""
            fmt = "zip"
            if body:
                try:
                    payload = json.loads(body.decode("utf-8") or "{}")
                    if isinstance(payload, dict):
                        body_key = str(payload.get("key") or "")
                        req_fmt = str(payload.get("format") or "zip").strip().lower()
                        if req_fmt in ("zip", "tar.gz"):
                            fmt = req_fmt
                except (ValueError, UnicodeDecodeError):
                    return 400, ctype_json, json.dumps({"ok": False, "message": "请求体不是有效 JSON"}, ensure_ascii=False).encode("utf-8")
            if err := self._check_auth(norm_hdrs, body_key, peer_ip):
                return err[0], ctype_json, json.dumps(err[1], ensure_ascii=False).encode("utf-8")
            if not self._export_lock.acquire(blocking=False):
                return 429, ctype_json, json.dumps({"ok": False, "message": "正在打包日志，请稍候"}, ensure_ascii=False).encode("utf-8")
            try:
                ctype_exp, _, archive = _build_logs_archive(
                    self.bot.ledger.db_path,
                    self.bot.cfg.data_dir,
                    fmt=fmt,
                    snapshot=self.bot.get_console_snapshot(),
                )
                return 200, ctype_exp, archive
            except Exception as exc:
                LOG.warning("控制台导出日志包失败: %s", exc)
                return 500, ctype_json, json.dumps({"ok": False, "message": f"打包失败: {exc}"}, ensure_ascii=False).encode("utf-8")
            finally:
                self._export_lock.release()

        if sub == "/api/action" and m == "POST":
            if len(body) > MAX_BODY_BYTES:
                return 400, ctype_json, json.dumps({"ok": False, "message": "请求体过大"}, ensure_ascii=False).encode("utf-8")
            try:
                payload = json.loads(body.decode("utf-8") or "{}")
                if not isinstance(payload, dict):
                    raise ValueError("not object")
            except (ValueError, UnicodeDecodeError):
                return 400, ctype_json, json.dumps({"ok": False, "message": "请求体不是有效 JSON"}, ensure_ascii=False).encode("utf-8")
            if err := self._check_auth(norm_hdrs, str(payload.get("key") or ""), peer_ip):
                return err[0], ctype_json, json.dumps(err[1], ensure_ascii=False).encode("utf-8")
            if self.loop is None or self.loop.is_closed():
                return 503, ctype_json, json.dumps({"ok": False, "message": "主交易循环尚未就绪"}, ensure_ascii=False).encode("utf-8")
            try:
                fut = asyncio.run_coroutine_threadsafe(self.bot.console_action(payload), self.loop)
                res = fut.result(timeout=25.0)
            except concurrent.futures.TimeoutError:
                res = {"ok": False, "message": "操作耗时超过 25s，后台仍在继续执行"}
            except Exception as exc:
                res = {"ok": False, "message": f"执行失败: {exc}"}
            code = 200 if res.get("ok") else 400
            return code, ctype_json, json.dumps(res, ensure_ascii=False, default=str).encode("utf-8")

        return 404, "text/plain; charset=utf-8", b"not found"

    def start(self) -> str:
        console = self

        class _Handler(BaseHTTPRequestHandler):
            protocol_version = "HTTP/1.1"

            def log_message(self, format: str, *args: Any) -> None:
                return

            def _serve(self, method: str) -> None:
                body = b""
                if method == "POST":
                    try:
                        clen = int(self.headers.get("Content-Length", "0"))
                    except ValueError:
                        clen = 0
                    if clen > MAX_BODY_BYTES:
                        self._send(400, "application/json; charset=utf-8", b'{"ok":false,"message":"too large"}', method)
                        return
                    if clen > 0:
                        body = self.rfile.read(clen)
                peer = self.client_address[0] if self.client_address else "127.0.0.1"
                hdrs = {k: v for k, v in self.headers.items()}
                try:
                    status, ctype, resp_body = console.dispatch(method, self.path, hdrs, body, peer)
                except Exception as exc:
                    LOG.debug("控制台请求异常: %s", exc)
                    status, ctype, resp_body = 500, "text/plain; charset=utf-8", b"internal error"
                self._send(status, ctype, resp_body, method)

            def _send(self, status: int, ctype: str, resp_body: bytes, method: str) -> None:
                is_archive_payload = ctype.startswith(("application/zip", "application/gzip"))
                use_gzip = (
                    status == 200
                    and not is_archive_payload
                    and len(resp_body) >= GZIP_MIN_BYTES
                    and "gzip" in str(self.headers.get("Accept-Encoding") or "").lower()
                )
                if use_gzip and resp_body is console._page_bytes:
                    out = console._page_gzip
                else:
                    out = gzip.compress(resp_body, compresslevel=6) if use_gzip else resp_body
                self.send_response(status)
                self.send_header("Content-Type", ctype)
                self.send_header("Content-Length", str(len(out)))
                if is_archive_payload and status == 200:
                    ts_bjt = dt.datetime.now(BEIJING).strftime("%Y%m%d_%H%M%S")
                    ext = "zip" if ctype.startswith("application/zip") else "tar.gz"
                    self.send_header("Content-Disposition", f'attachment; filename="v5e_{console.bot.mode}_logs_{ts_bjt}.{ext}"')
                if use_gzip:
                    self.send_header("Content-Encoding", "gzip")
                self.send_header("Vary", "Accept-Encoding")
                self.send_header("Cache-Control", "no-store")
                self.send_header("X-Content-Type-Options", "nosniff")
                self.send_header("Referrer-Policy", "no-referrer")
                self.send_header("X-Robots-Tag", "noindex")
                self.send_header(
                    "Content-Security-Policy",
                    "default-src 'self'; style-src 'unsafe-inline'; script-src 'unsafe-inline'; img-src 'none'; frame-ancestors 'none'",
                )
                self.send_header("Connection", "close")
                self.end_headers()
                if method != "HEAD":
                    with contextlib.suppress(Exception):
                        self.wfile.write(out)

            def do_GET(self) -> None:
                self._serve("GET")

            def do_HEAD(self) -> None:
                self._serve("HEAD")

            def do_POST(self) -> None:
                self._serve("POST")

        class _ReuseThreadingHTTPServer(ThreadingHTTPServer):
            allow_reuse_address = True
            daemon_threads = True

        self._httpd = _ReuseThreadingHTTPServer((self.host, self.port), _Handler)
        self.port = int(self._httpd.server_address[1])
        self._thread = threading.Thread(target=self._httpd.serve_forever, name="v5e-console-http", daemon=True)
        self._thread.start()
        suffix = f"/p/{self.token}/control" if self.token else "/"
        url_host = "127.0.0.1" if self.host == "0.0.0.0" else self.host
        return f"http://{url_host}:{self.port}{suffix}"

    def stop(self) -> None:
        if self._httpd is not None:
            with contextlib.suppress(Exception):
                self._httpd.shutdown()
            with contextlib.suppress(Exception):
                self._httpd.server_close()
            self._httpd = None
        if self._thread is not None:
            with contextlib.suppress(Exception):
                self._thread.join(timeout=2.0)
            self._thread = None

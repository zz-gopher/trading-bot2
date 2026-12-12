"""Low-Latency Market Data Feeds for Predict.fun V5-E Live Micro-Trader.

Exact feature parity with `model_vs_book_lab/feeds_lab.py` PLUS Stage 4 engineering upgrade:
1. Binance Spot WS: dedicated `@bookTicker` BBO socket + separate `@depth20@100ms` & `@aggTrade` flow socket
   (powers exact `spot_mid`, `mom_3s_bps`, `mom_10s_bps`, `hf_vol`, `spot_ofi_5s`, and fresh-trade drift check).
2. Binance USDS-M Perp WS (UPGRADED):
   - Dedicated ultra-lightweight `@bookTicker` socket (`_run_bbo_ws`) isolated from liquidation bursts!
   - Separate `@depth20@100ms` socket (`_run_depth_ws`) for `perp_obi_5` & `perp_ofi_5s`.
3. Cross-Exchange Lead WS: pure 50% OKX (`bbo-tbt`) + 50% Bybit (`orderbook.1`) with 30s detrended basis EMA.
4. Deribit ATM Option IV WS (`100ms` interpolated nearest >=1h expiry 3-strike bracket) + REST fallback.
5. Predict.fun Orderbook WS (`predictOrderbook/<market_id>`) with version guard & non-blocking heartbeat echo.
"""
from __future__ import annotations

import asyncio
import collections
import contextlib
import datetime as dt
import inspect
import json
import logging
import math
import re
import socket
import threading
import time
import urllib.parse
import urllib.request
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
from typing import Any, Callable

try:
    import requests as _requests
    from requests.adapters import HTTPAdapter as _HTTPAdapter
except ImportError:
    _requests = None
    _HTTPAdapter = None

from config import YEAR_SECONDS
from predict_client import _is_stale_keepalive_error, parse_levels

LOG = logging.getLogger("v5e.feeds")

BINANCE_REST_HOSTS = (
    "https://api.binance.com",
    "https://api1.binance.com",
    "https://data-api.binance.vision",
)
BINANCE_SPOT_WS_HOSTS = (
    "wss://stream.binance.com:9443",
    "wss://data-stream.binance.vision",
)
BINANCE_PERP_WS_HOSTS = (
    "wss://fstream.binance.com",
)


def _open_http_proxy_tunnel_sync(
    target_host: str, target_port: int, proxy_url: str, timeout: float = 10.0
) -> socket.socket:
    pu = urllib.parse.urlsplit(proxy_url)
    ph = pu.hostname or "127.0.0.1"
    pp = pu.port or 8080
    sock = socket.create_connection((ph, pp), timeout=timeout)
    try:
        req = (
            f"CONNECT {target_host}:{target_port} HTTP/1.1\r\n"
            f"Host: {target_host}:{target_port}\r\n"
            f"Proxy-Connection: Keep-Alive\r\n\r\n"
        ).encode("ascii")
        sock.sendall(req)
        buf = b""
        while b"\r\n\r\n" not in buf and len(buf) < 8192:
            chunk = sock.recv(1024)
            if not chunk:
                break
            buf += chunk
        first = buf.split(b"\r\n", 1)[0].decode("latin1", errors="replace")
        if " 200 " not in first:
            raise RuntimeError(f"Proxy CONNECT 失败: {first}")
        return sock
    except Exception:
        with contextlib.suppress(Exception):
            sock.close()
        raise


def _detect_proxy_url(target_host: str) -> str:
    if target_host in ("127.0.0.1", "localhost", "::1"):
        return ""
    proxies = urllib.request.getproxies()
    return (proxies.get("https") or proxies.get("http") or "").strip()


def _set_tcp_nodelay(ws: Any) -> None:
    with contextlib.suppress(Exception):
        tr = getattr(ws, "transport", None)
        sock = tr.get_extra_info("socket") if tr is not None else None
        if sock is not None:
            sock.setsockopt(socket.IPPROTO_TCP, socket.TCP_NODELAY, 1)


class _EventLagMonitor:
    """Clock-skew invariant detector for TCP/WS slow-consumer queue backlog."""

    def __init__(self, drop_ms: int = 2_000, reconnect_ms: int = 4_000, persist_s: float = 3.0):
        self.drop_ms = drop_ms
        self.reconnect_ms = reconnect_ms
        self.persist_s = persist_s
        self._base_offset_ms: float | None = None
        self._high_since: float | None = None
        self.last_lag_ms: int = 0
        self.dropped: int = 0

    def reset(self) -> None:
        self._base_offset_ms = None
        self._high_since = None
        self.last_lag_ms = 0

    def observe(self, event_ms: int, recv_ms: int) -> tuple[bool, bool]:
        if event_ms <= 0:
            return False, False
        raw = float(recv_ms - event_ms)
        if self._base_offset_ms is None or raw < self._base_offset_ms:
            self._base_offset_ms = raw
        else:
            self._base_offset_ms += min(1.0, (raw - self._base_offset_ms) * 0.0005)
        lag = max(0, int(round(raw - self._base_offset_ms)))
        self.last_lag_ms = lag
        now_m = time.monotonic()
        if lag >= self.reconnect_ms:
            if self._high_since is None:
                self._high_since = now_m
            elif now_m - self._high_since >= self.persist_s:
                self.dropped += 1
                return True, True
        else:
            self._high_since = None
        if lag >= self.drop_ms:
            self.dropped += 1
            return True, False
        return False, False


async def _ws_open(
    url: str,
    headers: dict[str, str] | None = None,
    *,
    client_ping: bool = True,
) -> Any:
    try:
        from websockets.asyncio.client import connect as ws_connect
        has_native_proxy = True
    except ImportError:
        import websockets
        ws_connect = websockets.connect
        has_native_proxy = False

    kwargs: dict[str, Any] = {
        "open_timeout": 12,
        "close_timeout": 2,
        "ping_interval": 20 if client_ping else None,
        "ping_timeout": 20 if client_ping else None,
        "max_size": 4 * 1024 * 1024,
    }
    if headers:
        sig = inspect.signature(ws_connect)
        if "additional_headers" in sig.parameters:
            kwargs["additional_headers"] = headers
        else:
            kwargs["extra_headers"] = headers

    parsed = urllib.parse.urlsplit(url)
    host = parsed.hostname or ""
    port = parsed.port or (443 if parsed.scheme == "wss" else 80)
    proxy_url = _detect_proxy_url(host)

    if proxy_url and not has_native_proxy and proxy_url.lower().startswith("http"):
        sock: socket.socket | None = None
        try:
            loop = asyncio.get_running_loop()
            sock = await loop.run_in_executor(None, _open_http_proxy_tunnel_sync, host, port, proxy_url, 10.0)
            with contextlib.suppress(Exception):
                sock.setsockopt(socket.IPPROTO_TCP, socket.TCP_NODELAY, 1)
            ws = await ws_connect(url, sock=sock, server_hostname=host, **kwargs)
            _set_tcp_nodelay(ws)
            return ws
        except Exception as exc:
            if sock is not None:
                with contextlib.suppress(Exception):
                    sock.close()
            LOG.debug("代理隧道连接 %s 失败 (%s)，回退直连", host, exc)

    ws = await ws_connect(url, **kwargs)
    _set_tcp_nodelay(ws)
    return ws


@dataclass(frozen=True)
class OrderBook:
    market_id: str
    up_bids: tuple[tuple[float, float], ...]
    up_asks: tuple[tuple[float, float], ...]
    fetched_ms: int
    source: str = "ws"

    @property
    def best_up_bid(self) -> tuple[float, float] | None:
        return self.up_bids[0] if self.up_bids else None

    @property
    def best_up_ask(self) -> tuple[float, float] | None:
        return self.up_asks[0] if self.up_asks else None

    def mid_up(self) -> float | None:
        if not self.up_bids or not self.up_asks:
            return None
        return 0.5 * (self.up_bids[0][0] + self.up_asks[0][0])

    def side_mid(self, side: str) -> float | None:
        m = self.mid_up()
        if m is None:
            return None
        return m if side == "up" else round(1.0 - m, 6)

    def spread(self) -> float | None:
        if not self.up_bids or not self.up_asks:
            return None
        return round(self.up_asks[0][0] - self.up_bids[0][0], 4)

    def crossed(self) -> bool:
        if not self.up_bids or not self.up_asks:
            return False
        return self.up_bids[0][0] >= self.up_asks[0][0] - 1e-9

    def age_ms(self, now_ms: int) -> int:
        return max(0, now_ms - self.fetched_ms)

    def obi(self, levels: int = 3) -> float | None:
        b = sum(s for _, s in self.up_bids[:levels])
        a = sum(s for _, s in self.up_asks[:levels])
        tot = b + a
        return ((b - a) / tot) if tot > 1e-9 else None


def normalize_book(
    market_id: str,
    raw_bids: tuple[tuple[float, float], ...],
    raw_asks: tuple[tuple[float, float], ...],
    up_is_first: bool,
    now_ms: int,
    source: str,
) -> OrderBook:
    if up_is_first:
        return OrderBook(market_id, raw_bids, raw_asks, now_ms, source)
    up_bids = tuple(sorted(((round(1.0 - p, 4), s) for p, s in raw_asks), key=lambda x: x[0], reverse=True))
    up_asks = tuple(sorted(((round(1.0 - p, 4), s) for p, s in raw_bids), key=lambda x: x[0]))
    return OrderBook(market_id, up_bids, up_asks, now_ms, source)


class PredictOrderbookWS:
    """Predict.fun Orderbook + Wallet Event WS (`predictOrderbook/<id>` + `predictWalletEvents/<jwt>`)."""

    TOPIC_PREFIX = "predictOrderbook/"
    WALLET_TOPIC_PREFIX = "predictWalletEvents/"

    def __init__(
        self,
        ws_url: str,
        api_key: str,
        on_book: Callable[[str, tuple[tuple[float, float], ...] | None, tuple[tuple[float, float], ...] | None, int], None],
        on_wallet_event: Callable[[dict[str, Any], int], None] | None = None,
    ):
        self.ws_url = ws_url
        self.api_key = api_key
        self.on_book = on_book
        self.on_wallet_event = on_wallet_event
        self.wanted: set[str] = set()
        self.subscribed: set[str] = set()
        self.versions: dict[str, int] = {}
        self.wallet_jwt: str = ""
        self._subscribed_wallet_jwt: str = ""
        self._wallet_refused_until: float = 0.0
        self._pending_req: dict[int, tuple[str, str]] = {}
        self._refused_until: dict[str, float] = {}
        self.wake = asyncio.Event()
        self.connected = False
        self.msg_count = 0
        self.wallet_msg_count = 0
        self.req_id = 0

    def set_wanted(self, market_ids: set[str]) -> None:
        if market_ids != self.wanted:
            self.wanted = set(market_ids)
            self.wake.set()

    def set_wallet_jwt(self, jwt: str) -> None:
        tok = (jwt or "").strip()
        if tok != self.wallet_jwt:
            self.wallet_jwt = tok
            self._wallet_refused_until = 0.0
            self.wake.set()

    def handle_response(self, msg: dict[str, Any]) -> None:
        """Handle Predict WS type='R' subscribe/unsubscribe ACKs (huice PredictStream.answered)."""
        try:
            rid = int(msg.get("requestId"))  # type: ignore[arg-type]
        except (TypeError, ValueError):
            return
        method, target = self._pending_req.pop(rid, ("", ""))
        if not target:
            return
        err = msg.get("error")
        if msg.get("success") is False or (msg.get("success") is None and err):
            if method == "subscribe":
                self.subscribed.discard(target)
                self._refused_until[target] = time.monotonic() + 5.0
                self.wake.set()
                LOG.warning("Predict WS %s %s 被拒绝: %s", method, self.TOPIC_PREFIX + target, err)
            elif method == "subscribe_wallet":
                if self._subscribed_wallet_jwt == target:
                    self._subscribed_wallet_jwt = ""
                self._wallet_refused_until = time.monotonic() + 5.0
                self.wake.set()
                LOG.warning("Predict WS subscribe predictWalletEvents/<jwt> 被拒绝: %s", err)
            else:
                lbl = "predictWalletEvents/<jwt>" if method == "unsubscribe_wallet" else (self.TOPIC_PREFIX + target)
                LOG.warning("Predict WS %s %s 被拒绝: %s", method, lbl, err)
        elif method == "subscribe":
            self._refused_until.pop(target, None)
        elif method == "subscribe_wallet":
            self._wallet_refused_until = 0.0

    async def run(self, stopping: asyncio.Event) -> None:
        backoff = 2.0
        headers = {"x-api-key": self.api_key} if self.api_key else {}
        while not stopping.is_set():
            try:
                ws = await _ws_open(self.ws_url, headers=headers)
            except asyncio.CancelledError:
                raise
            except Exception as exc:
                self.connected = False
                LOG.warning("Predict WS 连接失败: %s (%.0fs 后重试)", exc, backoff)
                with contextlib.suppress(asyncio.TimeoutError):
                    await asyncio.wait_for(stopping.wait(), backoff)
                backoff = min(backoff * 2, 30.0)
                continue

            self.connected = True
            self.subscribed.clear()
            self.versions.clear()
            self._subscribed_wallet_jwt = ""
            self._wallet_refused_until = 0.0
            self._pending_req.clear()
            self._refused_until.clear()
            self.wake.set()
            started = time.monotonic()
            LOG.info("Predict Orderbook WS 已连接")

            async def _sync_loop() -> None:
                while not stopping.is_set():
                    self.wake.clear()
                    now_m = time.monotonic()
                    next_retry_s = 15.0
                    # Sync wallet lifecycle events stream (`predictWalletEvents/<jwt>`) on same WS connection
                    if self.on_wallet_event is not None:
                        if self._subscribed_wallet_jwt and self._subscribed_wallet_jwt != self.wallet_jwt:
                            old_jwt = self._subscribed_wallet_jwt
                            self.req_id += 1
                            self._pending_req[self.req_id] = ("unsubscribe_wallet", old_jwt)
                            await asyncio.wait_for(
                                ws.send(json.dumps({
                                    "method": "unsubscribe",
                                    "requestId": self.req_id,
                                    "params": [self.WALLET_TOPIC_PREFIX + old_jwt],
                                })),
                                timeout=10.0,
                            )
                            self._subscribed_wallet_jwt = ""
                        if self.wallet_jwt and self._subscribed_wallet_jwt != self.wallet_jwt:
                            if now_m < self._wallet_refused_until:
                                next_retry_s = min(next_retry_s, max(0.5, self._wallet_refused_until - now_m))
                            else:
                                cur_jwt = self.wallet_jwt
                                self.req_id += 1
                                self._pending_req[self.req_id] = ("subscribe_wallet", cur_jwt)
                                await asyncio.wait_for(
                                    ws.send(json.dumps({
                                        "method": "subscribe",
                                        "requestId": self.req_id,
                                        "params": [self.WALLET_TOPIC_PREFIX + cur_jwt],
                                    })),
                                    timeout=10.0,
                                )
                                self._subscribed_wallet_jwt = cur_jwt
                    for mid in list(self.wanted - self.subscribed):
                        until = self._refused_until.get(mid, 0.0)
                        if now_m < until:
                            next_retry_s = min(next_retry_s, max(0.5, until - now_m))
                            continue
                        self.req_id += 1
                        self._pending_req[self.req_id] = ("subscribe", mid)
                        await asyncio.wait_for(
                            ws.send(json.dumps({
                                "method": "subscribe",
                                "requestId": self.req_id,
                                "params": [self.TOPIC_PREFIX + mid],
                            })),
                            timeout=10.0,
                        )
                        self.subscribed.add(mid)
                    for mid in list(self.subscribed - self.wanted):
                        self.req_id += 1
                        self._pending_req[self.req_id] = ("unsubscribe", mid)
                        await asyncio.wait_for(
                            ws.send(json.dumps({
                                "method": "unsubscribe",
                                "requestId": self.req_id,
                                "params": [self.TOPIC_PREFIX + mid],
                            })),
                            timeout=10.0,
                        )
                        self.subscribed.discard(mid)
                        self.versions.pop(mid, None)
                        self._refused_until.pop(mid, None)
                    with contextlib.suppress(asyncio.TimeoutError):
                        await asyncio.wait_for(self.wake.wait(), timeout=next_retry_s)

            hb_tasks: set[asyncio.Task[Any]] = set()

            async def _send_hb(payload: str) -> None:
                with contextlib.suppress(Exception):
                    await asyncio.wait_for(ws.send(payload), timeout=10.0)

            async def _read_loop() -> None:
                while not stopping.is_set():
                    raw = await asyncio.wait_for(ws.recv(), timeout=45.0)
                    msg = json.loads(raw)
                    if not isinstance(msg, dict):
                        continue
                    mtype = msg.get("type")
                    if mtype == "R":
                        self.handle_response(msg)
                        continue
                    if mtype != "M":
                        continue
                    topic = str(msg.get("topic") or "")
                    if topic == "heartbeat":
                        t_hb = asyncio.create_task(_send_hb(json.dumps({"method": "heartbeat", "data": msg.get("data")})))
                        hb_tasks.add(t_hb)
                        t_hb.add_done_callback(hb_tasks.discard)
                    elif topic == "system":
                        data = msg.get("data")
                        if isinstance(data, dict) and str(data.get("event") or "").lower() == "reconnect":
                            raise RuntimeError(f"Predict WS 收到官方重连预告(going away): {data}")
                    elif topic.startswith(self.WALLET_TOPIC_PREFIX):
                        data = msg.get("data")
                        if isinstance(data, dict) and self.on_wallet_event is not None:
                            self.wallet_msg_count += 1
                            self.on_wallet_event(data, int(time.time() * 1000))
                    elif topic.startswith(self.TOPIC_PREFIX):
                        mid = topic[len(self.TOPIC_PREFIX):]
                        data = msg.get("data")
                        if not isinstance(data, dict):
                            continue
                        ver = data.get("version")
                        if isinstance(ver, (int, float)) and not isinstance(ver, bool):
                            if int(ver) < self.versions.get(mid, -1):
                                continue
                            self.versions[mid] = int(ver)
                        bids = parse_levels(data.get("bids"), True) if isinstance(data.get("bids"), list) else None
                        asks = parse_levels(data.get("asks"), False) if isinstance(data.get("asks"), list) else None
                        if bids is not None or asks is not None:
                            self.msg_count += 1
                            self.on_book(mid, bids, asks, int(time.time() * 1000))
                            if (self.msg_count & 7) == 0:
                                await asyncio.sleep(0)

            sync_task = asyncio.create_task(_sync_loop())
            read_task = asyncio.create_task(_read_loop())
            stop_task = asyncio.create_task(stopping.wait())
            graceful_roll = False
            try:
                done, pending = await asyncio.wait(
                    {sync_task, read_task, stop_task}, return_when=asyncio.FIRST_COMPLETED
                )
                for t in pending:
                    t.cancel()
                await asyncio.gather(*pending, return_exceptions=True)
                for t in done:
                    if t is not stop_task and not t.cancelled() and t.exception():
                        exc_s = str(t.exception()).lower()
                        if "1001" in exc_s or "going away" in exc_s or "draining" in exc_s:
                            graceful_roll = True
                        LOG.warning("Predict WS 断开: %s", t.exception())
            finally:
                for t in (sync_task, read_task, stop_task, *list(hb_tasks)):
                    if not t.done():
                        t.cancel()
                await asyncio.gather(sync_task, read_task, stop_task, *list(hb_tasks), return_exceptions=True)
                hb_tasks.clear()
                self.connected = False
                with contextlib.suppress(Exception):
                    await asyncio.wait_for(ws.close(), 1.5)
            up_s = time.monotonic() - started
            if graceful_roll or up_s >= 60.0:
                wait_now = 0.2
                backoff = 2.0
            else:
                wait_now = backoff
                backoff = min(backoff * 2, 30.0)
            if not stopping.is_set():
                with contextlib.suppress(asyncio.TimeoutError):
                    await asyncio.wait_for(stopping.wait(), wait_now)


@dataclass(frozen=True)
class SpotTick:
    symbol: str
    bid: float
    ask: float
    mid: float
    recv_ms: int
    bid_qty: float = 0.0
    ask_qty: float = 0.0
    exch_ms: int = 0

    @property
    def microprice(self) -> float:
        tot = self.bid_qty + self.ask_qty
        if tot <= 1e-12:
            return self.mid
        return (self.bid * self.ask_qty + self.ask * self.bid_qty) / tot


@dataclass(frozen=True)
class DepthMetrics:
    ts_ms: int
    obi_5: float
    obi_20: float
    bid_usd_5: float
    ask_usd_5: float
    bid_usd_20: float
    ask_usd_20: float
    ofi_5s: float | None
    ofi_15s: float | None
    ofi_1s: float | None = None


class DepthFlowTracker:
    """Exact L5/L20 weighted OBI + volume-shrunk Cont-Kukanov-Stoikov OFI (identical to `feeds_lab.py`)."""

    OFI_WEIGHTS: tuple[float, ...] = (1.0, 0.70, 0.50, 0.35, 0.25)

    def __init__(self, symbols: list[str], ofi_prior_usd: float = 50_000.0):
        self.symbols = sorted({s.upper() for s in symbols})
        self.ofi_prior_usd = max(0.0, float(ofi_prior_usd))
        self._prev_top5: dict[str, tuple[list[tuple[float, float]], list[tuple[float, float]]]] = {}
        self._ofi_hist: dict[str, collections.deque[tuple[int, float, float]]] = {
            s: collections.deque(maxlen=400) for s in self.symbols
        }
        self.latest: dict[str, DepthMetrics] = {}

    @staticmethod
    def _parse_depth_side(raw: Any, limit: int = 20) -> list[tuple[float, float]]:
        out: list[tuple[float, float]] = []
        if not isinstance(raw, list):
            return out
        for row in raw[:limit]:
            if isinstance(row, (list, tuple)) and len(row) >= 2:
                with contextlib.suppress(ValueError, TypeError):
                    p, q = float(row[0]), float(row[1])
                    if p > 0.0 and q > 0.0:
                        out.append((p, q))
        return out

    def on_depth(self, symbol: str, raw_bids: Any, raw_asks: Any, ts_ms: int) -> DepthMetrics | None:
        sym = symbol.upper()
        bids = self._parse_depth_side(raw_bids, 20)
        asks = self._parse_depth_side(raw_asks, 20)
        if not bids or not asks:
            return None
        mid = 0.5 * (bids[0][0] + asks[0][0])
        if mid <= 0.0:
            return None

        wb5 = wa5 = wb20 = wa20 = 0.0
        b_usd5 = a_usd5 = b_usd20 = a_usd20 = 0.0
        for i, (p, q) in enumerate(bids):
            usd = p * q
            w = 1.0 / (1.0 + 0.30 * i)
            wb20 += w * usd
            b_usd20 += usd
            if i < 5:
                wb5 += w * usd
                b_usd5 += usd
        for i, (p, q) in enumerate(asks):
            usd = p * q
            w = 1.0 / (1.0 + 0.30 * i)
            wa20 += w * usd
            a_usd20 += usd
            if i < 5:
                wa5 += w * usd
                a_usd5 += usd

        obi_5 = (wb5 - wa5) / (wb5 + wa5) if (wb5 + wa5) > 1e-9 else 0.0
        obi_20 = (wb20 - wa20) / (wb20 + wa20) if (wb20 + wa20) > 1e-9 else 0.0

        top_b = bids[:5]
        top_a = asks[:5]
        prev = self._prev_top5.get(sym)
        if prev is not None:
            pb_list, pa_list = prev
            net_ofi = abs_ofi = 0.0
            n_lv = min(len(top_b), len(top_a), len(pb_list), len(pa_list), len(self.OFI_WEIGHTS))
            for i in range(n_lv):
                w = self.OFI_WEIGHTS[i]
                bp, bq = top_b[i]
                pbp, pbq = pb_list[i]
                ap, aq = top_a[i]
                pap, paq = pa_list[i]

                if bp > pbp:
                    db = bq
                elif bp < pbp:
                    db = -pbq
                else:
                    db = bq - pbq

                if ap < pap:
                    da = aq
                elif ap > pap:
                    da = -paq
                else:
                    da = aq - paq

                net_ofi += w * mid * (db - da)
                abs_ofi += w * mid * (abs(db) + abs(da))
            if abs_ofi > 1e-6:
                q_hist = self._ofi_hist.setdefault(sym, collections.deque(maxlen=400))
                q_hist.append((ts_ms, net_ofi, abs_ofi))
                cut = ts_ms - 20_000
                while q_hist and q_hist[0][0] < cut:
                    q_hist.popleft()
        self._prev_top5[sym] = (top_b, top_a)

        ofi_1s = self._ofi_window(sym, ts_ms, 1_000)
        ofi_5s = self._ofi_window(sym, ts_ms, 5_000)
        ofi_15s = self._ofi_window(sym, ts_ms, 15_000)
        m = DepthMetrics(
            ts_ms=ts_ms,
            obi_5=max(-1.0, min(1.0, obi_5)),
            obi_20=max(-1.0, min(1.0, obi_20)),
            bid_usd_5=b_usd5,
            ask_usd_5=a_usd5,
            bid_usd_20=b_usd20,
            ask_usd_20=a_usd20,
            ofi_5s=ofi_5s,
            ofi_15s=ofi_15s,
            ofi_1s=ofi_1s,
        )
        self.latest[sym] = m
        return m

    def _ofi_window(self, sym: str, now_ms: int, window_ms: int) -> float | None:
        q = self._ofi_hist.get(sym)
        if not q:
            return None
        cut = now_ms - window_ms
        net = tot = 0.0
        for ts, d_net, d_abs in q:
            if ts >= cut:
                net += d_net
                tot += d_abs
        if tot <= 1e-6:
            return None
        prior = self.ofi_prior_usd * (window_ms / 5_000.0)
        return max(-1.0, min(1.0, net / (tot + prior)))

    def get(self, symbol: str, now_ms: int, max_age_ms: int = 5_000) -> DepthMetrics | None:
        m = self.latest.get(symbol.upper())
        if m is None or now_ms - m.ts_ms > max_age_ms:
            return None
        return m


class HighFreqVolTracker:
    """Exact 10-second Parkinson+CC realized annualized volatility from Binance Spot mid."""

    def __init__(self, bucket_ms: int = 10_000, max_buckets: int = 150):
        self.bucket_ms = bucket_ms
        self._series: dict[str, collections.deque[list[float]]] = {}
        self._lock = threading.Lock()
        self._max_buckets = max_buckets

    def record(self, symbol: str, ts_ms: int, mid: float) -> None:
        if mid <= 0.0:
            return
        sym = symbol.upper()
        bkt = float(ts_ms // self.bucket_ms)
        with self._lock:
            q = self._series.setdefault(sym, collections.deque(maxlen=self._max_buckets))
            if q and q[-1][0] == bkt:
                bar = q[-1]
                if mid > bar[1]:
                    bar[1] = mid
                if mid < bar[2]:
                    bar[2] = mid
                bar[3] = mid
            elif not q or bkt > q[-1][0]:
                q.append([bkt, mid, mid, mid])

    def sigma_annualized(self, symbol: str, min_returns: int = 12) -> float | None:
        sym = symbol.upper()
        with self._lock:
            q = self._series.get(sym)
            if not q or len(q) < min_returns + 1:
                return None
            items = [tuple(bar) for bar in q]
        bar_vars: list[float] = []
        park_denom = 4.0 * math.log(2.0)
        for prev, cur in zip(items, items[1:]):
            gap = int(cur[0] - prev[0])
            c0, hi, lo, c1 = prev[3], cur[1], cur[2], cur[3]
            if 1 <= gap <= 6 and c0 > 0.0 and c1 > 0.0 and hi >= lo > 0.0:
                cc_var = (math.log(c1 / c0) ** 2) / gap
                pk_var = (math.log(hi / lo) ** 2) / park_denom
                bar_vars.append(0.55 * cc_var + 0.45 * max(cc_var, pk_var))
        if len(bar_vars) < min_returns:
            return None
        ppy = YEAR_SECONDS / (self.bucket_ms / 1000.0)
        long_sl = bar_vars[-90:]
        short_sl = bar_vars[-30:]
        var_long = sum(long_sl) / len(long_sl) * ppy
        var_short = sum(short_sl) / len(short_sl) * ppy
        sig = math.sqrt(max(0.60 * var_long + 0.40 * var_short, 0.0))
        return max(0.10, min(3.50, sig)) if sig > 0.0 else None


class BinanceSpotFeed:
    """Streams Binance Spot `@bookTicker` (isolated) + `@depth20@100ms`/`@aggTrade` + REST klines."""

    def __init__(
        self,
        symbols: list[str],
        on_spot_tick: Callable[[str, float, int], None] | None = None,
        on_depth_tick: Callable[[str, DepthMetrics, int], None] | None = None,
    ):
        self.symbols = sorted({s.upper() for s in symbols})
        self.on_spot_tick = on_spot_tick
        self.on_depth_tick = on_depth_tick
        self.ticks: dict[str, SpotTick] = {}
        self._mom_hist: dict[str, collections.deque[tuple[int, float]]] = {
            s: collections.deque(maxlen=400) for s in self.symbols
        }
        self._mom_lock = threading.Lock()
        self.depth = DepthFlowTracker(self.symbols, ofi_prior_usd=50_000.0)
        self.hf_vol = HighFreqVolTracker(bucket_ms=10_000)
        self.connected = False
        self.flow_connected = False
        self.last_error = ""
        self.depth_msgs = 0
        self.bbo_msgs = 0
        self.lag_mon = _EventLagMonitor(drop_ms=2_000, reconnect_ms=4_000, persist_s=3.0)
        self._fresh_trade: dict[str, tuple[float, int]] = {}
        self._pool = ThreadPoolExecutor(max_workers=3, thread_name_prefix="v5e-binance-http")
        self._tls = threading.local()
        self._sessions_lock = threading.Lock()
        self._sessions: list[Any] = []

    def _record_mom(self, sym: str, ts_ms: int, mid: float) -> None:
        cut = ts_ms - 35_000
        with self._mom_lock:
            mq = self._mom_hist.setdefault(sym, collections.deque(maxlen=400))
            if not mq or ts_ms - mq[-1][0] >= 100:
                mq.append((ts_ms, mid))
            else:
                mq[-1] = (ts_ms, mid)
            while len(mq) > 2 and mq[0][0] < cut:
                mq.popleft()

    def momentum_bps(self, symbol: str, now_ms: int, window_ms: int = 10_000, min_span_ms: int = 3_000) -> float | None:
        sym = symbol.upper()
        tk = self.ticks.get(sym)
        if tk is None or tk.mid <= 0.0:
            return None
        with self._mom_lock:
            mq = self._mom_hist.get(sym)
            if not mq or now_ms - mq[0][0] < min_span_ms:
                return None
            items = list(mq)
        target = now_ms - window_ms
        ref = items[0][1]
        for ts, px in items:
            if ts <= target:
                ref = px
            else:
                break
        if ref <= 0.0:
            return None
        return math.log(tk.mid / ref) * 10_000.0

    def _get_json_sync(self, path: str, params: dict[str, Any], timeout: float = 8.0) -> Any:
        qs = urllib.parse.urlencode(params)
        headers = {"User-Agent": "predict-v5e-live/1.0"}
        sess = getattr(self._tls, "session", None)
        if sess is None and _requests is not None:
            sess = _requests.Session()
            adapter = _HTTPAdapter(pool_connections=4, pool_maxsize=4, max_retries=0)
            sess.mount("https://", adapter)
            self._tls.session = sess
            with self._sessions_lock:
                self._sessions.append(sess)
        last_err: Exception | None = None
        for host in BINANCE_REST_HOSTS:
            url = f"{host}{path}?{qs}" if qs else f"{host}{path}"
            try:
                if sess is not None:
                    r = sess.get(url, headers=headers, timeout=timeout)
                    if r.status_code >= 400:
                        raise RuntimeError(f"HTTP {r.status_code}")
                    return r.json()
                req = urllib.request.Request(url, headers=headers)
                with urllib.request.urlopen(req, timeout=timeout) as r:
                    return json.loads(r.read().decode("utf-8"))
            except Exception as exc:
                last_err = exc
        raise RuntimeError(f"Binance REST 全部失败 ({path}): {last_err}")

    async def klines(
        self, symbol: str, interval: str, limit: int = 260,
        start_ms: int | None = None, end_ms: int | None = None,
    ) -> list[list]:
        params: dict[str, Any] = {"symbol": symbol.upper(), "interval": interval, "limit": limit}
        if start_ms is not None:
            params["startTime"] = int(start_ms)
        if end_ms is not None:
            params["endTime"] = int(end_ms)
        loop = asyncio.get_running_loop()
        rows = await loop.run_in_executor(self._pool, self._get_json_sync, "/api/v3/klines", params, 10.0)
        return rows if isinstance(rows, list) else []

    async def candle_close(self, symbol: str, open_ms: int) -> float | None:
        rows = await self.klines(symbol, "1m", limit=1, start_ms=open_ms, end_ms=open_ms + 59_999)
        for r in rows:
            if isinstance(r, list) and len(r) > 6 and int(r[0]) == open_ms and int(r[6]) == open_ms + 59_999:
                val = float(r[4])
                return val if val > 0.0 else None
        return None

    async def _run_bbo_ws(self, stopping: asyncio.Event) -> None:
        streams = "/".join(f"{s.lower()}@bookTicker" for s in self.symbols)
        backoff = 2.0
        host_idx = 0
        while not stopping.is_set():
            url = f"{BINANCE_SPOT_WS_HOSTS[host_idx % len(BINANCE_SPOT_WS_HOSTS)]}/stream?streams={streams}"
            host_idx += 1
            try:
                ws = await _ws_open(url, client_ping=False)
            except asyncio.CancelledError:
                raise
            except Exception as exc:
                self.connected = False
                self.last_error = f"{type(exc).__name__}: {exc}"
                LOG.warning("Binance 现货 BBO WS 连接失败: %s (%.0fs 后重试)", exc, backoff)
                with contextlib.suppress(asyncio.TimeoutError):
                    await asyncio.wait_for(stopping.wait(), backoff)
                backoff = min(backoff * 2, 30.0)
                continue

            self.connected = True
            self.last_error = ""
            started = time.monotonic()
            n_msgs = 0
            drift_since: dict[str, float] = {}
            LOG.info("Binance 现货 BBO WS 已连接 (%s)", ",".join(self.symbols))
            try:
                while not stopping.is_set():
                    raw = await asyncio.wait_for(ws.recv(), timeout=25.0)
                    n_msgs += 1
                    msg = json.loads(raw)
                    if not isinstance(msg, dict):
                        continue
                    data = msg.get("data")
                    if not isinstance(data, dict):
                        continue
                    sym = str(data.get("s") or "").upper()
                    if not sym:
                        continue
                    bid = float(data.get("b") or 0.0)
                    ask = float(data.get("a") or 0.0)
                    if bid > 0.0 and ask > 0.0:
                        now_ms = int(time.time() * 1000)
                        mid = 0.5 * (bid + ask)
                        ft = self._fresh_trade.get(sym)
                        if ft is not None and now_ms - ft[1] <= 3_000 and ft[0] > 0.0:
                            if abs(mid - ft[0]) / ft[0] >= 5e-4:
                                since = drift_since.get(sym)
                                if since is None:
                                    drift_since[sym] = time.monotonic()
                                elif time.monotonic() - since >= 4.0:
                                    raise RuntimeError(
                                        f"现货 BBO 滞后偏离最新成交价 >=5bp 达4s ({sym}: bbo={mid:.2f} vs trade={ft[0]:.2f})"
                                    )
                            else:
                                drift_since.pop(sym, None)
                        ex_ms = int(data.get("E") or data.get("T") or 0)
                        tk = SpotTick(
                            sym, bid, ask, mid, now_ms,
                            float(data.get("B") or 0.0), float(data.get("A") or 0.0),
                            ex_ms,
                        )
                        self.ticks[sym] = tk
                        self.bbo_msgs += 1
                        self._record_mom(sym, now_ms, mid)
                        self.hf_vol.record(sym, now_ms, mid)
                        if self.on_spot_tick is not None:
                            self.on_spot_tick(sym, mid, now_ms)
                    if (n_msgs & 7) == 0:
                        await asyncio.sleep(0)
            except asyncio.CancelledError:
                raise
            except Exception as exc:
                LOG.warning("Binance 现货 BBO WS 断开: %s", exc)
            finally:
                self.connected = False
                with contextlib.suppress(Exception):
                    await asyncio.wait_for(ws.close(), 1.5)
            backoff = 2.0 if time.monotonic() - started >= 60 else min(backoff * 2, 30.0)
            if not stopping.is_set():
                with contextlib.suppress(asyncio.TimeoutError):
                    await asyncio.wait_for(stopping.wait(), backoff)

    async def _run_flow_ws(self, stopping: asyncio.Event) -> None:
        parts: list[str] = []
        for s in self.symbols:
            sl = s.lower()
            parts.extend((f"{sl}@depth20@100ms", f"{sl}@aggTrade"))
        streams = "/".join(parts)
        backoff = 2.0
        host_idx = 0
        while not stopping.is_set():
            url = f"{BINANCE_SPOT_WS_HOSTS[host_idx % len(BINANCE_SPOT_WS_HOSTS)]}/stream?streams={streams}"
            host_idx += 1
            try:
                ws = await _ws_open(url, client_ping=False)
            except asyncio.CancelledError:
                raise
            except Exception as exc:
                self.flow_connected = False
                LOG.warning("Binance 现货深度 WS 连接失败: %s (%.0fs 后重试)", exc, backoff)
                with contextlib.suppress(asyncio.TimeoutError):
                    await asyncio.wait_for(stopping.wait(), backoff)
                backoff = min(backoff * 2, 30.0)
                continue

            self.flow_connected = True
            self.lag_mon.reset()
            started = time.monotonic()
            n_msgs = 0
            LOG.info("Binance 现货深度/监控 WS 已连接 (%s)", ",".join(self.symbols))
            try:
                while not stopping.is_set():
                    raw = await asyncio.wait_for(ws.recv(), timeout=30.0)
                    n_msgs += 1
                    msg = json.loads(raw)
                    if not isinstance(msg, dict):
                        continue
                    stream = str(msg.get("stream") or "")
                    data = msg.get("data")
                    if not isinstance(data, dict):
                        continue
                    sym = str(data.get("s") or stream.split("@")[0]).upper()
                    if not sym:
                        continue
                    now_ms = int(time.time() * 1000)
                    ev_ms = int(data.get("E") or 0)
                    if ev_ms > 0:
                        stale, need_reconn = self.lag_mon.observe(ev_ms, now_ms)
                        if need_reconn:
                            raise RuntimeError(f"现货流积压延迟 {self.lag_mon.last_lag_ms}ms > 4s，重连")
                        if stale:
                            continue
                    if "@depth" in stream:
                        rb = data.get("bids") if isinstance(data.get("bids"), list) else data.get("b")
                        ra = data.get("asks") if isinstance(data.get("asks"), list) else data.get("a")
                        dm = self.depth.on_depth(sym, rb, ra, now_ms)
                        if dm is not None:
                            self.depth_msgs += 1
                            if self.on_depth_tick is not None:
                                self.on_depth_tick(sym, dm, now_ms)
                    elif stream.endswith("@aggTrade"):
                        t_px = float(data.get("p") or 0.0)
                        if t_px > 0.0:
                            self._fresh_trade[sym] = (t_px, now_ms)
                    if (n_msgs & 7) == 0:
                        await asyncio.sleep(0)
            except asyncio.CancelledError:
                raise
            except Exception as exc:
                LOG.warning("Binance 现货深度 WS 断开: %s", exc)
            finally:
                self.flow_connected = False
                with contextlib.suppress(Exception):
                    await asyncio.wait_for(ws.close(), 1.5)
            backoff = 2.0 if time.monotonic() - started >= 60 else min(backoff * 2, 30.0)
            if not stopping.is_set():
                with contextlib.suppress(asyncio.TimeoutError):
                    await asyncio.wait_for(stopping.wait(), backoff)

    async def run_ws(self, stopping: asyncio.Event) -> None:
        if not self.symbols:
            return
        await asyncio.gather(
            self._run_bbo_ws(stopping),
            self._run_flow_ws(stopping),
        )

    def close(self) -> None:
        self._pool.shutdown(wait=False)
        with self._sessions_lock:
            for s in self._sessions:
                with contextlib.suppress(Exception):
                    s.close()
            self._sessions.clear()


class BinancePerpFeed:
    """Binance USDS-M Perp WS with DEDICATED isolated `@bookTicker` socket + separate `@depth20@100ms` socket.

    Fixes the Stage 4 shared-socket lag issue during liquidation bursts so `perp_lead_bps` stays razor-sharp!
    """

    def __init__(
        self,
        symbols: list[str],
        basis_ema_ms: float = 30_000.0,
        on_perp_tick: Callable[[str, float, int], None] | None = None,
        on_depth_tick: Callable[[str, DepthMetrics, int], None] | None = None,
    ):
        self.symbols = sorted({s.upper() for s in symbols})
        self.basis_ema_ms = basis_ema_ms
        self.on_perp_tick = on_perp_tick
        self.on_depth_tick = on_depth_tick
        self.ticks: dict[str, SpotTick] = {}
        self._spot_ref: dict[str, tuple[float, int]] = {}
        self._basis_ema: dict[str, tuple[float, int]] = {}
        self.depth = DepthFlowTracker(self.symbols, ofi_prior_usd=100_000.0)
        self.bbo_connected = False
        self.depth_connected = False
        self.bbo_msgs = 0
        self.depth_msgs = 0
        self.bbo_lag_mon = _EventLagMonitor(drop_ms=1_500, reconnect_ms=3_500, persist_s=2.5)
        self.depth_lag_mon = _EventLagMonitor(drop_ms=2_000, reconnect_ms=4_000, persist_s=3.0)

    def _update_basis(self, sym: str, perp_px: float, spot_px: float, ts_ms: int) -> None:
        if perp_px <= 0.0 or spot_px <= 0.0:
            return
        cur = math.log(perp_px / spot_px)
        prev = self._basis_ema.get(sym)
        if prev is None:
            self._basis_ema[sym] = (cur, ts_ms)
            return
        dt_ms = max(0, ts_ms - prev[1])
        if dt_ms <= 0:
            return
        a = 1.0 - math.exp(-dt_ms / self.basis_ema_ms)
        self._basis_ema[sym] = ((1.0 - a) * prev[0] + a * cur, ts_ms)

    def update_spot_ref(self, symbol: str, spot_mid: float, ts_ms: int) -> None:
        sym = symbol.upper()
        if spot_mid <= 0.0:
            return
        self._spot_ref[sym] = (spot_mid, ts_ms)
        pt = self.ticks.get(sym)
        if pt is not None and abs(ts_ms - pt.recv_ms) <= 5_000:
            self._update_basis(sym, pt.microprice, spot_mid, ts_ms)

    def lead_bps(self, symbol: str, spot_mid: float, now_ms: int, max_age_ms: int = 3_000) -> float:
        sym = symbol.upper()
        pt = self.ticks.get(sym)
        ema = self._basis_ema.get(sym)
        if pt is None or ema is None or spot_mid <= 0.0 or pt.microprice <= 0.0:
            return 0.0
        if now_ms - pt.recv_ms > max_age_ms:
            return 0.0
        lead = math.log(pt.microprice / spot_mid) - ema[0]
        return max(-200.0, min(200.0, lead * 10_000.0))

    async def _run_bbo_ws(self, stopping: asyncio.Event) -> None:
        """Isolated lightweight Perp `@bookTicker` socket (NEVER blocked by `@depth20@100ms` bursts!)."""
        streams = "/".join(f"{s.lower()}@bookTicker" for s in self.symbols)
        endpoints: list[str] = []
        for h in BINANCE_PERP_WS_HOSTS:
            base = h.rstrip("/")
            endpoints.append(f"{base}/public/stream?streams={streams}")
            endpoints.append(f"{base}/stream?streams={streams}")
        backoff = 2.0
        idx = 0
        while not stopping.is_set():
            url = endpoints[idx % len(endpoints)]
            idx += 1
            try:
                ws = await _ws_open(url, client_ping=False)
            except asyncio.CancelledError:
                raise
            except Exception as exc:
                self.bbo_connected = False
                LOG.warning("Binance 永续 BBO WS 连接失败: %s (%.0fs 后重试)", exc, backoff)
                with contextlib.suppress(asyncio.TimeoutError):
                    await asyncio.wait_for(stopping.wait(), backoff)
                backoff = min(backoff * 2, 30.0)
                continue

            self.bbo_connected = True
            self.bbo_lag_mon.reset()
            started = time.monotonic()
            n_msgs = 0
            LOG.info("Binance 永续独立 BBO WS 已连接 (%s)", ",".join(self.symbols))
            try:
                while not stopping.is_set():
                    raw = await asyncio.wait_for(ws.recv(), timeout=25.0)
                    n_msgs += 1
                    msg = json.loads(raw)
                    if not isinstance(msg, dict):
                        continue
                    data = msg.get("data") if isinstance(msg.get("data"), dict) else msg
                    if not isinstance(data, dict):
                        continue
                    sym = str(data.get("s") or "").upper()
                    if not sym:
                        continue
                    now_ms = int(time.time() * 1000)
                    ev_ms = int(data.get("E") or 0)
                    if ev_ms > 0:
                        stale, need_reconn = self.bbo_lag_mon.observe(ev_ms, now_ms)
                        if need_reconn:
                            raise RuntimeError(f"永续 BBO 积压延迟 {self.bbo_lag_mon.last_lag_ms}ms，强制重连")
                        if stale:
                            continue
                    bid = float(data.get("b") or 0.0)
                    ask = float(data.get("a") or 0.0)
                    if bid > 0.0 and ask > 0.0:
                        ex_ms = int(data.get("E") or data.get("T") or 0)
                        tk = SpotTick(
                            sym, bid, ask, 0.5 * (bid + ask), now_ms,
                            float(data.get("B") or 0.0), float(data.get("A") or 0.0),
                            ex_ms,
                        )
                        self.ticks[sym] = tk
                        self.bbo_msgs += 1
                        sref = self._spot_ref.get(sym)
                        if sref is not None and abs(now_ms - sref[1]) <= 5_000:
                            self._update_basis(sym, tk.microprice, sref[0], now_ms)
                        if self.on_perp_tick is not None:
                            self.on_perp_tick(sym, tk.microprice, now_ms)
                    if (n_msgs & 7) == 0:
                        await asyncio.sleep(0)
            except asyncio.CancelledError:
                raise
            except Exception as exc:
                LOG.warning("Binance 永续 BBO WS 断开: %s", exc)
            finally:
                self.bbo_connected = False
                with contextlib.suppress(Exception):
                    await asyncio.wait_for(ws.close(), 1.5)
            backoff = 2.0 if time.monotonic() - started >= 60 else min(backoff * 2, 30.0)
            if not stopping.is_set():
                with contextlib.suppress(asyncio.TimeoutError):
                    await asyncio.wait_for(stopping.wait(), backoff)

    async def _run_depth_ws(self, stopping: asyncio.Event) -> None:
        """Separate `@depth20@100ms` socket for Perp L5 OBI & OFI."""
        streams = "/".join(f"{s.lower()}@depth20@100ms" for s in self.symbols)
        endpoints: list[str] = []
        for h in BINANCE_PERP_WS_HOSTS:
            base = h.rstrip("/")
            endpoints.append(f"{base}/public/stream?streams={streams}")
            endpoints.append(f"{base}/stream?streams={streams}")
        backoff = 2.0
        idx = 0
        while not stopping.is_set():
            url = endpoints[idx % len(endpoints)]
            idx += 1
            try:
                ws = await _ws_open(url, client_ping=False)
            except asyncio.CancelledError:
                raise
            except Exception as exc:
                self.depth_connected = False
                LOG.warning("Binance 永续深度 WS 连接失败: %s (%.0fs 后重试)", exc, backoff)
                with contextlib.suppress(asyncio.TimeoutError):
                    await asyncio.wait_for(stopping.wait(), backoff)
                backoff = min(backoff * 2, 30.0)
                continue

            self.depth_connected = True
            self.depth_lag_mon.reset()
            started = time.monotonic()
            n_msgs = 0
            LOG.info("Binance 永续深度 WS 已连接 (depth20: %s)", ",".join(self.symbols))
            try:
                while not stopping.is_set():
                    raw = await asyncio.wait_for(ws.recv(), timeout=25.0)
                    n_msgs += 1
                    msg = json.loads(raw)
                    if not isinstance(msg, dict):
                        continue
                    stream = str(msg.get("stream") or "")
                    data = msg.get("data")
                    if not isinstance(data, dict):
                        continue
                    sym = str(data.get("s") or stream.split("@")[0]).upper()
                    if not sym:
                        continue
                    now_ms = int(time.time() * 1000)
                    ev_ms = int(data.get("E") or 0)
                    if ev_ms > 0:
                        stale, need_reconn = self.depth_lag_mon.observe(ev_ms, now_ms)
                        if need_reconn:
                            raise RuntimeError(f"永续深度流积压延迟 {self.depth_lag_mon.last_lag_ms}ms，强制重连")
                        if stale:
                            continue
                    rb = data.get("b") if isinstance(data.get("b"), list) else data.get("bids")
                    ra = data.get("a") if isinstance(data.get("a"), list) else data.get("asks")
                    dm = self.depth.on_depth(sym, rb, ra, now_ms)
                    if dm is not None:
                        self.depth_msgs += 1
                        if self.on_depth_tick is not None:
                            self.on_depth_tick(sym, dm, now_ms)
                    if (n_msgs & 7) == 0:
                        await asyncio.sleep(0)
            except asyncio.CancelledError:
                raise
            except Exception as exc:
                LOG.warning("Binance 永续深度 WS 断开: %s", exc)
            finally:
                self.depth_connected = False
                with contextlib.suppress(Exception):
                    await asyncio.wait_for(ws.close(), 1.5)
            backoff = 2.0 if time.monotonic() - started >= 60 else min(backoff * 2, 30.0)
            if not stopping.is_set():
                with contextlib.suppress(asyncio.TimeoutError):
                    await asyncio.wait_for(stopping.wait(), backoff)

    async def run_ws(self, stopping: asyncio.Event) -> None:
        if not self.symbols:
            return
        await asyncio.gather(
            self._run_bbo_ws(stopping),
            self._run_depth_ws(stopping),
        )


_DERIBIT_MONTHS: dict[str, int] = {
    "JAN": 1, "FEB": 2, "MAR": 3, "APR": 4, "MAY": 5, "JUN": 6,
    "JUL": 7, "AUG": 8, "SEP": 9, "OCT": 10, "NOV": 11, "DEC": 12,
}
_DERIBIT_INST_RE = re.compile(r"^(BTC|ETH)-(\d{1,2})([A-Z]{3})(\d{2})-(\d+)-(C|P)$")


@dataclass(frozen=True)
class DeribitIvQuote:
    asset: str
    atm_iv: float
    dte_hours: float
    ts_ms: int


class DeribitIvFeed:
    """Exact 100ms Deribit ATM option IV WS + REST fallback (identical to `feeds_lab.py`)."""

    URL_TMPL = "https://www.deribit.com/api/v2/public/get_book_summary_by_currency?currency={ccy}&kind=option"
    WS_URL = "wss://www.deribit.com/ws/api/v2"

    def __init__(self) -> None:
        self.quotes: dict[str, DeribitIvQuote] = {}
        self.connected = False
        self.ws_connected = False
        self.last_error = ""
        self.poll_count = 0
        self.msg_count = 0
        self._lock = threading.Lock()
        self._active_insts: dict[str, dict[str, tuple[float, int]]] = {"BTC": {}, "ETH": {}}
        self._bracket_bounds: dict[str, tuple[float, float, int]] = {}
        self._inst_iv: dict[str, tuple[float, float, int]] = {}
        self._needs_refresh_ccy: set[str] = set()
        self._ws_last_hb_ms: int = 0
        self._pool = ThreadPoolExecutor(max_workers=2, thread_name_prefix="v5e-deribit")
        self._tls = threading.local()
        self._sessions_lock = threading.Lock()
        self._sessions: list[Any] = []

    @property
    def _needs_refresh(self) -> bool:
        return bool(self._needs_refresh_ccy)

    def _get_json_sync(self, ccy: str) -> Any:
        url = self.URL_TMPL.format(ccy=ccy.upper())
        headers = {"User-Agent": "predict-v5e-live/1.0"}
        sess = getattr(self._tls, "session", None)
        if sess is None and _requests is not None:
            sess = _requests.Session()
            adapter = _HTTPAdapter(pool_connections=2, pool_maxsize=2, max_retries=0)
            sess.mount("https://", adapter)
            self._tls.session = sess
            with self._sessions_lock:
                self._sessions.append(sess)
        if sess is not None:
            for attempt in range(2):
                try:
                    r = sess.get(url, headers=headers, timeout=8.0)
                    break
                except Exception as exc:
                    if attempt == 0 and _is_stale_keepalive_error(exc):
                        with contextlib.suppress(Exception):
                            sess.close()
                        with self._sessions_lock:
                            with contextlib.suppress(ValueError):
                                self._sessions.remove(sess)
                        sess = _requests.Session()
                        adapter = _HTTPAdapter(pool_connections=2, pool_maxsize=2, max_retries=0)
                        sess.mount("https://", adapter)
                        self._tls.session = sess
                        with self._sessions_lock:
                            self._sessions.append(sess)
                        continue
                    raise
            if r.status_code >= 400:
                raise RuntimeError(f"Deribit HTTP {r.status_code}")
            return r.json()
        req = urllib.request.Request(url, headers=headers)
        with urllib.request.urlopen(req, timeout=8.0) as r:
            return json.loads(r.read().decode("utf-8"))

    @staticmethod
    def _interpolate_atm_iv(strike_ivs: dict[float, list[float]], spot: float) -> float | None:
        if not strike_ivs or spot <= 0.0:
            return None
        pts = sorted((k, sum(vs) / len(vs)) for k, vs in strike_ivs.items() if vs)
        if not pts:
            return None
        if len(pts) == 1:
            return pts[0][1]
        lo = hi = None
        for k, iv in pts:
            if k <= spot:
                lo = (k, iv)
            if k >= spot and hi is None:
                hi = (k, iv)
        if lo is not None and hi is not None:
            if abs(hi[0] - lo[0]) < 1e-9:
                return lo[1]
            w = (spot - lo[0]) / (hi[0] - lo[0])
            return (1.0 - w) * lo[1] + w * hi[1]
        return min(pts, key=lambda kv: abs(kv[0] - spot))[1]

    @classmethod
    def select_nearest_atm_bracket(
        cls, ccy: str, rows: Any, now_utc: dt.datetime, now_ms: int
    ) -> tuple[DeribitIvQuote, dict[str, tuple[float, int]], dict[str, tuple[float, float, int]]] | None:
        if not isinstance(rows, list):
            return None
        by_exp: dict[int, list[tuple[str, float, float, float]]] = {}
        for x in rows:
            if not isinstance(x, dict):
                continue
            name = str(x.get("instrument_name") or "")
            m = _DERIBIT_INST_RE.match(name)
            if not m or m.group(1) != ccy.upper():
                continue
            iv_raw = x.get("mark_iv")
            u_raw = x.get("underlying_price")
            if not iv_raw or not u_raw:
                continue
            with contextlib.suppress(ValueError, TypeError):
                iv = float(iv_raw) / 100.0
                u_px = float(u_raw)
                if not (0.05 <= iv <= 4.0) or u_px <= 0.0:
                    continue
                day = int(m.group(2))
                mon = _DERIBIT_MONTHS[m.group(3)]
                yr = 2000 + int(m.group(4))
                strike = float(m.group(5))
                exp = dt.datetime(yr, mon, day, 8, 0, 0, tzinfo=dt.timezone.utc)
                dte_h = (exp - now_utc).total_seconds() / 3600.0
                if dte_h < 1.0:
                    continue
                exp_ms = int(exp.timestamp() * 1000)
                by_exp.setdefault(exp_ms, []).append((name, strike, iv, u_px))
        if not by_exp:
            return None
        nearest_exp_ms = min(by_exp.keys())
        items = by_exp[nearest_exp_ms]
        u_avg = sum(t[3] for t in items) / len(items)
        unique_strikes = sorted({t[1] for t in items}, key=lambda k: abs(k - u_avg))[:3]
        keep_strikes = set(unique_strikes)
        selected_meta: dict[str, tuple[float, int]] = {}
        seed_iv: dict[str, tuple[float, float, int]] = {}
        strike_ivs: dict[float, list[float]] = {}
        for name, strike, iv, u_px in items:
            if strike in keep_strikes:
                selected_meta[name] = (strike, nearest_exp_ms)
                seed_iv[name] = (iv, u_px, now_ms)
                strike_ivs.setdefault(strike, []).append(iv)
        atm_iv = cls._interpolate_atm_iv(strike_ivs, u_avg)
        if atm_iv is None:
            return None
        dte_h = round(max(0.0, (nearest_exp_ms - now_ms) / 3_600_000.0), 2)
        quote = DeribitIvQuote(asset=ccy.upper(), atm_iv=atm_iv, dte_hours=dte_h, ts_ms=now_ms)
        return quote, selected_meta, seed_iv

    def on_ws_ticker(self, inst_name: str, mark_iv_pct: float, underlying_px: float, ts_ms: int) -> bool:
        iv = float(mark_iv_pct) / 100.0
        if not (0.05 <= iv <= 4.0) or underlying_px <= 0.0:
            return False
        ccy = inst_name.split("-", 1)[0].upper()
        if ccy not in ("BTC", "ETH"):
            return False
        with self._lock:
            active = self._active_insts.get(ccy)
            if not active or inst_name not in active:
                return False
            self._inst_iv[inst_name] = (iv, underlying_px, ts_ms)
            self._ws_last_hb_ms = max(self._ws_last_hb_ms, ts_ms)
            rec_max_age = 360_000 if (self.ws_connected and ts_ms - self._ws_last_hb_ms <= 60_000) else 120_000
            strike_ivs: dict[float, list[float]] = {}
            exp_ms = active[inst_name][1]
            for iname, (k, _) in active.items():
                rec = self._inst_iv.get(iname)
                if rec is not None and ts_ms - rec[2] <= rec_max_age:
                    strike_ivs.setdefault(k, []).append(rec[0])
            atm_iv = self._interpolate_atm_iv(strike_ivs, underlying_px)
            if atm_iv is not None:
                dte_h = round(max(0.0, (exp_ms - ts_ms) / 3_600_000.0), 2)
                self.quotes[ccy] = DeribitIvQuote(asset=ccy, atm_iv=atm_iv, dte_hours=dte_h, ts_ms=ts_ms)
                self.connected = True
            bounds = self._bracket_bounds.get(ccy)
            if bounds is not None:
                lo_k, hi_k, b_exp = bounds
                if underlying_px < lo_k or underlying_px > hi_k or (b_exp - ts_ms) < 3_780_000:
                    self._needs_refresh_ccy.add(ccy)
        self.msg_count += 1
        return True

    def _wanted_channels(self) -> set[str]:
        with self._lock:
            ch: set[str] = set()
            for active in self._active_insts.values():
                for iname in active:
                    ch.add(f"ticker.{iname}.100ms")
            return ch

    async def poll_once(self) -> int:
        loop = asyncio.get_running_loop()
        now_utc = dt.datetime.now(dt.timezone.utc)
        now_ms = int(time.time() * 1000)
        ok = 0
        for ccy in ("BTC", "ETH"):
            try:
                ans = await loop.run_in_executor(self._pool, self._get_json_sync, ccy)
                rows = ans.get("result") if isinstance(ans, dict) else None
                res = self.select_nearest_atm_bracket(ccy, rows, now_utc, now_ms)
                if res is not None:
                    q, sel_meta, seed_iv = res
                    with self._lock:
                        self.quotes[ccy] = q
                        self._active_insts[ccy] = sel_meta
                        strikes = [k for k, _ in sel_meta.values()]
                        exp_ms = next(iter(sel_meta.values()))[1]
                        self._bracket_bounds[ccy] = (min(strikes), max(strikes), exp_ms)
                        for iname, rec in seed_iv.items():
                            old = self._inst_iv.get(iname)
                            if old is None or rec[2] >= old[2]:
                                self._inst_iv[iname] = rec
                        keep_all = {n for d in self._active_insts.values() for n in d}
                        for dead in list(self._inst_iv.keys()):
                            if dead not in keep_all:
                                self._inst_iv.pop(dead, None)
                        self._needs_refresh_ccy.discard(ccy)
                    ok += 1
            except Exception as exc:
                self.last_error = f"{ccy}: {exc}"
                LOG.debug("Deribit %s IV 拉取失败: %s", ccy, exc)
        if ok > 0:
            self.connected = True
            self.last_error = ""
            self.poll_count += 1
        else:
            with self._lock:
                has_fresh = any(now_ms - q.ts_ms <= 120_000 for q in self.quotes.values())
            if not has_fresh and not self.ws_connected:
                self.connected = False
        return ok

    def get_iv(self, asset: str, now_ms: int, max_age_ms: int = 120_000) -> float | None:
        with self._lock:
            q = self.quotes.get(asset.upper())
            ws_alive = self.ws_connected and (now_ms - self._ws_last_hb_ms <= 60_000)
        if q is None:
            return None
        eff_max_age = max(max_age_ms, 360_000) if ws_alive else max_age_ms
        if now_ms - q.ts_ms > eff_max_age:
            return None
        return q.atm_iv

    async def run(self, stopping: asyncio.Event, interval_s: float = 300.0) -> None:
        backoff = 2.0
        req_id = 1
        last_refresh = time.monotonic() if self.poll_count > 0 else 0.0
        while not stopping.is_set():
            if not self._wanted_channels():
                await self.poll_once()
                last_refresh = time.monotonic()
                if not self._wanted_channels():
                    with contextlib.suppress(asyncio.TimeoutError):
                        await asyncio.wait_for(stopping.wait(), backoff)
                    backoff = min(backoff * 2, 30.0)
                    continue
            try:
                ws = await _ws_open(self.WS_URL)
            except asyncio.CancelledError:
                raise
            except Exception as exc:
                self.ws_connected = False
                self.last_error = f"WS: {exc}"
                LOG.warning("Deribit WS 连接失败: %s (回退 REST 并 %.0fs 后重连)", exc, backoff)
                await self.poll_once()
                last_refresh = time.monotonic()
                with contextlib.suppress(asyncio.TimeoutError):
                    await asyncio.wait_for(stopping.wait(), backoff)
                backoff = min(backoff * 2, 30.0)
                continue

            self.ws_connected = True
            self.connected = True
            self.last_error = ""
            self._ws_last_hb_ms = int(time.time() * 1000)
            started = time.monotonic()
            last_recv = started
            subscribed: set[str] = set()
            n_msgs = 0

            async def _sync_subs() -> None:
                nonlocal req_id
                wanted = self._wanted_channels()
                to_unsub = sorted(subscribed - wanted)
                to_sub = sorted(wanted - subscribed)
                if to_unsub:
                    req_id += 1
                    await asyncio.wait_for(
                        ws.send(json.dumps({
                            "jsonrpc": "2.0", "id": req_id,
                            "method": "public/unsubscribe", "params": {"channels": to_unsub},
                        })),
                        timeout=8.0,
                    )
                    subscribed.difference_update(to_unsub)
                if to_sub:
                    req_id += 1
                    await asyncio.wait_for(
                        ws.send(json.dumps({
                            "jsonrpc": "2.0", "id": req_id,
                            "method": "public/subscribe", "params": {"channels": to_sub},
                        })),
                        timeout=8.0,
                    )
                    subscribed.update(to_sub)

            try:
                req_id += 1
                await asyncio.wait_for(
                    ws.send(json.dumps({
                        "jsonrpc": "2.0", "id": req_id,
                        "method": "public/set_heartbeat", "params": {"interval": 20},
                    })),
                    timeout=8.0,
                )
                await _sync_subs()
                LOG.info("Deribit 期权 WS 已连接 (订阅 %d 个平值合约)", len(subscribed))
                while not stopping.is_set():
                    now_m = time.monotonic()
                    if (now_m - last_refresh >= interval_s) or (self._needs_refresh and now_m - last_refresh >= 30.0):
                        await self.poll_once()
                        last_refresh = time.monotonic()
                        await _sync_subs()
                    try:
                        raw = await asyncio.wait_for(ws.recv(), timeout=15.0)
                    except asyncio.TimeoutError:
                        if time.monotonic() - last_recv > 45.0:
                            raise RuntimeError("Deribit WS 45s 无心跳超时")
                        continue
                    last_recv = time.monotonic()
                    self._ws_last_hb_ms = int(time.time() * 1000)
                    n_msgs += 1
                    if (n_msgs & 15) == 0:
                        await asyncio.sleep(0)
                    msg = json.loads(raw)
                    if not isinstance(msg, dict):
                        continue
                    method = msg.get("method")
                    if method == "heartbeat":
                        params = msg.get("params") or {}
                        if params.get("type") == "test_request":
                            req_id += 1
                            await asyncio.wait_for(
                                ws.send(json.dumps({"jsonrpc": "2.0", "id": req_id, "method": "public/test", "params": {}})),
                                timeout=5.0,
                            )
                        continue
                    if method == "subscription":
                        params = msg.get("params") or {}
                        data = params.get("data")
                        if isinstance(data, dict):
                            iname = str(data.get("instrument_name") or "")
                            miv = data.get("mark_iv")
                            upx = data.get("underlying_price")
                            if iname and miv and upx:
                                with contextlib.suppress(ValueError, TypeError):
                                    self.on_ws_ticker(iname, float(miv), float(upx), int(time.time() * 1000))
            except asyncio.CancelledError:
                raise
            except Exception as exc:
                self.last_error = f"WS: {exc}"
                LOG.warning("Deribit WS 断开: %s", exc)
            finally:
                self.ws_connected = False
                now_ms = int(time.time() * 1000)
                with self._lock:
                    if not any(now_ms - q.ts_ms <= 120_000 for q in self.quotes.values()):
                        self.connected = False
                with contextlib.suppress(Exception):
                    await asyncio.wait_for(ws.close(), 1.5)
            backoff = 2.0 if time.monotonic() - started >= 60 else min(backoff * 2, 30.0)
            if not stopping.is_set():
                with contextlib.suppress(asyncio.TimeoutError):
                    await asyncio.wait_for(stopping.wait(), backoff)

    def close(self) -> None:
        self._pool.shutdown(wait=False)
        with self._sessions_lock:
            for s in self._sessions:
                with contextlib.suppress(Exception):
                    s.close()
            self._sessions.clear()


class CrossExchangeLeadFeed:
    """Pure 50% OKX Swap + 50% Bybit Linear Perp detrended lead feed (identical to `feeds_lab.py`)."""

    def __init__(
        self,
        symbols: list[str],
        basis_ema_ms: float = 30_000.0,
        on_ext_tick: Callable[[str, str, float, int], None] | None = None,
    ):
        self.symbols = sorted({s.upper() for s in symbols})
        self.basis_ema_ms = basis_ema_ms
        self.on_ext_tick = on_ext_tick
        self._ext_px: dict[tuple[str, str], tuple[float, int]] = {}
        self._basis_ema: dict[tuple[str, str], tuple[float, int]] = {}
        self._spot_ref: dict[str, tuple[float, int]] = {}
        self._lock = threading.Lock()
        self.bybit_connected = False
        self.okx_connected = False
        self.bybit_msgs = 0
        self.okx_msgs = 0
        self.bybit_lag_mon = _EventLagMonitor(drop_ms=1_500, reconnect_ms=3_500, persist_s=2.5)
        self.okx_lag_mon = _EventLagMonitor(drop_ms=1_500, reconnect_ms=3_500, persist_s=2.5)

    def _update_basis_locked(self, ex: str, sym: str, ext_px: float, spot_px: float, ts_ms: int) -> None:
        if ext_px <= 0.0 or spot_px <= 0.0:
            return
        key = (ex, sym)
        cur = math.log(ext_px / spot_px)
        prev = self._basis_ema.get(key)
        if prev is None:
            self._basis_ema[key] = (cur, ts_ms)
            return
        dt_ms = max(0, ts_ms - prev[1])
        if dt_ms <= 0:
            return
        a = 1.0 - math.exp(-dt_ms / self.basis_ema_ms)
        self._basis_ema[key] = ((1.0 - a) * prev[0] + a * cur, ts_ms)

    def update_spot_ref(self, symbol: str, spot_mid: float, ts_ms: int) -> None:
        sym = symbol.upper()
        if spot_mid <= 0.0:
            return
        with self._lock:
            self._spot_ref[sym] = (spot_mid, ts_ms)
            for ex in ("bybit", "okx"):
                ep = self._ext_px.get((ex, sym))
                if ep is not None and abs(ts_ms - ep[1]) <= 2_500:
                    self._update_basis_locked(ex, sym, ep[0], spot_mid, ts_ms)

    def on_ext_bbo(
        self, ex: str, symbol: str, bid: float, ask: float, ts_ms: int,
        bid_q: float = 0.0, ask_q: float = 0.0,
    ) -> None:
        if bid <= 0.0 or ask <= 0.0 or bid > ask:
            return
        sym = symbol.upper()
        tot_q = bid_q + ask_q
        px = ((bid * ask_q + ask * bid_q) / tot_q) if tot_q > 1e-12 else (0.5 * (bid + ask))
        with self._lock:
            self._ext_px[(ex, sym)] = (px, ts_ms)
            sref = self._spot_ref.get(sym)
            if sref is not None and abs(ts_ms - sref[1]) <= 2_500:
                self._update_basis_locked(ex, sym, px, sref[0], ts_ms)
        if self.on_ext_tick is not None and ex in ("okx", "bybit"):
            self.on_ext_tick(ex, sym, px, ts_ms)

    def lead_bps(self, ex: str, symbol: str, spot_mid: float, now_ms: int, max_age_ms: int = 2_000) -> float | None:
        key = (ex, symbol.upper())
        with self._lock:
            ep = self._ext_px.get(key)
            ema = self._basis_ema.get(key)
        if ep is None or ema is None or spot_mid <= 0.0 or now_ms - ep[1] > max_age_ms:
            return None
        lead = (math.log(ep[0] / spot_mid) - ema[0]) * 10_000.0
        return max(-200.0, min(200.0, lead))

    def consensus_lead_bps(self, symbol: str, spot_mid: float, now_ms: int) -> tuple[float | None, float | None, float | None]:
        """Return (xex_clean_bps, bybit_bps, okx_bps)."""
        by = self.lead_bps("bybit", symbol, spot_mid, now_ms, max_age_ms=2_000)
        ok = self.lead_bps("okx", symbol, spot_mid, now_ms, max_age_ms=2_000)
        parts = [(ok, 0.50), (by, 0.50)]
        num = sum(v * w for v, w in parts if v is not None)
        den = sum(w for v, w in parts if v is not None)
        cons = (num / den) if den > 1e-9 else None
        return cons, by, ok

    def latest_recv_ms(self, symbol: str) -> int | None:
        sym = symbol.upper()
        with self._lock:
            ep_ok = self._ext_px.get(("okx", sym))
            ep_by = self._ext_px.get(("bybit", sym))
        ts_list = [ep[1] for ep in (ep_ok, ep_by) if ep is not None and ep[1] > 0]
        return max(ts_list) if ts_list else None

    def _apply_bybit_l1_msg(
        self, msg: dict[str, Any], l1: dict[str, list[float]], now_ms: int
    ) -> None:
        """Apply a Bybit v5 `orderbook.1.<sym>` snapshot/delta without ever desyncing local L1 across stale frames."""
        topic = str(msg.get("topic") or "")
        if not topic.startswith("orderbook.1."):
            return
        sym = topic.split(".")[-1].upper()
        data = msg.get("data")
        if not isinstance(data, dict):
            return
        is_snapshot = str(msg.get("type") or "").lower() == "snapshot"
        ev_ms = 0
        with contextlib.suppress(ValueError, TypeError):
            # Prefer server push timestamp `ts` over matching-engine `cts` (quiet coins like BNB may have stale `cts`!).
            ev_ms = int(msg.get("ts") or msg.get("cts") or 0)
        stale = False
        if not is_snapshot and ev_ms > 0:
            stale, need_reconn = self.bybit_lag_mon.observe(ev_ms, now_ms)
            if need_reconn:
                raise RuntimeError(f"Bybit 永续流积压延迟 {self.bybit_lag_mon.last_lag_ms}ms，强制重连")
        # CRITICAL: Always apply incremental delta to local `l1[sym]` state even when `stale=True`,
        # otherwise skipping one side's delta permanently desyncs/crosses the local L1 book!
        st = l1.setdefault(sym, [0.0, 0.0, 0.0, 0.0])
        bs = data.get("b")
        if isinstance(bs, list) and bs:
            for p_s, q_s in bs:
                p, q = float(p_s), float(q_s)
                if q > 0.0:
                    st[0], st[1] = p, q
                    break
        as_ = data.get("a")
        if isinstance(as_, list) and as_:
            for p_s, q_s in as_:
                p, q = float(p_s), float(q_s)
                if q > 0.0:
                    st[2], st[3] = p, q
                    break
        if not stale and st[0] > 0.0 and st[2] > 0.0 and st[0] <= st[2]:
            self.on_ext_bbo("bybit", sym, st[0], st[2], now_ms, st[1], st[3])
            self.bybit_msgs += 1

    async def run_bybit_ws(self, stopping: asyncio.Event) -> None:
        args = [f"orderbook.1.{s}" for s in self.symbols]
        if not args:
            return
        backoff = 2.0
        while not stopping.is_set():
            try:
                ws = await _ws_open("wss://stream.bybit.com/v5/public/linear")
            except asyncio.CancelledError:
                raise
            except Exception as exc:
                self.bybit_connected = False
                LOG.warning("Bybit 永续 WS 连接失败: %s (%.0fs 后重试)", exc, backoff)
                with contextlib.suppress(asyncio.TimeoutError):
                    await asyncio.wait_for(stopping.wait(), backoff)
                backoff = min(backoff * 2, 30.0)
                continue
            self.bybit_connected = True
            self.bybit_lag_mon.reset()
            started = time.monotonic()
            n_msgs = 0
            last_ping = time.monotonic()
            last_recv = time.monotonic()
            l1: dict[str, list[float]] = {}
            try:
                await asyncio.wait_for(ws.send(json.dumps({"op": "subscribe", "args": args})), timeout=10.0)
                LOG.info("Bybit 永续 WS 已连接 (%s)", ",".join(self.symbols))
                while not stopping.is_set():
                    now_m = time.monotonic()
                    if now_m - last_ping >= 18.0:
                        await asyncio.wait_for(ws.send(json.dumps({"op": "ping"})), timeout=5.0)
                        last_ping = now_m
                    wait_s = max(1.0, min(18.0, 18.0 - (now_m - last_ping)))
                    try:
                        raw = await asyncio.wait_for(ws.recv(), timeout=wait_s)
                    except asyncio.TimeoutError:
                        if time.monotonic() - last_recv > 35.0:
                            raise RuntimeError("Bybit 35s 无消息超时")
                        continue
                    last_recv = time.monotonic()
                    n_msgs += 1
                    if (n_msgs & 7) == 0:
                        await asyncio.sleep(0)
                    msg = json.loads(raw)
                    if not isinstance(msg, dict):
                        continue
                    self._apply_bybit_l1_msg(msg, l1, int(time.time() * 1000))
            except asyncio.CancelledError:
                raise
            except Exception as exc:
                LOG.warning("Bybit 永续 WS 断开: %s", exc)
            finally:
                self.bybit_connected = False
                with contextlib.suppress(Exception):
                    await asyncio.wait_for(ws.close(), 1.5)
            backoff = 2.0 if time.monotonic() - started >= 60 else min(backoff * 2, 30.0)
            if not stopping.is_set():
                with contextlib.suppress(asyncio.TimeoutError):
                    await asyncio.wait_for(stopping.wait(), backoff)

    def _apply_okx_bbo_msg(
        self, msg: dict[str, Any], inst_map: dict[str, str], seen_syms: set[str], now_ms: int
    ) -> None:
        """Apply an OKX `bbo-tbt` message, skipping lag-drop on each symbol's initial cached snapshot frame."""
        if not isinstance(msg.get("data"), list):
            return
        arg = msg.get("arg") or {}
        sym = inst_map.get(str(arg.get("instId") or ""))
        if not sym:
            return
        is_initial = sym not in seen_syms
        if is_initial:
            seen_syms.add(sym)
        for idx, d in enumerate(msg["data"]):
            if not isinstance(d, dict):
                continue
            ev_ms = 0
            with contextlib.suppress(ValueError, TypeError):
                ev_ms = int(d.get("ts") or 0)
            if not (is_initial and idx == 0) and ev_ms > 0:
                stale, need_reconn = self.okx_lag_mon.observe(ev_ms, now_ms)
                if need_reconn:
                    raise RuntimeError(f"OKX 永续流积压延迟 {self.okx_lag_mon.last_lag_ms}ms，强制重连")
                if stale:
                    continue
            bs = d.get("bids") or []
            as_ = d.get("asks") or []
            if bs and as_:
                b, bq = float(bs[0][0]), float(bs[0][1])
                a, aq = float(as_[0][0]), float(as_[0][1])
                if b > 0.0 and a > 0.0 and b <= a:
                    self.on_ext_bbo("okx", sym, b, a, now_ms, bq, aq)
                    self.okx_msgs += 1

    async def run_okx_ws(self, stopping: asyncio.Event) -> None:
        inst_map = {f"{s[:-4]}-USDT-SWAP": s for s in self.symbols if s.endswith("USDT")}
        if not inst_map:
            return
        sub_args = [{"channel": "bbo-tbt", "instId": inst} for inst in inst_map]
        backoff = 2.0
        while not stopping.is_set():
            try:
                ws = await _ws_open("wss://ws.okx.com:8443/ws/v5/public")
            except asyncio.CancelledError:
                raise
            except Exception as exc:
                self.okx_connected = False
                LOG.warning("OKX 永续 WS 连接失败: %s (%.0fs 后重试)", exc, backoff)
                with contextlib.suppress(asyncio.TimeoutError):
                    await asyncio.wait_for(stopping.wait(), backoff)
                backoff = min(backoff * 2, 30.0)
                continue
            self.okx_connected = True
            self.okx_lag_mon.reset()
            seen_syms: set[str] = set()
            started = time.monotonic()
            n_msgs = 0
            last_ping = time.monotonic()
            last_recv = time.monotonic()
            try:
                await asyncio.wait_for(ws.send(json.dumps({"op": "subscribe", "args": sub_args})), timeout=10.0)
                LOG.info("OKX 永续 WS 已连接 (%s)", ",".join(inst_map.keys()))
                while not stopping.is_set():
                    now_m = time.monotonic()
                    if now_m - last_ping >= 18.0:
                        await asyncio.wait_for(ws.send("ping"), timeout=5.0)
                        last_ping = now_m
                    wait_s = max(1.0, min(18.0, 18.0 - (now_m - last_ping)))
                    try:
                        raw = await asyncio.wait_for(ws.recv(), timeout=wait_s)
                    except asyncio.TimeoutError:
                        if time.monotonic() - last_recv > 35.0:
                            raise RuntimeError("OKX 35s 无消息超时")
                        continue
                    last_recv = time.monotonic()
                    if raw == "pong":
                        continue
                    n_msgs += 1
                    if (n_msgs & 7) == 0:
                        await asyncio.sleep(0)
                    msg = json.loads(raw)
                    if not isinstance(msg, dict):
                        continue
                    self._apply_okx_bbo_msg(msg, inst_map, seen_syms, int(time.time() * 1000))
            except asyncio.CancelledError:
                raise
            except Exception as exc:
                LOG.warning("OKX 永续 WS 断开: %s", exc)
            finally:
                self.okx_connected = False
                with contextlib.suppress(Exception):
                    await asyncio.wait_for(ws.close(), 1.5)
            backoff = 2.0 if time.monotonic() - started >= 60 else min(backoff * 2, 30.0)
            if not stopping.is_set():
                with contextlib.suppress(asyncio.TimeoutError):
                    await asyncio.wait_for(stopping.wait(), backoff)

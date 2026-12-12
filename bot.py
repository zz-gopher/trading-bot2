"""Predict.fun V5-E Live Micro-Trader (`v5_e_xex_adapt` — 100% Shadow-Locked Live Executor).

Usage:
    python bot.py                          # Run continuously (defaults: MODE=paper, LIVE_TRADING_ALLOWED=false)
    python bot.py --probe                  # Read-only health probe: feeds + markets + V5-E shield/edge status
    python bot.py --live-check             # Read-only JWT + wallet owner + USDT/BNB + 5-step approvals + claimable
    python bot.py --approve                # Complete missing standard 5-step USDT & ERC-1155 approvals
    python bot.py --approve-yield          # Complete standard + yield-bearing approvals
    python bot.py --redeem                 # Run one crash-safe on-chain auto-redeem pass
    python bot.py --bench-cancel           # Benchmark authenticated POST /orders/remove Keep-Alive RTT (zero risk)
    python bot.py --bench-cancel-live      # Place & immediately cancel 5x 1c ($1) Post-Only orders to measure RTT
    python bot.py --reset-stop-loss        # Manually clear STOP_LOSS_LOCK.json & reset -$50 cumulative PnL anchor
    python bot.py --compare-shadow <db>    # Compare live ledger.sqlite3 1:1 against local shadow benchmark.sqlite3
"""
from __future__ import annotations

import argparse
import asyncio
import contextlib
import datetime as dt
import hashlib
import json
import logging
import logging.handlers
import math
import signal
import sqlite3
import sys
import time
import urllib.parse
from dataclasses import dataclass, field, replace
from pathlib import Path
from typing import Any

from chain_ops import AutoRedeemer, BnbChainClient, bnb_text
from config import ALL_MARKET_KEYS, ALL_SPECS, BEIJING, Config, MarketSpec
from console import WebConsoleServer
from feeds import (
    BinancePerpFeed,
    BinanceSpotFeed,
    CrossExchangeLeadFeed,
    DeribitIvFeed,
    OrderBook,
    PredictOrderbookWS,
    normalize_book,
)
from ledger import (
    TERMINAL_ORDER_STATUSES,
    Ledger,
    clear_stop_loss_lock,
    fmt_bjt,
    read_stop_loss_lock,
    write_stop_loss_lock,
)
from predict_client import (
    MarketMeta,
    OPEN_STATUSES,
    OrderNotSent,
    OrderRejected,
    PredictApi,
    Wallet,
    extract_order_keys,
    from_wei,
    is_order_final,
    make_post_only_body,
    order_expiry,
    parse_order_fill,
    parse_resolution,
)
from pricing_v5e import (
    MultiScaleVol,
    VolShape,
    build_vol_shape,
    compute_deribit_regime_ratio,
    compute_multiscale_vol,
    compute_sigma_har,
)
from strategy_v5e import (
    ENTRY_THROTTLE_MS,
    MAX_PRICE,
    MIN_PRICE,
    NON_SHOCK_CANCEL_COOLDOWN_MS,
    NON_SHOCK_CANCEL_SOURCES,
    POST_CANCEL_BLIND_LOCK_MS,
    POST_CANCEL_COOLDOWN_MS,
    POST_FILL_COOLDOWN_MS,
    POST_ONLY_REJECT_FALLBACK_MS,
    SHIELD_CANCEL_SOURCES,
    SHIELD_SAME_SIDE_COOLDOWN_MS,
    STRATEGY_ID,
    TTL_MS,
    V5_MIN_LEFT_S_15M,
    CancelSignal,
    EntryIntent,
    L1PullState,
    MarketContext,
    build_feature_snapshot_json,
    check_v5e_physics_shield,
    compute_v5e_p_up,
    evaluate_v5e_cancel,
    evaluate_v5e_entry,
    side_book,
)

LOG = logging.getLogger("v5e")
LATE_FILL_MS = 60_000
CLOSED_MARKET_STATUSES: frozenset[str] = frozenset({"RESOLVED", "SETTLED", "CLOSED", "FINALIZED", "CANCELLED", "CANCELED"})
NON_OPEN_TRADING_STATUSES: frozenset[str] = frozenset({
    "CLOSED", "PAUSED", "HALTED", "RESOLVED", "SETTLED", "SUSPENDED", "MATCHING_NOT_ENABLED",
})


@dataclass
class WindowState:
    spec: MarketSpec
    start_ms: int
    end_ms: int
    slug: str
    meta: MarketMeta | None = None
    line: float | None = None
    line_is_oracle: bool = False
    book: OrderBook | None = None
    l1_state: L1PullState = field(default_factory=L1PullState)
    last_meta_try: float = 0.0
    last_book_rest: float = 0.0
    last_line_try: float = 0.0
    last_status_note: str = "初始化中"
    last_p_up: float | None = None
    last_best_edge_c: float | None = None
    last_best_side: str = ""
    last_sigma_har: float | None = None
    last_iv_ratio: float | None = None
    last_l1_pull: float | None = None


class V5ELiveBot:
    CANCEL_BATCH_SIZE = 50
    LIVE_SYNC_INTERVAL_S = 0.25
    LIVE_NEW_ORDER_GRACE_MS = 600
    URGENT_RECONCILE_TIMEOUT_S = 0.45
    URGENT_RECONCILE_CONNECT_S = 0.35
    CANCEL_RETRY_FAST_MS = 25
    CANCEL_RETRY_BACKOFF_MS = 150
    CANCEL_RETRY_FAST_MAX_FAILS = 3
    POST_ONLY_WALL_TTL_MS = 1_000
    REPLACE_CONFIRM_FALLBACK_MS = 150
    MATCHING_CANCEL_SUPPRESS_MS = 5_000
    MARKOUT_5S_MAX_AGE_MS = 15_000
    MARKOUT_30S_MAX_AGE_MS = 50_000
    MARKOUT_120S_MAX_AGE_MS = 180_000
    UNKNOWN_404_MIN_CHECKS = 6
    UNKNOWN_404_SPAN_MS = 15_000
    UNKNOWN_404_MIN_AGE_MS = 20_000
    # Zero-artificial-delay HFT fast-entry path (320 RPS / 4,000 RPM tier):
    # wake express_loop immediately (0ms coalesce) on Predict BBO, spot, perp, xex, and cancel-ACK events.
    FAST_ENTRY_COALESCE_MS = 0
    FAST_ENTRY_SPOT_MOVE_BPS = 1.5
    FAST_ENTRY_PERP_LEAD_BPS = 1.5
    FAST_ENTRY_PERP_STEP_BPS = 0.5

    def __init__(self, cfg: Config, *, force_wallet_for_cli: bool = False):
        self.cfg = cfg
        self.mode = "live" if cfg.is_live else "paper"
        self.ledger = Ledger(cfg.data_dir, synchronous="NORMAL")

        need_wallet = (self.mode == "live") or (force_wallet_for_cli and bool(cfg.predict_private_key))
        self.wallet: Wallet | None = (
            Wallet(cfg.predict_private_key, cfg.chain_id, cfg.predict_account)
            if need_wallet
            else None
        )
        self.api = PredictApi(cfg.predict_api_base, cfg.predict_api_key, self.wallet)
        self.chain: BnbChainClient | None = (
            BnbChainClient(self.wallet, cfg.bnb_rpc_url) if self.wallet is not None else None
        )
        self.redeemer: AutoRedeemer | None = (
            AutoRedeemer(
                self.api,
                self.chain,
                self.ledger,
                min_usd=cfg.live_redeem_min_usd,
                min_bnb_wei=int(cfg.live_redeem_min_bnb * 10 ** 18),
            )
            if self.chain is not None
            else None
        )

        self.specs = cfg.active_specs()
        # Subscribe all 3 symbols so BTC/ETH Deribit regime ratio is always available for BNB!
        self.symbols = sorted({s.symbol for s in ALL_SPECS.values()})
        self.spot = BinanceSpotFeed(self.symbols, on_spot_tick=self._on_spot_tick, on_depth_tick=self._on_depth_tick)
        self.perp = BinancePerpFeed(self.symbols, on_perp_tick=self._on_perp_tick, on_depth_tick=self._on_depth_tick)
        self.xex = CrossExchangeLeadFeed(self.symbols, on_ext_tick=self._on_ext_tick)
        self.deribit = DeribitIvFeed()
        self.predict_ws = PredictOrderbookWS(
            cfg.predict_ws_url,
            cfg.predict_api_key,
            on_book=self._on_ws_book,
            on_wallet_event=self._on_wallet_event,
        )

        self.windows: dict[str, WindowState] = {}
        self.market_id_to_key: dict[str, str] = {}
        self.candles_1m: dict[str, list[list]] = {}
        self.candles_15m: dict[str, list[list]] = {}
        self.shapes: dict[str, VolShape] = {}
        self.vol_multi: dict[str, MultiScaleVol] = {}
        self.shape_at: dict[str, float] = {}
        self.vol_at: dict[str, float] = {}

        self.dirty_keys: set[str] = set()
        self._book_dirty_keys: set[str] = set()
        self._pending_book_dirty_keys: set[str] = set()
        self._pending_place_keys: set[str] = set()
        self._pending_urgent_keys: set[str] = set()
        self._force_entry_keys: set[str] = set()
        self._active_order_keys: set[str] = set()
        self._cooldown_until_ms: dict[str, int] = {}
        self._side_shield_cooldown_until_ms: dict[tuple[str, str], int] = {}
        self._last_cancel_info: dict[str, tuple[str, int, str]] = {}
        self._match_telemetry: dict[str, dict[str, Any]] = {}
        self._reject_wait_book_until_ms: dict[str, int] = {}
        self._last_entry_ms: dict[str, int] = {}
        self._last_fast_entry_ms: dict[str, int] = {}
        self._last_entry_spot_mid: dict[str, float] = {}
        self._last_fast_perp_lead: dict[str, float] = {}
        self._last_place_mono: float = 0.0
        self._last_urgent_mono: float = 0.0
        self._place_pending: bool = False

        self.express_event = asyncio.Event()
        self.decision_lock = asyncio.Lock()
        self.stopping = asyncio.Event()

        self._inflight_submits: set[asyncio.Task[Any]] = set()
        self._inflight_cancels: set[asyncio.Task[Any]] = set()
        self._inflight_submit_hashes: set[str] = set()
        self._cancelling_oids: set[str] = set()
        self._cancelling_hashes: set[str] = set()
        self._hash_cancelled_hashes: set[str] = set()
        self._cancel_on_submit: dict[str, tuple[str, str]] = {}
        self._cancel_fail_counts: dict[str, int] = {}
        self._cancel_retry_after_ms: dict[str, int] = {}
        self._post_only_wall: dict[tuple[str, str], tuple[float, int]] = {}
        self._bid2_since_ms: dict[str, int] = {}
        self._matching_hashes: dict[str, int] = {}
        self._replace_old_by_new: dict[str, tuple[dict[str, Any], str, str, str | None]] = {}
        self._replacing_old_hashes: set[str] = set()
        self._replace_fallback_timers: dict[str, asyncio.TimerHandle] = {}
        self._ws_reconcile_hashes: set[str] = set()
        self._order_404_state: dict[str, tuple[int, int]] = {}
        self._late_check_stage: dict[str, int] = {}
        self._settle_retry_at: dict[str, float] = {}
        self._last_pool_warm_mono: float = 0.0
        self._last_wal_checkpoint_mono: float = 0.0
        self._paper_seq: int = 0

        self._started_ms = self.now_ms()
        self._env_max_total_loss_usd: float = float(cfg.max_total_loss_usd)
        self.paused: bool = False
        self.pause_reason: str = ""
        self.draining: bool = False
        self.stop_loss_tripped: bool = False
        self._last_chain_info: dict[str, Any] = (
            {
                "maker": self.wallet.maker,
                "signer": self.wallet.signer,
                "chain_id": self.wallet.chain_id,
                "is_kernel": bool(self.wallet.predict_account),
                "last_check_err": "",
            }
            if self.wallet is not None
            else {}
        )
        self._last_redeem_info: dict[str, Any] = {}
        self._console_snapshot: dict[str, Any] = {}
        self.console: WebConsoleServer | None = None
        self.refresh_console_snapshot()

    @staticmethod
    def now_ms() -> int:
        return int(time.time() * 1000)

    def close(self) -> None:
        for h in list(self._replace_fallback_timers.values()):
            with contextlib.suppress(Exception):
                h.cancel()
        self._replace_fallback_timers.clear()
        self._replace_old_by_new.clear()
        self._replacing_old_hashes.clear()
        if self.console is not None:
            self.console.stop()
            self.console = None
        self.spot.close()
        self.deribit.close()
        self.api.close()
        if self.chain is not None:
            self.chain.close()
        self.ledger.close()

    # --- Millisecond Event Callbacks ---
    def _wake_requote(self, key: str) -> None:
        """Immediately wake express_loop after a cancel/fill frees the order slot (0ms cancel-replace)."""
        if self.paused or self.draining or self.stop_loss_tripped:
            return
        if key in self._active_order_keys:
            return
        now_ms = self.now_ms()
        if now_ms < self._cooldown_until_ms.get(key, 0):
            return
        if now_ms < self._reject_wait_book_until_ms.get(key, 0):
            return
        self.dirty_keys.add(key)
        self._force_entry_keys.add(key)
        self.express_event.set()

    def _try_force_entry(self, key: str, now_ms: int) -> bool:
        """Immediate event-driven entry wakeup on book/spot/perp price moves."""
        if self.paused or self.draining or self.stop_loss_tripped:
            return False
        if key in self._active_order_keys:
            return False
        if now_ms < self._cooldown_until_ms.get(key, 0):
            return False
        if now_ms < self._reject_wait_book_until_ms.get(key, 0):
            return False
        if self.FAST_ENTRY_COALESCE_MS > 0:
            prev_ms = self._last_fast_entry_ms.get(key, 0)
            if 0 <= (now_ms - prev_ms) < self.FAST_ENTRY_COALESCE_MS:
                return False
        self._last_fast_entry_ms[key] = now_ms
        self.dirty_keys.add(key)
        self._force_entry_keys.add(key)
        self.express_event.set()
        return True

    def _mark_symbol_dirty(self, symbol: str) -> None:
        urgent = False
        for spec in self.specs:
            if spec.symbol == symbol:
                self.dirty_keys.add(spec.key)
                if spec.key in self._active_order_keys:
                    urgent = True
        if urgent or not self._place_pending:
            self.express_event.set()

    def _record_post_only_wall(self, spec_key: str, side_str: str, rejected_px: float, now_ms: int) -> None:
        side_l = side_str.lower()
        px_r = round(float(rejected_px), 4)
        if px_r <= 0.0:
            return
        cur = self._post_only_wall.get((spec_key, side_l))
        if cur is not None and now_ms < cur[1]:
            px_r = min(px_r, cur[0])
        self._post_only_wall[(spec_key, side_l)] = (px_r, now_ms + self.POST_ONLY_WALL_TTL_MS)

    def _active_post_only_walls(self, spec_key: str, now_ms: int) -> dict[str, float]:
        out: dict[str, float] = {}
        for side_l in ("up", "down"):
            entry = self._post_only_wall.get((spec_key, side_l))
            if entry is None:
                continue
            if now_ms < entry[1]:
                out[side_l] = entry[0]
            else:
                self._post_only_wall.pop((spec_key, side_l), None)
        return out

    def _clear_wall_for_symbol_dir(self, symbol: str, side_str: str) -> None:
        side_l = side_str.lower()
        for spec in self.specs:
            if spec.symbol == symbol:
                self._post_only_wall.pop((spec.key, side_l), None)

    def _handle_post_only_reject(self, spec_key: str, side_str: str, rejected_px: float, now_ms: int) -> None:
        """Record Ask wall at `rejected_px` and immediately step down 1 tick (0ms) if a valid fallback exists."""
        self._record_post_only_wall(spec_key, side_str, rejected_px, now_ms)
        self._refresh_active_keys()
        if spec_key in self._active_order_keys:
            # Place-then-cancel probe rejected while the old order is STILL resting on the book:
            # wall at `rejected_px` prevents re-probing, old order stays live with 0 queue loss,
            # and immediate dirty wakeup ensures any expired bid2 grace timer evaluates at 0ms.
            self._reject_wait_book_until_ms.pop(spec_key, None)
            self.dirty_keys.add(spec_key)
            self.express_event.set()
            return
        fallback_px = round(float(rejected_px) - 0.01, 4)
        can_instant_fallback = False
        ws = self.windows.get(spec_key)
        if ws is not None and ws.book is not None and not self.cfg.require_top_improve:
            s_sign = 1 if side_str.lower() == "up" else -1
            sb, _, _, _ = side_book(ws.book, s_sign)
            min_px = round(sb - 0.01, 4) if self.cfg.allow_bid2_preposition else sb
            if sb > 0.0 and fallback_px >= max(MIN_PRICE, min_px) - 1e-6:
                can_instant_fallback = True
        if can_instant_fallback:
            self._reject_wait_book_until_ms.pop(spec_key, None)
            self._wake_requote(spec_key)
        else:
            self._apply_cancel_cooldown(spec_key, now_ms, now_ms, source="post_only_reject", side=side_str)

    def _clear_replace_link(self, new_hash: str) -> tuple[dict[str, Any], str, str, str | None] | None:
        """Atomically detach a place-then-cancel link and cancel its fallback timer."""
        nh = new_hash.lower()
        timer = self._replace_fallback_timers.pop(nh, None)
        if timer is not None:
            with contextlib.suppress(Exception):
                timer.cancel()
        rep = self._replace_old_by_new.pop(nh, None)
        if rep is not None:
            self._replacing_old_hashes.discard(str(rep[0]["order_hash"]).lower())
        return rep

    def _fire_deferred_replace_cancel(
        self,
        old_order: dict[str, Any],
        source: str,
        reason: str,
        cjson: str | None,
        now_ms: int,
    ) -> None:
        """Express-First cancel of the superseded old order once the new place-then-cancel order is accepted."""
        oh_old = str(old_order["order_hash"]).lower()
        self._replacing_old_hashes.discard(oh_old)
        with_oid, rec_fast, db_updates = self._claim_live_cancels_memory(
            [(old_order, source, reason, cjson)], now_ms
        )
        if not with_oid and not rec_fast:
            if db_updates:
                self._persist_claimed_live_cancels(db_updates, now_ms)
            self._refresh_active_keys()
            return

        async def _run_deferred_cancel() -> None:
            ctask = asyncio.create_task(
                self._execute_live_cancels_http(with_oid, rec_fast, now_ms),
                name="v5e-replace-cancel",
            )
            self._inflight_cancels.add(ctask)
            ctask.add_done_callback(self._inflight_cancels.discard)
            await asyncio.sleep(0)
            await asyncio.sleep(0)
            if db_updates:
                self._persist_claimed_live_cancels(db_updates, now_ms)
            await ctask

        try:
            wrap = asyncio.create_task(_run_deferred_cancel(), name="v5e-replace-cancel-wrap")
            self._inflight_cancels.add(wrap)
            wrap.add_done_callback(self._inflight_cancels.discard)
        except RuntimeError:
            if db_updates:
                self._persist_claimed_live_cancels(db_updates, now_ms)

    def _schedule_replace_fallback_cancel(self, new_hash: str) -> None:
        """Wait briefly (<=150ms) for Wallet WS `orderAccepted` vs async `rejectedPostOnly`, else cancel old order."""
        nh = new_hash.lower()
        if nh not in self._replace_old_by_new:
            return
        ws_ready = bool(self.predict_ws.connected and self.predict_ws.wallet_jwt)
        if not ws_ready:
            rep = self._clear_replace_link(nh)
            if rep is not None:
                self._fire_deferred_replace_cancel(rep[0], rep[1], rep[2], rep[3], self.now_ms())
            return
        if nh in self._replace_fallback_timers:
            return

        def _on_fallback() -> None:
            self._replace_fallback_timers.pop(nh, None)
            rep = self._clear_replace_link(nh)
            if rep is None:
                return
            st_term = self.ledger.terminal_status_fast(nh)
            if st_term is not None:
                return
            cur_new = self.ledger.get_order(nh)
            if cur_new is not None and str(cur_new.get("status") or "") in TERMINAL_ORDER_STATUSES:
                return
            self._fire_deferred_replace_cancel(rep[0], rep[1], rep[2], rep[3], self.now_ms())

        try:
            loop = asyncio.get_running_loop()
            self._replace_fallback_timers[nh] = loop.call_later(
                self.REPLACE_CONFIRM_FALLBACK_MS / 1000.0, _on_fallback
            )
        except RuntimeError:
            _on_fallback()

    def _schedule_ws_reconcile(self, order_row: dict[str, Any], now_ms: int) -> None:
        ohash = str(order_row.get("order_hash") or "").lower()
        if not ohash or ohash in self._ws_reconcile_hashes:
            return
        self._ws_reconcile_hashes.add(ohash)

        async def _run() -> None:
            try:
                await self._reconcile_live_order(order_row, now_ms)
                self._refresh_active_keys()
                self._wake_requote(str(order_row.get("spec_key") or ""))
            except Exception as exc:
                LOG.debug("钱包 WS 触发对账 %s 失败: %s", ohash[:12], exc)
            finally:
                self._ws_reconcile_hashes.discard(ohash)

        with contextlib.suppress(RuntimeError):
            asyncio.create_task(_run(), name="v5e-ws-reconcile")

    def _on_wallet_event(self, ev: dict[str, Any], now_ms: int) -> None:
        """Real-time `predictWalletEvents/{jwt}` handler: millisecond rejectedPostOnly fallback & fill sync."""
        if self.mode != "live":
            return
        try:
            ev_type = str(ev.get("type") or "").strip()
            ev_l = ev_type.lower()
            raw_hash = str(ev.get("orderHash") or ev.get("hash") or "").strip().lower()
            if len(raw_hash) == 64 and all(ch in "0123456789abcdef" for ch in raw_hash):
                ohash = "0x" + raw_hash
            else:
                ohash = raw_hash
            oid = str(ev.get("orderId") or ev.get("id") or "").strip()
            reason = str(ev.get("reason") or "").strip()
            reason_l = reason.lower()
            db_row = self.ledger.get_order(ohash) if ohash else None
            if db_row is None and oid:
                for act in self.ledger.active_orders("live"):
                    if str(act.get("order_id") or "") == oid:
                        db_row = act
                        ohash = str(act["order_hash"]).lower()
                        break
            if db_row is None or not ohash:
                return
            cur_st = str(db_row.get("status") or "")
            spec_key = str(db_row.get("spec_key") or "")
            side_str = str(db_row.get("side") or "")
            px = float(db_row.get("price") or 0.0)
            filled_sh = float(db_row.get("filled_shares") or 0.0)

            is_post_only_rej = ("postonly" in reason_l) or ("post_only" in reason_l)
            if ev_l == "ordernotaccepted" or (ev_l == "ordercancelled" and is_post_only_rej):
                if cur_st in ("filled", "final", "rejected") or filled_sh > 1e-6:
                    return
                self._cancel_on_submit.pop(ohash, None)
                self._clear_cancel_retry(ohash)
                self._bid2_since_ms.pop(ohash, None)
                self._matching_hashes.pop(ohash, None)
                rep_rej = self._clear_replace_link(ohash)
                src = "post_only_reject" if is_post_only_rej else "order_not_accepted"
                err_txt = f"WS拒单:{reason or ev_type}"
                self.ledger.update_order(
                    ohash,
                    order_id=oid or None,
                    status="rejected",
                    final_checked_ms=now_ms,
                    cancel_source=src,
                    cancel_reason=err_txt,
                    error=err_txt,
                    event="rejected",
                    now_ms=now_ms,
                )
                LOG.info(
                    "[LIVE WS 毫秒拒单] %s %s @ %.0f¢ (%s) -> %s",
                    spec_key,
                    side_str.upper(),
                    px * 100,
                    reason or ev_type,
                    "保留原挂单排位(0损耗)" if rep_rej is not None else "立即退一格重挂",
                )
                if is_post_only_rej and px > 0.0:
                    self._handle_post_only_reject(spec_key, side_str, px, now_ms)
                else:
                    self._refresh_active_keys()
                    self._wake_requote(spec_key)
                return

            if ev_l == "orderaccepted":
                rep_ok = self._clear_replace_link(ohash)
                if rep_ok is not None:
                    self._fire_deferred_replace_cancel(rep_ok[0], rep_ok[1], rep_ok[2], rep_ok[3], now_ms)
                if cur_st == "unknown" and oid:
                    self.ledger.update_order(
                        ohash, order_id=oid, status="open", active_ms=now_ms, event="open", now_ms=now_ms
                    )
                    self._refresh_active_keys()
                    self.dirty_keys.add(spec_key)
                    self.express_event.set()
                return

            if ev_l in (
                "ordertransactionsubmitted",
                "ordertransactionsuccess",
                "ordertransactionfailed",
                "ordermarketmatchplan",
            ):
                if ev_l == "ordertransactionfailed":
                    self._matching_hashes.pop(ohash, None)
                    if spec_key:
                        self.dirty_keys.add(spec_key)
                        self.express_event.set()
                else:
                    if cur_st not in ("filled", "final", "not_found", "rejected"):
                        self._matching_hashes.setdefault(ohash, now_ms)
                    rep_m = self._clear_replace_link(ohash)
                    if rep_m is not None:
                        self._fire_deferred_replace_cancel(rep_m[0], rep_m[1], rep_m[2], rep_m[3], now_ms)
                if (
                    ev_l != "ordertransactionfailed"
                    and cur_st not in ("filled", "final", "not_found", "rejected")
                    and ohash not in self._match_telemetry
                ):
                    # Zero-hot-path-cost in-memory match capture (0 SQLite/network I/O; persisted on reconcile batch)
                    if len(self._match_telemetry) > 512:
                        self._match_telemetry.clear()
                    ws_m = self.windows.get(spec_key)
                    exch_ts = self._parse_event_ts_ms(ev)
                    fill_ctx = self._capture_fill_ctx_json(ws_m, str(db_row.get("slug") or ""), side_str, px, now_ms)
                    self._match_telemetry[ohash] = {
                        "ws_match_recv_ms": now_ms,
                        "exchange_match_ms": exch_ts,
                        "ctx_fill_json": fill_ctx,
                    }
                if cur_st not in ("filled", "final", "not_found", "rejected"):
                    self._schedule_ws_reconcile(dict(db_row), now_ms)
                return

            if ev_l in ("ordercancelled", "orderexpired"):
                if cur_st in ("open", "cancelling", "unknown"):
                    self._schedule_ws_reconcile(dict(db_row), now_ms)
        except Exception as exc:
            LOG.debug("处理钱包 WS 事件异常: %s", exc)

    def _on_spot_tick(self, symbol: str, mid: float, ts_ms: int) -> None:
        self.perp.update_spot_ref(symbol, mid, ts_ms)
        self.xex.update_spot_ref(symbol, mid, ts_ms)
        prev_mid = self._last_entry_spot_mid.get(symbol)
        if prev_mid is None or prev_mid <= 0.0:
            if mid > 0.0:
                self._last_entry_spot_mid[symbol] = mid
        elif mid > 0.0 and abs(mid - prev_mid) / prev_mid * 10_000.0 >= self.FAST_ENTRY_SPOT_MOVE_BPS:
            # Fresh directional spot move -> unlock Ask wall on that side so model-led probe can fire immediately!
            self._clear_wall_for_symbol_dir(symbol, "up" if mid > prev_mid else "down")
            triggered = False
            for spec in self.specs:
                if spec.symbol == symbol and self._try_force_entry(spec.key, ts_ms):
                    triggered = True
            if triggered:
                self._last_entry_spot_mid[symbol] = mid
        self._mark_symbol_dirty(symbol)

    def _on_perp_tick(self, symbol: str, _px: float, ts_ms: int) -> None:
        tk = self.spot.ticks.get(symbol)
        if tk is not None and tk.mid > 0.0:
            p_lead = self.perp.lead_bps(symbol, tk.mid, ts_ms)
            if abs(p_lead) >= self.FAST_ENTRY_PERP_LEAD_BPS:
                prev_lead = self._last_fast_perp_lead.get(symbol)
                if prev_lead is None or abs(p_lead - prev_lead) >= self.FAST_ENTRY_PERP_STEP_BPS:
                    self._clear_wall_for_symbol_dir(symbol, "up" if p_lead > 0.0 else "down")
                    triggered = False
                    for spec in self.specs:
                        if spec.symbol == symbol and self._try_force_entry(spec.key, ts_ms):
                            triggered = True
                    if triggered:
                        self._last_fast_perp_lead[symbol] = p_lead
            else:
                self._last_fast_perp_lead.pop(symbol, None)
        self._mark_symbol_dirty(symbol)

    def _on_depth_tick(self, symbol: str, _dm: Any, _ts_ms: int) -> None:
        # Depth-only ticks intentionally stay damped by ENTRY_THROTTLE_MS (180ms) to avoid perp_obi_5 flicker entries.
        self._mark_symbol_dirty(symbol)

    def _on_ext_tick(self, _ex: str, symbol: str, _px: float, ts_ms: int) -> None:
        # Shadow parity (`shadow_lab.py#L1168`): strong OKX/Bybit pulse (|xex| >= 2.0bp) bypasses 180ms entry throttle!
        tk = self.spot.ticks.get(symbol)
        strong_xex = False
        xex_val = 0.0
        if tk is not None and tk.mid > 0.0:
            xex_l, _, _ = self.xex.consensus_lead_bps(symbol, tk.mid, ts_ms)
            if xex_l is not None and abs(xex_l) >= 2.0:
                strong_xex = True
                xex_val = float(xex_l)
        if strong_xex:
            self._clear_wall_for_symbol_dir(symbol, "up" if xex_val > 0.0 else "down")
            for spec in self.specs:
                if spec.symbol == symbol:
                    self.dirty_keys.add(spec.key)
                    self._force_entry_keys.add(spec.key)
            self.express_event.set()
            return
        self._mark_symbol_dirty(symbol)

    def _on_ws_book(
        self,
        market_id: str,
        raw_bids: tuple[tuple[float, float], ...] | None,
        raw_asks: tuple[tuple[float, float], ...] | None,
        now_ms: int,
    ) -> None:
        key = self.market_id_to_key.get(market_id)
        if not key or key not in self.windows:
            return
        ws = self.windows[key]
        if ws.meta is None or ws.meta.market_id != market_id:
            return
        prev = ws.book
        if raw_bids is None:
            if prev is not None and prev.market_id == market_id:
                raw_bids = prev.up_bids if ws.meta.up_is_first else tuple((round(1.0 - p, 4), s) for p, s in prev.up_asks)
            else:
                raw_bids = ()
        if raw_asks is None:
            if prev is not None and prev.market_id == market_id:
                raw_asks = prev.up_asks if ws.meta.up_is_first else tuple((round(1.0 - p, 4), s) for p, s in prev.up_bids)
            else:
                raw_asks = ()
        bk = normalize_book(market_id, raw_bids, raw_asks, ws.meta.up_is_first, now_ms, "ws")
        # Shadow parity (`app.py#L238`): reject transient crossed or one-sided snapshots so L1PullState stays clean!
        if bk.crossed() or not bk.up_bids or not bk.up_asks:
            return
        bbo_changed = (
            prev is None
            or prev.market_id != market_id
            or prev.best_up_bid is None
            or prev.best_up_ask is None
            or bk.best_up_bid is None
            or bk.best_up_ask is None
            or abs(bk.best_up_bid[0] - prev.best_up_bid[0]) > 1e-6
            or abs(bk.best_up_ask[0] - prev.best_up_ask[0]) > 1e-6
        )
        ws.book = bk
        ws.l1_state.update(bk, now_ms)
        wall_cleared = False
        for s_chk, s_lbl in ((1, "up"), (-1, "down")):
            w_cur = self._post_only_wall.get((key, s_lbl))
            if w_cur is not None:
                _, sa_chk, _, _ = side_book(bk, s_chk)
                if sa_chk > w_cur[0] + 1e-6 or now_ms >= w_cur[1]:
                    self._post_only_wall.pop((key, s_lbl), None)
                    wall_cleared = True
        was_rej_wait = self._reject_wait_book_until_ms.pop(key, None) is not None
        self.dirty_keys.add(key)
        self._book_dirty_keys.add(key)
        if (bbo_changed or was_rej_wait or wall_cleared) and self._try_force_entry(key, now_ms):
            return
        if key in self._active_order_keys or not self._place_pending:
            self.express_event.set()

    # --- Market Discovery & Volatility Refresh ---
    async def refresh_volatility(self, force: bool = False) -> None:
        now_ms = self.now_ms()
        mono = time.monotonic()
        for sym in self.symbols:
            if force or mono - self.shape_at.get(sym, 0.0) >= 3600.0:
                try:
                    c15 = await self.spot.klines(sym, "15m", limit=1000)
                    self.candles_15m[sym] = c15
                    sh = build_vol_shape(c15, now_ms)
                    if sh is not None:
                        self.shapes[sym] = sh
                    self.shape_at[sym] = mono
                except Exception as exc:
                    LOG.warning("拉取 %s 15m 分时波动形态失败: %s", sym, exc)
                    self.shape_at[sym] = mono - 3300.0
            if force or mono - self.vol_at.get(sym, 0.0) >= 45.0:
                try:
                    c1 = await self.spot.klines(sym, "1m", limit=260)
                    self.candles_1m[sym] = c1
                    vm = compute_multiscale_vol(
                        c1,
                        now_ms=now_ms,
                        shape=self.shapes.get(sym),
                        candles_15m=self.candles_15m.get(sym),
                    )
                    if vm is not None:
                        self.vol_multi[sym] = vm
                    self.vol_at[sym] = mono
                except Exception as exc:
                    LOG.warning("拉取 %s 1m K线失败: %s", sym, exc)

    async def roll_and_discover(self) -> None:
        now_ms = self.now_ms()
        mono = time.monotonic()
        wanted_ids: set[str] = set()
        new_map: dict[str, str] = {}

        for spec in self.specs:
            start_ms, end_ms = spec.current_window(now_ms)
            slug = spec.slug_of(start_ms)
            ws = self.windows.get(spec.key)
            if ws is None or ws.slug != slug:
                ws = WindowState(spec=spec, start_ms=start_ms, end_ms=end_ms, slug=slug)
                self.windows[spec.key] = ws
                LOG.info("切换 15m 新窗口 [%s] %s (%s)", spec.key, spec.title_label(start_ms), slug)
                self.ledger.upsert_market(slug, "", spec.key, spec.asset, spec.tf, start_ms, end_ms, None, False, now_ms)

            # Shadow parity (`app.py#L286`): re-poll discover_market every 8s until official oracle `startPrice` is loaded!
            need_meta_poll = (
                (ws.meta is None and mono - ws.last_meta_try >= 5.0)
                or (ws.meta is not None and not ws.line_is_oracle and mono - ws.last_meta_try >= 8.0)
            )
            if need_meta_poll:
                ws.last_meta_try = mono
                try:
                    was_new = ws.meta is None
                    meta = await self.api.discover_market(slug, now_ms)
                    if self.windows.get(spec.key) is not ws:
                        continue
                    if meta is not None:
                        ws.meta = meta
                        upgraded_oracle = False
                        if meta.start_price and meta.start_price > 0:
                            if not ws.line_is_oracle or ws.line != meta.start_price:
                                upgraded_oracle = True
                            ws.line = meta.start_price
                            ws.line_is_oracle = True
                        if was_new or upgraded_oracle:
                            self.ledger.upsert_market(
                                slug, meta.market_id, spec.key, spec.asset, spec.tf,
                                start_ms, end_ms, ws.line, ws.line_is_oracle, now_ms,
                            )
                            LOG.info(
                                "%s [%s] id=%s fee=%dbps strike=%s%s",
                                "发现市场" if was_new else "升级官方预言机开盘线",
                                spec.key, meta.market_id, meta.fee_bps,
                                f"{ws.line:,.2f}" if ws.line else "待读取",
                                " (oracle)" if ws.line_is_oracle else "",
                            )
                except Exception as exc:
                    LOG.warning("发现市场 %s 失败: %s", slug, exc)

            if ws.line is None and now_ms >= start_ms + 1500 and mono - ws.last_line_try >= 4.0:
                ws.last_line_try = mono
                try:
                    c_close = await self.spot.candle_close(spec.symbol, start_ms - 60_000)
                    if self.windows.get(spec.key) is not ws:
                        continue
                    if c_close is not None and c_close > 0.0:
                        ws.line = c_close
                        ws.line_is_oracle = False
                        mid = ws.meta.market_id if ws.meta else ""
                        self.ledger.upsert_market(
                            slug, mid, spec.key, spec.asset, spec.tf,
                            start_ms, end_ms, ws.line, False, now_ms,
                        )
                except Exception as exc:
                    LOG.debug("读取 %s 参考开盘线失败: %s", spec.key, exc)

            if ws.meta is not None:
                wanted_ids.add(ws.meta.market_id)
                new_map[ws.meta.market_id] = spec.key
                # REST orderbook fallback if WS hasn't delivered fresh book within 12s
                if (ws.book is None or ws.book.age_ms(now_ms) > 12_000) and (mono - ws.last_book_rest >= 5.0):
                    ws.last_book_rest = mono
                    try:
                        rb, ra = await self.api.get_orderbook(ws.meta.market_id)
                        bk = normalize_book(ws.meta.market_id, rb, ra, ws.meta.up_is_first, self.now_ms(), "rest")
                        if not bk.crossed() and bk.up_bids and bk.up_asks:
                            ws.book = bk
                            ws.l1_state.update(bk, bk.fetched_ms)
                    except Exception as exc:
                        LOG.debug("REST 盘口兜底 %s 失败: %s", spec.key, exc)

        self.market_id_to_key = new_map
        self.predict_ws.set_wanted(wanted_ids)

    def _build_market_context(self, ws: WindowState, now_ms: int, deribit_regime_ratio: float | None) -> MarketContext | None:
        sym = ws.spec.symbol
        tk = self.spot.ticks.get(sym)
        vm = self.vol_multi.get(sym)
        if tk is None or vm is None or ws.line is None or ws.line <= 0.0:
            return None
        sig_hf = self.spot.hf_vol.sigma_annualized(sym)
        sig_har = compute_sigma_har(vm, sig_hf)
        if sig_har is None or sig_har <= 0.05:
            return None
        sd = self.spot.depth.get(sym, now_ms)
        pd = self.perp.depth.get(sym, now_ms)
        mom3 = self.spot.momentum_bps(sym, now_ms, 3_000, min_span_ms=1_000)
        mom10 = self.spot.momentum_bps(sym, now_ms, 10_000, min_span_ms=3_000)
        p_lead = self.perp.lead_bps(sym, tk.mid, now_ms)
        xex_c, by_l, ok_l = self.xex.consensus_lead_bps(sym, tk.mid, now_ms)
        d_iv = self.deribit.get_iv(ws.spec.asset, now_ms)
        sh_w = self.shapes.get(sym)
        vol_shape_ratio = sh_w.shape_ratio_at(now_ms) if sh_w is not None else 1.0
        tk_p = self.perp.ticks.get(sym)
        return MarketContext(
            spec_key=ws.spec.key,
            slug=ws.slug,
            asset=ws.spec.asset,
            symbol=sym,
            tf=ws.spec.tf,
            start_ms=ws.start_ms,
            end_ms=ws.end_ms,
            line=ws.line,
            spot_mid=tk.mid,
            spot_recv_ms=tk.recv_ms,
            sigma_har=sig_har,
            deribit_iv=d_iv,
            deribit_regime_ratio=deribit_regime_ratio,
            vol_shape_ratio=vol_shape_ratio,
            xex_lead_bps=xex_c,
            okx_lead_bps=ok_l,
            bybit_lead_bps=by_l,
            perp_lead_bps=p_lead,
            perp_obi_5=pd.obi_5 if pd else None,
            perp_ofi_5s=pd.ofi_5s if pd else None,
            spot_ofi_5s=sd.ofi_5s if sd else None,
            mom_3s_bps=mom3,
            mom_10s_bps=mom10,
            book=ws.book,
            l1_state=ws.l1_state,
            spot_exch_ms=tk.exch_ms or None,
            perp_recv_ms=tk_p.recv_ms if tk_p is not None else None,
            xex_recv_ms=self.xex.latest_recv_ms(sym),
            perp_ofi_1s=pd.ofi_1s if pd else None,
        )

    @staticmethod
    def _parse_event_ts_ms(ev: dict[str, Any]) -> int | None:
        sources: list[dict[str, Any]] = [ev]
        for sub_k in ("details", "order"):
            sub = ev.get(sub_k)
            if isinstance(sub, dict):
                sources.append(sub)
        for src_d in sources:
            for k in ("timestamp", "matchedAt", "executedAt", "createdAt", "ts"):
                raw = src_d.get(k)
                if raw is None or raw == "":
                    continue
                if isinstance(raw, (int, float)) and not isinstance(raw, bool):
                    v = float(raw)
                    if math.isfinite(v) and v > 0:
                        return int(v * 1000.0) if v < 1e12 else int(v)
                elif isinstance(raw, str):
                    s = raw.strip()
                    if s.isdigit():
                        v_i = int(s)
                        return v_i * 1000 if v_i < 10**12 else v_i
                    try:
                        dt_v = dt.datetime.fromisoformat(s.replace("Z", "+00:00"))
                        return int(dt_v.timestamp() * 1000)
                    except Exception:
                        continue
        return None

    def _capture_fill_ctx_json(
        self, ws: WindowState | None, slug: str, side_str: str, px: float, now_ms: int
    ) -> str | None:
        """Pure in-memory snapshot at match/fill instant (0 I/O, 0 hot-path impact)."""
        try:
            if ws is not None and ws.slug == slug:
                ctx = self._build_market_context(ws, now_ms, self._current_deribit_regime_ratio(now_ms))
                if ctx is not None:
                    p_up = compute_v5e_p_up(ctx, now_ms)
                    s_sign = 1 if side_str.lower() == "up" else -1
                    return build_feature_snapshot_json(ctx, now_ms, p_up, s_sign, px)
                sym = ws.spec.symbol
                tk = self.spot.ticks.get(sym)
                tk_p = self.perp.ticks.get(sym)
                xex_ts = self.xex.latest_recv_ms(sym)
                bk_mid = ws.book.side_mid(side_str) if ws.book is not None else None
                return json.dumps(
                    {
                        "ts": now_ms,
                        "px": round(px, 4),
                        "spot_mid": round(tk.mid, 6) if tk is not None else None,
                        "spot_age_ms": max(0, now_ms - tk.recv_ms) if tk is not None else None,
                        "spot_exch_ms": (tk.exch_ms or None) if tk is not None else None,
                        "perp_age_ms": max(0, now_ms - tk_p.recv_ms) if tk_p is not None else None,
                        "xex_age_ms": max(0, now_ms - xex_ts) if xex_ts else None,
                        "book_age_ms": max(0, now_ms - int(ws.book.fetched_ms)) if (ws.book is not None and ws.book.fetched_ms) else None,
                        "s_mid": round(bk_mid, 4) if bk_mid is not None else None,
                    },
                    separators=(",", ":"),
                )
        except Exception:
            return None
        return None

    def _current_deribit_regime_ratio(self, now_ms: int) -> float | None:
        divs = {
            "BTC": self.deribit.get_iv("BTC", now_ms),
            "ETH": self.deribit.get_iv("ETH", now_ms),
        }
        return compute_deribit_regime_ratio(divs, self.vol_multi, self.shapes, now_ms)

    # --- $50 Hard Stop-Loss Guard ---
    async def _trip_global_stop_loss(self, cum_pnl: float, reason: str, now_ms: int) -> None:
        if self.stop_loss_tripped:
            return
        self.stop_loss_tripped = True
        self.paused = True
        self.pause_reason = reason
        lock_payload = {
            "locked": True,
            "mode": self.mode,
            "strategy": STRATEGY_ID,
            "triggered_at_bjt": fmt_bjt(now_ms),
            "triggered_ms": now_ms,
            "cum_realized_pnl_u": round(cum_pnl, 4),
            "max_total_loss_usd": self.cfg.max_total_loss_usd,
            "reason": reason,
        }
        write_stop_loss_lock(self.cfg.stop_loss_lock_path, lock_payload)
        LOG.critical(
            "🛑 [%.0fU 总止损硬停机触发] %s | 累计已实现=%+.2fU <= -%.2fU | 已写入锁定文件 %s，立即全撤挂单并以 exit 0 停机！",
            self.cfg.max_total_loss_usd, reason, cum_pnl, self.cfg.max_total_loss_usd, self.cfg.stop_loss_lock_path,
        )
        with contextlib.suppress(Exception):
            await self.cancel_all_open(f"{self.cfg.max_total_loss_usd:.0f}U总止损停机撤单({cum_pnl:+.2f}U)")
        if self.mode == "live":
            with contextlib.suppress(Exception):
                await self.cleanup_startup_orphan_orders()
        self.refresh_console_snapshot()
        self.stopping.set()

    # --- Live Order Preparation, Submission, Cancellation, Reconciliation ---
    def _prepare_live_order(
        self, ws: WindowState, intent: EntryIntent, now_ms: int
    ) -> tuple[str, dict[str, Any], dict[str, float], EntryIntent, WindowState, int] | None:
        if ws.meta is None:
            return None
        assert self.wallet is not None
        token_id = ws.meta.up_token if intent.side == "up" else ws.meta.down_token
        if not token_id:
            return None
        expiry_sec = order_expiry(ws.end_ms, now_ms)
        try:
            ohash, body, meta = make_post_only_body(
                wallet=self.wallet,
                token_id=token_id,
                price=intent.price,
                shares=intent.shares,
                fee_bps=ws.meta.fee_bps,
                expiration_sec=expiry_sec,
                neg_risk=ws.meta.neg_risk,
                yield_bearing=ws.meta.yield_bearing,
                action="buy",
            )
        except Exception as exc:
            LOG.warning("签名构建失败 (%s %s): %s", ws.slug, intent.side, exc)
            return None

        self.ledger.record_order_prepared(
            order_hash=ohash,
            salt=int(meta["salt"]),
            mode="live",
            strategy=STRATEGY_ID,
            slug=ws.slug,
            market_id=ws.meta.market_id,
            spec_key=ws.spec.key,
            asset=ws.spec.asset,
            tf=ws.spec.tf,
            start_ms=ws.start_ms,
            side=intent.side,
            price=meta["price"],
            shares=meta["shares"],
            notional_u=meta["notional_usd"],
            created_ms=now_ms,
            expiry_ms=expiry_sec * 1000,
            model_p_at_place=intent.model_p_side,
            edge_at_place_c=intent.edge_c,
            placed_bid=intent.placed_bid,
            placed_ask=intent.placed_ask,
            ctx_place_json=intent.ctx_json,
            defer_db=True,
        )
        return ohash, body, meta, intent, ws, now_ms

    async def _submit_live_order(
        self, prepared: tuple[str, dict[str, Any], dict[str, float], EntryIntent, WindowState, int]
    ) -> None:
        ohash, body, meta, intent, ws, now_ms = prepared
        oh_low = ohash.lower()
        t_req = self.now_ms()
        self._inflight_submit_hashes.add(oh_low)

        def _still_sendable() -> str:
            # huice 1.150.0 (LIVE-SEND-AFTER-PAUSE): re-check right inside the HTTP slot before transmitting bytes!
            if self.stopping.is_set():
                return "进程停止中，发出前已拦截"
            if self.stop_loss_tripped:
                return "已触发总止损，发出前已拦截"
            if self.draining:
                return "安全排空(Drain)中，发出前已拦截"
            if self.paused:
                return f"已暂停({self.pause_reason or 'manual'})，发出前已拦截"
            armed_cancel = self._cancel_on_submit.get(oh_low)
            if armed_cancel is not None:
                return f"发出前已触发撤单盾({armed_cancel[1]})"
            if self.windows.get(ws.spec.key) is not ws:
                return "窗口已切换，发出前已拦截"
            if (ws.end_ms - self.now_ms()) < 12_000:
                return "临近窗口收盘，发出前已拦截"
            return ""

        try:
            res = await self.api.create_order(body, before_send=_still_sendable)
            oid = res["order_id"]
            t_done = self.now_ms()
            place_rtt = max(0, t_done - t_req)
            db_row = self.ledger.get_order(oh_low)
            cur_st = str(db_row["status"]) if db_row is not None else "prepared"
            was_hash_cancelled = oh_low in self._hash_cancelled_hashes
            if cur_st == "prepared":
                self.ledger.update_order(
                    oh_low, order_id=oid, status="open", place_rtt_ms=place_rtt, active_ms=t_done,
                    event="open", now_ms=t_done,
                )
            elif db_row is not None and not db_row.get("order_id"):
                self.ledger.update_order(oh_low, order_id=oid, place_rtt_ms=place_rtt, active_ms=t_done, now_ms=t_done)
            if cur_st in TERMINAL_ORDER_STATUSES:
                # Wallet WS already finalized this order (e.g. async rejectedPostOnly arrived ahead of HTTP 201)!
                self._cancel_on_submit.pop(oh_low, None)
                self._clear_replace_link(oh_low)
                return
            if was_hash_cancelled or cur_st == "cancelled_pending_check":
                # Shot 1 (POST /orders/remove-by-hash) already killed this order before POST /orders returned 201!
                self._cancel_on_submit.pop(oh_low, None)
                self._clear_replace_link(oh_low)
                LOG.info(
                    "[LIVE 挂单(在途已哈希抢撤)] #%s %s 买%s %.4f份 @ %.0f¢ ($%.2f | %dms)",
                    oid, ws.spec.key, intent.side.upper(), meta["shares"], meta["price"] * 100,
                    meta["notional_usd"], place_rtt,
                )
                return
            p_bid = getattr(intent, "placed_bid", None)
            if p_bid is not None and meta["price"] > float(p_bid) + 1e-4:
                imp_tag = " [+1¢抢队首]"
            elif p_bid is not None and meta["price"] < float(p_bid) - 1e-4:
                imp_tag = " [-1¢买二占坑]"
            else:
                imp_tag = ""
            LOG.info(
                "[LIVE 挂单] #%s %s 买%s %.4f份 @ %.0f¢%s ($%.2f | edge=%+.1f¢ | left=%.0fs | %dms)",
                oid, ws.spec.key, intent.side.upper(), meta["shares"], meta["price"] * 100, imp_tag,
                meta["notional_usd"], intent.edge_c, (ws.end_ms - now_ms) / 1000.0, place_rtt,
            )
            armed = self._cancel_on_submit.pop(oh_low, None)
            if armed is None and cur_st == "cancelling":
                armed = ("inflight", "在途已标记撤单")
            if armed is not None and cur_st in ("prepared", "cancelling", "open", "unknown"):
                self._clear_replace_link(oh_low)
                src, rsn = armed
                ord_snap = {
                    "order_hash": oh_low,
                    "order_id": oid,
                    "spec_key": ws.spec.key,
                    "slug": ws.slug,
                    "side": intent.side,
                    "price": meta["price"],
                    "shares": meta["shares"],
                    "filled_shares": 0.0,
                    "status": "cancelling",
                }
                self.ledger.update_order(oh_low, inflight_cancel=1, cancel_source=src, cancel_reason=f"{rsn}(在途即撤)")
                await self._cancel_single_live_oid(ord_snap, src, f"{rsn}(在途即撤)", t_done)
            elif oh_low in self._replace_old_by_new:
                # Place-then-cancel: new order got HTTP 201! Wait <=150ms for Wallet WS `orderAccepted` vs
                # async `rejectedPostOnly` (or cancel old immediately when Wallet WS is disconnected).
                self._schedule_replace_fallback_cancel(oh_low)
        except OrderNotSent as err:
            self._cancel_on_submit.pop(oh_low, None)
            self._clear_replace_link(oh_low)
            db_row = self.ledger.get_order(oh_low)
            if db_row is not None and (db_row.get("order_id") or str(db_row["status"]) not in ("prepared", "cancelling")):
                return
            t_abort = self.now_ms()
            self.ledger.update_order(
                oh_low, status="cancelled", cancelled_ms=t_abort, final_checked_ms=t_abort,
                cancel_source="before_send", cancel_reason=str(err), error=str(err),
                event="cancelled", now_ms=t_abort,
            )
            self._refresh_active_keys()
            self._wake_requote(ws.spec.key)
            LOG.info("[LIVE 发单前拦截/未发] %s %s @ %.0f¢: %s", ws.spec.key, intent.side.upper(), meta["price"] * 100, err)
        except OrderRejected as err:
            armed = self._cancel_on_submit.pop(oh_low, None)
            self._clear_replace_link(oh_low)
            db_row = self.ledger.get_order(oh_low)
            if db_row is not None and (db_row.get("order_id") or str(db_row["status"]) not in ("prepared", "cancelling")):
                if armed and db_row.get("order_id") and str(db_row["status"]) in ("open", "cancelling", "unknown"):
                    await self._cancel_single_live_oid(db_row, armed[0], f"{armed[1]}(被拒补撤)", self.now_ms())
                return
            t_rej = self.now_ms()
            rej_src = "rate_limit" if (err.status == 429 or "限流冷却中" in str(err)) else "post_only_reject"
            self.ledger.update_order(
                oh_low, status="rejected", place_rtt_ms=max(0, t_rej - t_req),
                cancel_source=rej_src, error=str(err), event="rejected", now_ms=t_rej,
            )
            if rej_src == "post_only_reject":
                self._handle_post_only_reject(ws.spec.key, intent.side, float(meta["price"]), t_rej)
            else:
                self._apply_cancel_cooldown(ws.spec.key, t_rej, t_rej, source=rej_src, side=intent.side)
            LOG.info("[LIVE 挂单被拒] %s %s @ %.0f¢: %s", ws.spec.key, intent.side.upper(), meta["price"] * 100, err)
        except Exception as err:
            armed = self._cancel_on_submit.pop(oh_low, None)
            rep_err = self._clear_replace_link(oh_low)
            was_hash_cancelled = oh_low in self._hash_cancelled_hashes
            db_row = self.ledger.get_order(oh_low)
            if was_hash_cancelled or (
                db_row is not None and str(db_row["status"]) in (TERMINAL_ORDER_STATUSES | {"cancelled_pending_check"})
            ):
                return
            if db_row is not None and (db_row.get("order_id") or str(db_row["status"]) not in ("prepared", "cancelling")):
                if armed and db_row.get("order_id") and str(db_row["status"]) in ("open", "cancelling", "unknown"):
                    await self._cancel_single_live_oid(db_row, armed[0], f"{armed[1]}(异常补撤)", self.now_ms())
                return
            if armed is None and db_row is not None and str(db_row["status"]) == "cancelling":
                armed = ("inflight", "在途已标记撤单")
            t_err = self.now_ms()
            # huice 1.150.0 rule: HTTP 409 / network timeout MUST stay `unknown` & hold risk cap until reconciled!
            self.ledger.update_order(oh_low, status="unknown", error=str(err), event="unknown", now_ms=t_err)
            LOG.warning("[LIVE 挂单状态未知/保留风控占用] %s hash=%s: %s", ws.spec.key, oh_low[:12], err)
            if rep_err is not None:
                self._fire_deferred_replace_cancel(
                    rep_err[0], rep_err[1], f"{rep_err[2]}(新单超时防双挂撤旧)", rep_err[3], t_err
                )
            if armed is not None and db_row is not None:
                ok_h = await self._cancel_single_live_hash(
                    db_row, armed[0], f"{armed[1]}(超时哈希撤)", self.now_ms(), is_inflight=False
                )
                if ok_h:
                    return
            if armed is not None or self.api.jwt or self.wallet is not None:
                try:
                    row = await self.api.get_order_by_hash(
                        oh_low,
                        priority=True,
                        timeout=self.URGENT_RECONCILE_TIMEOUT_S,
                        connect_timeout=self.URGENT_RECONCILE_CONNECT_S,
                    )
                except Exception:
                    row = None
                if row is not None and db_row is not None:
                    self._apply_live_order_row(db_row, row, self.now_ms())
                    armed_now = armed or self._cancel_on_submit.pop(oh_low, None)
                    after = self.ledger.get_order(oh_low)
                    if (
                        armed_now is not None
                        and after is not None
                        and after.get("order_id")
                        and str(after["status"]) in ("open", "cancelling", "unknown")
                    ):
                        await self._cancel_single_live_oid(
                            after, armed_now[0], f"{armed_now[1]}(超时补撤)", self.now_ms()
                        )
                    elif after is not None and str(after["status"]) == "open":
                        self.dirty_keys.add(ws.spec.key)
                        self.express_event.set()
        finally:
            self._inflight_submit_hashes.discard(oh_low)
            self._hash_cancelled_hashes.discard(oh_low)

    async def _submit_live_batch(
        self, prepared_batch: list[tuple[str, dict[str, Any], dict[str, float], EntryIntent, WindowState, int]]
    ) -> None:
        try:
            if len(prepared_batch) == 1:
                await self._submit_live_order(prepared_batch[0])
            elif len(prepared_batch) > 1:
                await asyncio.gather(*(self._submit_live_order(p) for p in prepared_batch), return_exceptions=True)
        finally:
            for p in prepared_batch:
                oh = p[0].lower()
                self._inflight_submit_hashes.discard(oh)
                self._hash_cancelled_hashes.discard(oh)
                self._cancel_on_submit.pop(oh, None)
            self._refresh_active_keys()

    def _apply_cancel_cooldown(
        self,
        spec_key: str,
        cancel_sent_ms: int,
        cancel_done_ms: int | None = None,
        *,
        source: str = "",
        was_noop: bool = False,
        side: str = "",
    ) -> None:
        # HFT cooldown policy (320 RPS tier):
        # 1) `was_noop=True` (order already off book, possibly filled): enforce 2000ms reconciliation blind lock
        #    until `_reconcile_post_cancel` confirms terminal status so we never double-buy.
        # 2) `post_only_reject`: wait for the next fresh Predict WS book frame (0ms unlock on WS push, 100ms max fallback)
        #    so we never spin against an identical stale WS snapshot.
        # 3) `rate_limit`: PredictApi.cooldown_left() already enforces exchange Retry-After.
        # 4) Defensive shield cancels (`spot/book/perp/xex/dual_ext_shield`): 500ms SAME-SIDE-ONLY shock cooldown so we
        #    don't immediately step back into the 2nd sweep wave, while opposite side & `chase_top` stay 0ms!
        # 5) All non-shield cancels (`chase_top`/`drift`/`ttl`/`edge_decay`): 0ms artificial delay.
        t_ref = cancel_done_ms if cancel_done_ms is not None else cancel_sent_ms
        side_l = side.strip().lower()
        if source:
            self._last_cancel_info[spec_key] = (source, t_ref, side_l)
        if source in SHIELD_CANCEL_SOURCES and side_l in ("up", "down") and SHIELD_SAME_SIDE_COOLDOWN_MS > 0:
            key_s = (spec_key, side_l)
            self._side_shield_cooldown_until_ms[key_s] = max(
                self._side_shield_cooldown_until_ms.get(key_s, 0),
                t_ref + SHIELD_SAME_SIDE_COOLDOWN_MS,
            )
        if was_noop:
            blind = cancel_sent_ms + POST_CANCEL_BLIND_LOCK_MS
            base = (cancel_done_ms + POST_CANCEL_COOLDOWN_MS) if cancel_done_ms is not None else blind
            self._cooldown_until_ms[spec_key] = max(self._cooldown_until_ms.get(spec_key, 0), blind, base)
            return
        if source == "post_only_reject":
            if POST_ONLY_REJECT_FALLBACK_MS > 0:
                self._reject_wait_book_until_ms[spec_key] = max(
                    self._reject_wait_book_until_ms.get(spec_key, 0),
                    t_ref + POST_ONLY_REJECT_FALLBACK_MS,
                )
            return
        if source == "rate_limit":
            return
        if cancel_done_ms is not None:
            cd_ms = NON_SHOCK_CANCEL_COOLDOWN_MS if source in NON_SHOCK_CANCEL_SOURCES else POST_CANCEL_COOLDOWN_MS
            if cd_ms > 0:
                self._cooldown_until_ms[spec_key] = max(
                    self._cooldown_until_ms.get(spec_key, 0),
                    cancel_done_ms + cd_ms,
                )

    def _active_shield_blocked_sides(self, spec_key: str, now_ms: int) -> set[str]:
        out: set[str] = set()
        for side_l in ("up", "down"):
            until = self._side_shield_cooldown_until_ms.get((spec_key, side_l), 0)
            if until > 0:
                if now_ms < until:
                    out.add(side_l)
                else:
                    self._side_shield_cooldown_until_ms.pop((spec_key, side_l), None)
        return out

    def _apply_fill_cooldown(self, spec_key: str, fill_ms: int) -> None:
        if POST_FILL_COOLDOWN_MS > 0:
            self._cooldown_until_ms[spec_key] = max(
                self._cooldown_until_ms.get(spec_key, 0),
                fill_ms + POST_FILL_COOLDOWN_MS,
            )

    def _wake_cancel_retry(self, spec_key: str) -> None:
        if self.stopping.is_set():
            return
        self.dirty_keys.add(spec_key)
        self.express_event.set()

    def _clear_cancel_retry(self, ohash: str) -> None:
        oh = ohash.lower()
        self._cancel_fail_counts.pop(oh, None)
        self._cancel_retry_after_ms.pop(oh, None)

    def _schedule_cancel_retry(self, ohash: str, spec_key: str) -> int:
        oh = ohash.lower()
        now_ms = self.now_ms()
        if len(self._cancel_fail_counts) > 512:
            self._cancel_fail_counts = {
                k: v for k, v in self._cancel_fail_counts.items()
                if self._cancel_retry_after_ms.get(k, 0) > now_ms - 60_000
            }
            self._cancel_retry_after_ms = {
                k: v for k, v in self._cancel_retry_after_ms.items() if k in self._cancel_fail_counts
            }
        fails = self._cancel_fail_counts.get(oh, 0) + 1
        self._cancel_fail_counts[oh] = fails
        delay_ms = (
            self.CANCEL_RETRY_FAST_MS
            if fails <= self.CANCEL_RETRY_FAST_MAX_FAILS
            else self.CANCEL_RETRY_BACKOFF_MS
        )
        self._cancel_retry_after_ms[oh] = now_ms + delay_ms
        try:
            loop = asyncio.get_running_loop()
            loop.call_later(delay_ms / 1000.0, self._wake_cancel_retry, spec_key)
        except RuntimeError:
            self._wake_cancel_retry(spec_key)
        return delay_ms

    def _refresh_active_keys(self) -> None:
        self._active_order_keys = {str(o["spec_key"]) for o in self.ledger.active_orders(self.mode)}

    async def _reconcile_post_cancel(self, order: dict[str, Any], now_ms: int, *, was_noop: bool) -> None:
        ohash = str(order["order_hash"]).lower()
        cur_db = self.ledger.get_order(ohash)
        if cur_db is not None and str(cur_db.get("status") or "") in TERMINAL_ORDER_STATUSES:
            order["status"] = str(cur_db["status"])
            return
        try:
            row = await self.api.get_order_by_hash(
                ohash,
                priority=True,
                timeout=self.URGENT_RECONCILE_TIMEOUT_S,
                connect_timeout=self.URGENT_RECONCILE_CONNECT_S,
            )
        except Exception as err:
            LOG.debug("撤单后即时对账 %s 失败: %s", ohash[:12], err)
            latest = self.ledger.get_order(ohash)
            if latest is not None and str(latest.get("status") or "") in TERMINAL_ORDER_STATUSES:
                order["status"] = str(latest["status"])
                return
            if was_noop:
                self.ledger.update_order(ohash, status="unknown", error=f"noop撤单待核对: {err}", now_ms=now_ms)
                order["status"] = "unknown"
            return
        if row is None:
            latest = self.ledger.get_order(ohash)
            if latest is not None and str(latest.get("status") or "") in TERMINAL_ORDER_STATUSES:
                order["status"] = str(latest["status"])
                return
            if was_noop:
                self.ledger.update_order(ohash, status="unknown", error="noop撤单暂未查到，待对账", now_ms=now_ms)
                order["status"] = "unknown"
            return
        self._apply_live_order_row(order, row, now_ms)
        if was_noop and is_order_final(row, float(order["shares"])):
            spec_key = str(order["spec_key"])
            if POST_FILL_COOLDOWN_MS <= 0:
                self._cooldown_until_ms.pop(spec_key, None)
            filled_after, _, _ = parse_order_fill(row, float(order["shares"]))
            if filled_after <= 1e-6:
                self.ledger.update_order(ohash, status="cancelled_pending_check", reserve_pending_cancel=False, now_ms=now_ms)
            self._refresh_active_keys()
            self._wake_requote(spec_key)

    async def _cancel_single_live_oid(
        self,
        order: dict[str, Any],
        source: str,
        reason: str,
        now_ms: int,
        *,
        ctx_cancel_json: str | None = None,
        held: bool = False,
    ) -> bool:
        ohash = str(order["order_hash"]).lower()
        oid = str(order.get("order_id") or "")
        spec_key = str(order["spec_key"])
        if not oid:
            return False
        if not held:
            # huice 1.150.0 (LIVE-DOUBLE-CANCEL): never fire two concurrent POST /orders/remove for the same oid!
            if oid in self._cancelling_oids:
                return False
            self._cancelling_oids.add(oid)
        t_req = self.now_ms()
        ord_side = str(order.get("side") or "")
        self._apply_cancel_cooldown(spec_key, t_req, source=source, side=ord_side)
        try:
            ans = await self.api.remove_orders([oid])
            removed_s = set(ans["removed"])
            noop_s = set(ans["noop"])
            if oid in (removed_s | noop_s):
                self._clear_cancel_retry(ohash)
                was_noop = oid in noop_s and oid not in removed_s
                t_done = self.now_ms()
                rtt = max(0, t_done - t_req)
                self._apply_cancel_cooldown(spec_key, t_req, t_done, source=source, was_noop=was_noop, side=ord_side)
                db_row = self.ledger.get_order(ohash)
                if db_row is not None and str(db_row.get("status") or "") in TERMINAL_ORDER_STATUSES:
                    order["status"] = str(db_row["status"])
                    # Keep terminal status untouched while preserving cancel HTTP timing for post-fill forensics.
                    self.ledger.update_order(
                        ohash,
                        cancel_sent_ms=(None if db_row.get("cancel_sent_ms") else now_ms),
                        cancel_http_sent_ms=t_req,
                        cancel_rtt_ms=rtt,
                        cancel_ack_type=("noop" if was_noop else "removed"),
                        cancel_source=(None if db_row.get("cancel_source") else source),
                        cancel_reason=(None if db_row.get("cancel_reason") else reason),
                        ctx_cancel_json=(None if db_row.get("ctx_cancel_json") else ctx_cancel_json),
                    )
                    LOG.info(
                        "[LIVE 撤单跳过终态] #%s %s 已为终态 %s（并发同步已落账）",
                        oid, spec_key, db_row["status"],
                    )
                    return True
                self.ledger.update_order(
                    ohash, status="cancelled_pending_check",
                    cancel_sent_ms=(None if (db_row and db_row.get("cancel_sent_ms")) else now_ms),
                    cancel_http_sent_ms=t_req,
                    cancelled_ms=t_done, cancel_rtt_ms=rtt,
                    cancel_ack_type=("noop" if was_noop else "removed"),
                    cancel_source=source, cancel_reason=reason, ctx_cancel_json=ctx_cancel_json,
                    event="cancelled", now_ms=t_done, reserve_pending_cancel=was_noop,
                )
                order["status"] = "cancelled_pending_check"
                order["cancelled_ms"] = t_done
                LOG.info(
                    "[LIVE 撤单确认%s] #%s %s 买%s @ %.0f¢ (%dms) — %s",
                    "/NOOP" if was_noop else "", oid, spec_key, str(order["side"]).upper(),
                    float(order["price"]) * 100, rtt, reason,
                )
                if was_noop:
                    await self._reconcile_post_cancel(order, t_done, was_noop=True)
                else:
                    self._refresh_active_keys()
                    self._wake_requote(spec_key)
                return True
            delay_ms = self._schedule_cancel_retry(ohash, spec_key)
            LOG.warning("[LIVE 撤单未确认，%dms 后快速重试] #%s", delay_ms, oid)
            return False
        except Exception as err:
            delay_ms = self._schedule_cancel_retry(ohash, spec_key)
            LOG.warning("[LIVE 撤单异常，%dms 后快速重试] #%s: %s", delay_ms, oid, err)
            return False
        finally:
            self._cancelling_oids.discard(oid)

    async def _cancel_single_live_hash(
        self,
        order: dict[str, Any],
        source: str,
        reason: str,
        now_ms: int,
        *,
        ctx_cancel_json: str | None = None,
        is_inflight: bool = False,
        held: bool = False,
    ) -> bool:
        """Express hash-based cancel via POST /v1/orders/remove-by-hash (1-RTT kill before order_id is known).

        Returns True ONLY when Predict positively confirms `removed` for this order hash.
        Returns False silently on HTTP 400/404 (e.g. shot arrived ahead of POST /orders) or `noop`/network error,
        NEVER clearing `_cancel_on_submit` so Shot 2 (`remove_orders([oid])`) remains armed as double-insurance.
        """
        ohash = str(order["order_hash"]).lower()
        spec_key = str(order["spec_key"])
        if not ohash:
            return False
        st_pre = self.ledger.non_active_status_fast(ohash)
        if st_pre in (TERMINAL_ORDER_STATUSES | {"cancelled_pending_check"}):
            return True
        if not held:
            if ohash in self._cancelling_hashes:
                return False
            self._cancelling_hashes.add(ohash)
        t_req = self.now_ms()
        try:
            ans = await self.api.remove_orders_by_hash([ohash])
            removed_l = [str(x).lower() for x in (ans.get("removed") or [])]
            if removed_l:
                self._clear_cancel_retry(ohash)
                t_done = self.now_ms()
                rtt = max(0, t_done - t_req)
                if is_inflight:
                    self._hash_cancelled_hashes.add(ohash)
                    self._cancel_on_submit.pop(ohash, None)
                self._apply_cancel_cooldown(
                    spec_key, t_req, t_done, source=source, was_noop=False, side=str(order.get("side") or "")
                )
                db_row = self.ledger.get_order(ohash)
                cur_st = str(db_row.get("status") or "") if db_row is not None else ""
                if cur_st in (TERMINAL_ORDER_STATUSES | {"cancelled_pending_check"}):
                    order["status"] = cur_st
                    if cur_st in TERMINAL_ORDER_STATUSES and db_row is not None and not db_row.get("cancel_http_sent_ms"):
                        self.ledger.update_order(
                            ohash,
                            cancel_http_sent_ms=t_req,
                            cancel_rtt_ms=rtt,
                            cancel_ack_type="removed",
                            cancel_source=(None if db_row.get("cancel_source") else source),
                            cancel_reason=(None if db_row.get("cancel_reason") else reason),
                            ctx_cancel_json=(None if db_row.get("ctx_cancel_json") else ctx_cancel_json),
                        )
                    return True
                tag_rsn = reason if ("哈希" in reason) else (f"{reason}(在途哈希抢撤)" if is_inflight else f"{reason}(哈希撤单)")
                upd_kw: dict[str, Any] = dict(
                    status="cancelled_pending_check",
                    cancel_http_sent_ms=t_req,
                    cancelled_ms=t_done,
                    cancel_rtt_ms=rtt,
                    cancel_ack_type="removed",
                    cancel_source=source,
                    cancel_reason=tag_rsn,
                    ctx_cancel_json=ctx_cancel_json,
                    event="cancelled",
                    now_ms=t_done,
                    reserve_pending_cancel=False,
                )
                if db_row is None or not db_row.get("cancel_sent_ms"):
                    upd_kw["cancel_sent_ms"] = now_ms
                if is_inflight:
                    upd_kw["inflight_cancel"] = 1
                self.ledger.update_order(ohash, **upd_kw)
                order["status"] = "cancelled_pending_check"
                order["cancelled_ms"] = t_done
                LOG.info(
                    "[LIVE 哈希抢撤确认] %s %s 买%s @ %.0f¢ (%dms) — %s",
                    ohash[:12], spec_key, str(order["side"]).upper(),
                    float(order["price"]) * 100, rtt, tag_rsn,
                )
                self._refresh_active_keys()
                self._wake_requote(spec_key)
                return True
            LOG.debug("[LIVE 哈希抢撤未命中(noop/empty，保留二段保底)] %s %s: %s", ohash[:12], spec_key, ans)
            return False
        except Exception as err:
            # Expected when Shot 1 arrives ahead of POST /orders (Predict returns HTTP 400 for not-yet-persisted hash).
            LOG.debug("[LIVE 哈希抢撤未命中(保留二段保底)] %s %s: %s", ohash[:12], spec_key, err)
            return False
        finally:
            if not held:
                self._cancelling_hashes.discard(ohash)

    def _claim_live_cancels_memory(
        self, items: list[tuple[dict[str, Any], str, str, str | None]], now_ms: int
    ) -> tuple[
        list[tuple[dict[str, Any], str, str, str | None]],
        list[tuple[dict[str, Any], str, str, str | None]],
        list[tuple[str, str, str, str | None, int]],
    ]:
        """Ultra-fast (<0.05ms, ZERO SQLite I/O!) in-memory cancel claim so HTTP cancel flies BEFORE disk commit!"""
        if not items:
            return [], [], []
        dedup: list[tuple[dict[str, Any], str, str, str | None]] = []
        seen: set[str] = set()
        for o, src, rsn, cjson in items:
            oh = str(o["order_hash"]).lower()
            if oh in seen:
                continue
            seen.add(oh)
            dedup.append((o, src, rsn, cjson))

        live_with_oid: list[tuple[dict[str, Any], str, str, str | None]] = []
        reconcile_fast: list[tuple[dict[str, Any], str, str, str | None]] = []
        db_updates: list[tuple[str, str, str, str | None, int]] = []

        for o, src, rsn, cjson in dedup:
            oh_c = str(o["order_hash"]).lower()
            oid_c = str(o.get("order_id") or "")
            term_st = self.ledger.terminal_status_fast(oh_c)
            if term_st is not None:
                o["status"] = term_st
                continue
            mem_o = self.ledger.get_active_order_fast(oh_c)
            if mem_o is not None:
                if str(mem_o.get("status") or "") in TERMINAL_ORDER_STATUSES:
                    o["status"] = str(mem_o["status"])
                    continue
                if not oid_c and mem_o.get("order_id"):
                    oid_c = str(mem_o["order_id"])
                    o["order_id"] = oid_c
            elif oh_c not in self._inflight_submit_hashes:
                db_r = self.ledger.get_order(oh_c)
                if db_r is not None and str(db_r.get("status") or "") in TERMINAL_ORDER_STATUSES:
                    o["status"] = str(db_r["status"])
                    continue
            self._bid2_since_ms.pop(oh_c, None)
            self._clear_replace_link(oh_c)
            self._replacing_old_hashes.discard(oh_c)
            self._apply_cancel_cooldown(str(o["spec_key"]), now_ms, source=src, side=str(o.get("side") or ""))
            if oid_c:
                if oid_c in self._cancelling_oids:
                    continue
                self._cancelling_oids.add(oid_c)
                live_with_oid.append((dict(o), src, rsn, cjson))
                o["status"] = "cancelling"
                o["cancel_sent_ms"] = now_ms
                db_updates.append((oh_c, src, rsn, cjson, 0))
            else:
                if oh_c in self._inflight_submit_hashes:
                    self._cancel_on_submit[oh_c] = (src, rsn)
                    o["status"] = "cancelling"
                    o["cancel_sent_ms"] = now_ms
                    if oh_c not in self._cancelling_hashes:
                        self._cancelling_hashes.add(oh_c)
                        reconcile_fast.append((dict(o), src, rsn, cjson))
                    db_updates.append((oh_c, src, f"{rsn}(在途即撤)", cjson, 1))
                else:
                    if oh_c in self._cancelling_hashes:
                        continue
                    self._cancelling_hashes.add(oh_c)
                    o["status"] = "cancelling"
                    o["cancel_sent_ms"] = now_ms
                    reconcile_fast.append((dict(o), src, rsn, cjson))
                    db_updates.append((oh_c, src, rsn, cjson, 0))

        return live_with_oid, reconcile_fast, db_updates

    def _persist_claimed_live_cancels(
        self, db_updates: list[tuple[str, str, str, str | None, int]], now_ms: int
    ) -> None:
        """Persist claimed live cancels to SQLite AFTER HTTP cancel is already flying (guards against fast confirm race)."""
        if not db_updates:
            return
        with self.ledger.batch():
            for oh_c, src, rsn, cjson, inflight_flag in db_updates:
                cur_db = self.ledger.get_order(oh_c)
                if cur_db is not None and str(cur_db.get("status") or "") not in ("prepared", "open", "unknown", "cancelling"):
                    continue
                if inflight_flag:
                    self.ledger.update_order(
                        oh_c, status="cancelling", cancel_sent_ms=now_ms,
                        cancel_source=src, cancel_reason=rsn, ctx_cancel_json=cjson,
                        inflight_cancel=1, error=rsn,
                    )
                else:
                    self.ledger.update_order(
                        oh_c, status="cancelling", cancel_sent_ms=now_ms,
                        cancel_source=src, cancel_reason=rsn, ctx_cancel_json=cjson,
                        error=rsn,
                    )

    def _prepare_live_cancels_locked(
        self, items: list[tuple[dict[str, Any], str, str, str | None]], now_ms: int
    ) -> tuple[list[tuple[dict[str, Any], str, str, str | None]], list[tuple[dict[str, Any], str, str, str | None]]]:
        """Claim cancels and persist immediately (used by ops/drain/stop-loss paths)."""
        live_with_oid, reconcile_fast, db_updates = self._claim_live_cancels_memory(items, now_ms)
        self._persist_claimed_live_cancels(db_updates, now_ms)
        return live_with_oid, reconcile_fast

    async def _execute_live_cancels_http(
        self,
        with_oid: list[tuple[dict[str, Any], str, str, str | None]],
        reconcile_fast: list[tuple[dict[str, Any], str, str, str | None]],
        now_ms: int,
    ) -> None:
        """Network-only cancel execution running OUTSIDE decision_lock with true parallel oid + hash dispatch!"""
        claimed_oids = [str(o.get("order_id") or "") for o, _, _, _ in with_oid if o.get("order_id")]
        claimed_hashes = [str(o["order_hash"]).lower() for o, _, _, _ in reconcile_fast]

        async def _exec_with_oid() -> None:
            if len(with_oid) == 1:
                o0, s0, r0, cj0 = with_oid[0]
                await self._cancel_single_live_oid(o0, s0, r0, now_ms, ctx_cancel_json=cj0, held=True)
                return
            fallback: list[tuple[dict[str, Any], str, str, str | None]] = []
            for start in range(0, len(with_oid), self.CANCEL_BATCH_SIZE):
                chunk = with_oid[start:start + self.CANCEL_BATCH_SIZE]
                oids = [str(o["order_id"]) for o, _, _, _ in chunk]
                t_req = self.now_ms()
                try:
                    ans = await self.api.remove_orders(oids)
                    rm_s, np_s = set(ans["removed"]), set(ans["noop"])
                    done_s = rm_s | np_s
                    t_done = self.now_ms()
                    rtt = max(0, t_done - t_req)
                    confirmed: list[tuple[dict[str, Any], str, str, str | None, bool]] = []
                    for o, src, rsn, cj in chunk:
                        oid_o = str(o["order_id"])
                        if oid_o in done_s:
                            confirmed.append((o, src, rsn, cj, oid_o in np_s and oid_o not in rm_s))
                        else:
                            fallback.append((o, src, rsn, cj))
                    if confirmed:
                        noops_to_check: list[dict[str, Any]] = []
                        with self.ledger.batch():
                            for o, src, rsn, cj, is_np in confirmed:
                                oh_c = str(o["order_hash"]).lower()
                                self._clear_cancel_retry(oh_c)
                                self._apply_cancel_cooldown(
                                    str(o["spec_key"]), t_req, t_done, source=src, was_noop=is_np, side=str(o.get("side") or "")
                                )
                                db_r = self.ledger.get_order(oh_c)
                                if db_r is not None and str(db_r.get("status") or "") in TERMINAL_ORDER_STATUSES:
                                    o["status"] = str(db_r["status"])
                                    self.ledger.update_order(
                                        oh_c,
                                        cancel_sent_ms=(None if db_r.get("cancel_sent_ms") else now_ms),
                                        cancel_http_sent_ms=t_req,
                                        cancel_rtt_ms=rtt,
                                        cancel_ack_type=("noop" if is_np else "removed"),
                                        cancel_source=(None if db_r.get("cancel_source") else src),
                                        cancel_reason=(None if db_r.get("cancel_reason") else rsn),
                                        ctx_cancel_json=(None if db_r.get("ctx_cancel_json") else cj),
                                    )
                                    continue
                                self.ledger.update_order(
                                    oh_c, status="cancelled_pending_check",
                                    cancel_sent_ms=(None if (db_r and db_r.get("cancel_sent_ms")) else now_ms),
                                    cancel_http_sent_ms=t_req, cancelled_ms=t_done, cancel_rtt_ms=rtt,
                                    cancel_ack_type=("noop" if is_np else "removed"),
                                    cancel_source=src, cancel_reason=rsn,
                                    ctx_cancel_json=(cj if cj is not None else (db_r.get("ctx_cancel_json") if db_r else None)),
                                    event="cancelled", now_ms=t_done,
                                    reserve_pending_cancel=is_np,
                                )
                                o["status"] = "cancelled_pending_check"
                                o["cancelled_ms"] = t_done
                                if is_np:
                                    noops_to_check.append(o)
                        LOG.info("[LIVE 批量撤单确认] %d/%d 单 (%dms)", len(confirmed), len(chunk), rtt)
                        self._refresh_active_keys()
                        for o, _, _, _, is_np in confirmed:
                            if not is_np:
                                self._wake_requote(str(o["spec_key"]))
                        if noops_to_check:
                            await asyncio.gather(
                                *(self._reconcile_post_cancel(o, t_done, was_noop=True) for o in noops_to_check),
                                return_exceptions=True,
                            )
                except Exception as err:
                    LOG.warning("[LIVE 批量撤单异常，降级并发逐笔] %d 单: %s", len(chunk), err)
                    fallback.extend(chunk)
            if fallback:
                await asyncio.gather(
                    *(
                        self._cancel_single_live_oid(o, s, r, now_ms, ctx_cancel_json=cj, held=True)
                        for o, s, r, cj in fallback
                    ),
                    return_exceptions=True,
                )

        async def _exec_reconcile_fast() -> None:
            async def _rec_no_oid(ord_row: dict[str, Any], src: str, rsn: str, cjson: str | None) -> None:
                oh = str(ord_row["order_hash"]).lower()
                st_pre = self.ledger.non_active_status_fast(oh)
                if st_pre in (TERMINAL_ORDER_STATUSES | {"cancelled_pending_check"}):
                    return
                is_infl = oh in self._inflight_submit_hashes
                ok_h = await self._cancel_single_live_hash(
                    ord_row, src, rsn, now_ms, ctx_cancel_json=cjson, is_inflight=is_infl, held=True
                )
                if ok_h or is_infl:
                    # Shot 1 either confirmed `removed` (1-RTT kill!) OR was in-flight and missed early (e.g. HTTP 400):
                    # keep `_cancel_on_submit[oh]` ARMED so Shot 2 (`remove_orders([oid])`) finishes on submit return!
                    return
                try:
                    row = await self.api.get_order_by_hash(
                        oh,
                        priority=True,
                        timeout=self.URGENT_RECONCILE_TIMEOUT_S,
                        connect_timeout=self.URGENT_RECONCILE_CONNECT_S,
                    )
                except Exception:
                    self._schedule_cancel_retry(oh, str(ord_row["spec_key"]))
                    return
                if row is not None:
                    self._apply_live_order_row(ord_row, row, now_ms)
                    db_row = self.ledger.get_order(oh)
                    if db_row and db_row.get("order_id") and str(db_row["status"]) in ("open", "cancelling", "unknown"):
                        await self._cancel_single_live_oid(db_row, src, f"{rsn}(核对即撤)", self.now_ms(), ctx_cancel_json=cjson)
                elif now_ms > int(ord_row["expiry_ms"]) + 120_000:
                    self.ledger.update_order(oh, status="not_found", final_checked_ms=now_ms, event="not_found", now_ms=now_ms)

            if len(reconcile_fast) == 1:
                await _rec_no_oid(*reconcile_fast[0])
            else:
                await asyncio.gather(*(_rec_no_oid(*it) for it in reconcile_fast), return_exceptions=True)

        try:
            if with_oid and reconcile_fast:
                # True parallel cancel dispatch: oid-based remove AND hash-based inflight kill fly simultaneously!
                await asyncio.gather(_exec_with_oid(), _exec_reconcile_fast(), return_exceptions=True)
            elif with_oid:
                await _exec_with_oid()
            elif reconcile_fast:
                await _exec_reconcile_fast()
        finally:
            for oid_c in claimed_oids:
                self._cancelling_oids.discard(oid_c)
            for oh_c in claimed_hashes:
                self._cancelling_hashes.discard(oh_c)
            self._refresh_active_keys()

    async def _cancel_live_orders_batch(
        self, items: list[tuple[dict[str, Any], str, str, str | None]], now_ms: int
    ) -> None:
        with_oid, rec_fast = self._prepare_live_cancels_locked(items, now_ms)
        if with_oid or rec_fast:
            await self._execute_live_cancels_http(with_oid, rec_fast, now_ms)

    def _apply_live_order_row(self, order: dict[str, Any], row: dict[str, Any], now_ms: int) -> None:
        ohash = str(order["order_hash"]).lower()
        _, row_oid = extract_order_keys(row)
        oid = row_oid or str(order.get("order_id") or "")
        filled_now, api_status, avg_p = parse_order_fill(row, float(order["shares"]))
        db_row = self.ledger.get_order(ohash)
        cur_status = str(db_row["status"]) if db_row is not None else str(order["status"])
        prev_filled = max(float(order.get("filled_shares") or 0.0), float((db_row or {}).get("filled_shares") or 0.0))
        c_ms = int((db_row or {}).get("cancelled_ms") or order.get("cancelled_ms") or 0)
        delta = filled_now - prev_filled

        mt = self._match_telemetry.pop(ohash, None) if delta > 1e-6 else None
        ws_match_recv = int(mt["ws_match_recv_ms"]) if (mt and mt.get("ws_match_recv_ms") is not None) else None
        exch_match_ms = int(mt["exchange_match_ms"]) if (mt and mt.get("exchange_match_ms") is not None) else None

        with self.ledger.batch():
            if delta > 1e-6:
                fill_px = avg_p if avg_p is not None else float(order["price"])
                ws = self.windows.get(str(order["spec_key"]))
                book_mid = ws.book.side_mid(str(order["side"])) if (ws and ws.slug == order["slug"] and ws.book) else None
                fill_ctx_j = (
                    str(mt["ctx_fill_json"])
                    if (mt and mt.get("ctx_fill_json"))
                    else self._capture_fill_ctx_json(ws, str(order["slug"]), str(order["side"]), fill_px, now_ms)
                )
                self.ledger.record_fill(
                    order_hash=ohash,
                    order_id=oid,
                    mode="live",
                    strategy=STRATEGY_ID,
                    slug=str(order["slug"]),
                    spec_key=str(order["spec_key"]),
                    asset=str(order["asset"]),
                    tf=str(order["tf"]),
                    side=str(order["side"]),
                    fill_ms=now_ms,
                    shares=delta,
                    price=fill_px,
                    source=f"predict_api:{api_status}",
                    place_rtt_ms=order.get("place_rtt_ms"),
                    fill_book_mid=book_mid,
                    ctx_json=str(order.get("ctx_place_json") or "{}"),
                    fee_u=0.0,
                    ctx_fill_json=fill_ctx_j,
                    match_ms=ws_match_recv or now_ms,
                    ws_match_recv_ms=ws_match_recv,
                    exchange_match_ms=exch_match_ms,
                )
                self._apply_fill_cooldown(str(order["spec_key"]), now_ms)
                LOG.info(
                    "[LIVE 真实成交] #%s %s 买%s +%.4f份 (累计 %.4f/%.4f) @ %.4f",
                    oid, order["spec_key"], str(order["side"]).upper(), delta, filled_now, float(order["shares"]), fill_px,
                )

            new_status = cur_status
            final_checked = None
            if cur_status in ("final", "filled", "cancelled", "rejected", "not_found"):
                new_status = cur_status
            elif cur_status == "cancelled_pending_check":
                exp_ms = int((db_row or {}).get("expiry_ms") or order.get("expiry_ms") or 0)
                if filled_now >= float(order["shares"]) - 1e-6:
                    new_status = "filled"
                    final_checked = now_ms
                elif is_order_final(row, float(order["shares"])) and c_ms > 0 and (now_ms - c_ms) >= LATE_FILL_MS:
                    new_status = "final"
                    final_checked = now_ms
                elif exp_ms > 0 and now_ms > exp_ms + 120_000:
                    new_status = "final"
                    final_checked = now_ms
                elif api_status in OPEN_STATUSES and c_ms > 0 and (now_ms - c_ms) >= 5_000:
                    new_status = "open"
                    LOG.warning(
                        "[LIVE 撤单后仍显示OPEN，恢复跟踪补撤] #%s %s status=%s",
                        oid, order["spec_key"], api_status,
                    )
            elif is_order_final(row, float(order["shares"])):
                new_status = "filled" if filled_now >= float(order["shares"]) - 1e-6 else "final"
                final_checked = now_ms
            elif cur_status in ("prepared", "unknown") and oid:
                new_status = "open"

            self.ledger.update_order(
                ohash, order_id=oid or None, status=new_status,
                filled_shares=max(prev_filled, filled_now), avg_fill_price=avg_p,
                ws_match_recv_ms=(None if (db_row and db_row.get("ws_match_recv_ms")) else ws_match_recv),
                exchange_match_ms=(None if (db_row and db_row.get("exchange_match_ms")) else exch_match_ms),
                final_checked_ms=final_checked,
                event="reconciled" if (new_status != cur_status or delta > 1e-6) else "",
                now_ms=now_ms,
            )
            if new_status in TERMINAL_ORDER_STATUSES:
                self._clear_cancel_retry(ohash)
                self._match_telemetry.pop(ohash, None)
                self._bid2_since_ms.pop(ohash, None)
                self._matching_hashes.pop(ohash, None)
                self._replacing_old_hashes.discard(ohash)

    async def _reconcile_live_order(
        self, order: dict[str, Any], now_ms: int, *, open_list_complete: bool = False
    ) -> None:
        ohash = str(order["order_hash"]).lower()
        try:
            row = await self.api.get_order_by_hash(ohash, timeout=1.5, connect_timeout=0.5)
        except Exception as err:
            LOG.debug("查询订单 %s 失败: %s", ohash[:12], err)
            return
        if row is None:
            st_cur = str(order.get("status") or "")
            c_ms = int(order.get("cancelled_ms") or 0)
            if st_cur == "cancelled_pending_check" and c_ms > 0 and (now_ms - c_ms) >= LATE_FILL_MS:
                self._order_404_state.pop(ohash, None)
                self.ledger.update_order(ohash, status="final", final_checked_ms=now_ms, event="reconciled", now_ms=now_ms)
            elif now_ms > int(order["expiry_ms"]) + 120_000:
                self._order_404_state.pop(ohash, None)
                self.ledger.update_order(ohash, status="not_found", final_checked_ms=now_ms, event="not_found", now_ms=now_ms)
            elif (
                open_list_complete
                and not order.get("order_id")
                and ohash not in self._inflight_submit_hashes
                and st_cur in ("prepared", "unknown", "cancelling")
            ):
                # Predict NEVER returns 404 for a filled/cancelled order that existed on its engine.
                # After >=6 consecutive 404s across >=15s (and >=20s since creation) + absent from complete OPEN list,
                # confirm unsent and release the market slot so a transient timeout cannot freeze a coin for 15 minutes!
                cnt, first_ms = self._order_404_state.get(ohash, (0, now_ms))
                cnt += 1
                self._order_404_state[ohash] = (cnt, first_ms)
                age_ms = now_ms - int(order.get("created_ms") or now_ms)
                if (
                    cnt >= self.UNKNOWN_404_MIN_CHECKS
                    and (now_ms - first_ms) >= self.UNKNOWN_404_SPAN_MS
                    and age_ms >= self.UNKNOWN_404_MIN_AGE_MS
                ):
                    self._order_404_state.pop(ohash, None)
                    self.ledger.update_order(
                        ohash, status="not_found", final_checked_ms=now_ms,
                        error=f"连续{cnt}次404确认交易所未收到该单(自动释放)",
                        event="not_found", now_ms=now_ms,
                    )
                    LOG.warning(
                        "[LIVE 未知单404自动释放] %s hash=%s 连续%d次404(%.1fs)且开放列表无此单，确认未入簿并释放槽位",
                        order["spec_key"], ohash[:12], cnt, (now_ms - first_ms) / 1000.0,
                    )
            return
        self._order_404_state.pop(ohash, None)
        self._apply_live_order_row(order, row, now_ms)

    async def cleanup_startup_orphan_orders(self) -> dict[str, int]:
        """Cancel any leftover open orders on Predict account on startup / emergency stop."""
        if self.mode != "live":
            return {"found": 0, "cancelled": 0}
        try:
            rows, _ = await self.api.get_open_orders()
        except Exception as err:
            LOG.warning("[孤儿单清理] 读取交易所开放挂单失败: %s", err)
            return {"found": 0, "cancelled": 0}
        ids: list[str] = []
        for r in rows:
            _, oid = extract_order_keys(r)
            if oid:
                ids.append(oid)
        if not ids:
            return {"found": 0, "cancelled": 0}
        cancelled = 0
        for i in range(0, len(ids), self.CANCEL_BATCH_SIZE):
            chunk = ids[i:i + self.CANCEL_BATCH_SIZE]
            try:
                ans = await self.api.remove_orders(chunk)
                cancelled += len(set(ans["removed"]) | set(ans["noop"]))
            except Exception as err:
                LOG.warning("[孤儿单清理] 撤单失败: %s", err)
        LOG.info("[孤儿单清理] 发现=%d 已撤=%d", len(ids), cancelled)
        return {"found": len(ids), "cancelled": cancelled}

    async def cancel_all_open(self, reason: str) -> int:
        # Hold decision_lock ONLY for <0.3ms pure-CPU cancel prep; execute live HTTP OUTSIDE lock!
        async with self.decision_lock:
            now_ms = self.now_ms()
            active = self.ledger.active_orders(self.mode)
            if not active:
                return 0
            if self.mode == "paper":
                with self.ledger.batch():
                    for o in active:
                        self.ledger.update_order(
                            str(o["order_hash"]), status="cancelled", cancel_sent_ms=now_ms, cancelled_ms=now_ms,
                            cancel_source="ops", cancel_reason=reason, error=reason, event="cancelled", now_ms=now_ms,
                        )
                self._refresh_active_keys()
                return len(active)
            items = [(o, "ops", reason, None) for o in active]
            with_oid, rec_fast = self._prepare_live_cancels_locked(items, now_ms)
            count = len(active)
        if with_oid or rec_fast:
            await self._execute_live_cancels_http(with_oid, rec_fast, now_ms)
        else:
            self._refresh_active_keys()
        return count

    # --- Paper Strict-Cross Fill Simulator (for safe MODE=paper verification) ---
    def _paper_check_fills(self, ws: WindowState, orders: list[dict[str, Any]], now_ms: int) -> None:
        if ws.book is None:
            return
        for o in orders:
            if o["status"] != "open":
                continue
            s = 1 if str(o["side"]) == "up" else -1
            sb, sa, sm, _ = side_book(ws.book, s)
            if sb <= 0.0 or sa <= 0.0:
                continue
            px = float(o["price"])
            placed_bid = float(o.get("placed_bid") or px)
            placed_ask = float(o.get("placed_ask") or sa)
            ref_bid = min(px, placed_bid)
            bid_dropped = sb < ref_bid - 1e-6
            book_moved_down = (sm <= px + 0.005 + 1e-6) and (sa <= placed_ask + 1e-6)
            if (sa <= px + 1e-6) or (bid_dropped and book_moved_down):
                oh = str(o["order_hash"]).lower()
                sh = float(o["shares"])
                self.ledger.record_fill(
                    order_hash=oh, order_id=str(o.get("order_id") or ""), mode="paper",
                    strategy=STRATEGY_ID, slug=ws.slug, spec_key=ws.spec.key, asset=ws.spec.asset,
                    tf=ws.spec.tf, side=str(o["side"]), fill_ms=now_ms, shares=sh, price=px,
                    source="paper_strict_cross", place_rtt_ms=0, fill_book_mid=sm,
                    ctx_json=str(o.get("ctx_place_json") or "{}"), fee_u=0.0,
                )
                self.ledger.update_order(
                    oh, status="filled", filled_shares=sh, avg_fill_price=px,
                    final_checked_ms=now_ms, event="filled", now_ms=now_ms,
                )
                o["status"] = "filled"
                self._apply_fill_cooldown(ws.spec.key, now_ms)
                LOG.info("[PAPER 成交] %s 买%s %.4f份 @ %.0f¢ (mid=%.1f¢)", ws.spec.key, str(o["side"]).upper(), sh, px * 100, sm * 100)

    # --- Core Millisecond Decision Step ---
    async def step_keys(
        self,
        keys: list[str],
        *,
        allow_place: bool = True,
        book_dirty_keys: set[str] | None = None,
        force_entry_keys: set[str] | None = None,
        wait_submits: bool = True,
    ) -> None:
        book_dirty = book_dirty_keys or set()
        force_entries = force_entry_keys or set()
        live_prepared: list[tuple[str, dict[str, Any], dict[str, float], EntryIntent, WindowState, int]] = []
        ptc_prepared: list[tuple[str, dict[str, Any], dict[str, float], EntryIntent, WindowState, int]] = []
        live_cancels_oid: list[tuple[dict[str, Any], str, str, str | None]] = []
        live_cancels_rec: list[tuple[dict[str, Any], str, str, str | None]] = []
        live_cancel_db_updates: list[tuple[str, str, str, str | None, int]] = []
        cancel_now_ms: int = 0
        stop_loss_trigger: tuple[float, str, int] | None = None
        key_ctx_deferred: list[tuple[str, WindowState, MarketContext | None, float | None]] = []
        cum_pnl_deferred: float = 0.0
        deferred_phase3 = False

        # ZERO awaits inside decision_lock: pure-CPU sub-millisecond critical section!
        async with self.decision_lock:
            now_ms = self.now_ms()
            cancel_now_ms = now_ms
            cum_pnl = self.ledger.cumulative_realized_pnl(self.mode)
            cum_pnl_deferred = cum_pnl
            if cum_pnl <= -self.cfg.max_total_loss_usd:
                stop_loss_trigger = (cum_pnl, f"累计已实现亏损触发-{self.cfg.max_total_loss_usd:.0f}U总止损线", now_ms)
            else:
                active_slugs = {ws.slug for ws in self.windows.values()}
                active_all = self.ledger.active_orders(self.mode)
                active_hashes = {str(o["order_hash"]).lower() for o in active_all}
                if self._bid2_since_ms:
                    for stale_h in list(self._bid2_since_ms):
                        if stale_h not in active_hashes:
                            self._bid2_since_ms.pop(stale_h, None)
                if self._matching_hashes:
                    for stale_h in list(self._matching_hashes):
                        if stale_h not in active_hashes:
                            self._matching_hashes.pop(stale_h, None)
                by_slug: dict[str, list[dict[str, Any]]] = {}
                for o in active_all:
                    by_slug.setdefault(str(o["slug"]), []).append(o)

                cancel_batch: list[tuple[dict[str, Any], str, str, str | None]] = []
                # Cancel any order belonging to a rolled-over window (respecting 2s cancelling throttle!)
                for slug, orders in by_slug.items():
                    if slug not in active_slugs:
                        for o in orders:
                            st = str(o["status"])
                            if st not in ("prepared", "open", "unknown", "cancelling"):
                                continue
                            if st == "cancelling":
                                if self.mode == "live":
                                    oh_low = str(o["order_hash"]).lower()
                                    if not o.get("order_id") and oh_low in self._inflight_submit_hashes:
                                        continue
                                    if now_ms - int(o.get("cancel_sent_ms") or 0) < 2_000:
                                        continue
                                else:
                                    continue
                            cancel_batch.append((o, "window_end", "窗口已切换，清理旧单", None))

                deribit_regime = self._current_deribit_regime_ratio(now_ms)
                key_ctx: list[tuple[str, WindowState, MarketContext | None, float | None]] = []

                # Phase 1: Pure-CPU cancel shield evaluation across all dirty markets (<0.5ms)
                for key in keys:
                    ws = self.windows.get(key)
                    if ws is None:
                        continue
                    ctx = self._build_market_context(ws, now_ms, deribit_regime)
                    p_up = compute_v5e_p_up(ctx, now_ms) if ctx is not None else None
                    key_ctx.append((key, ws, ctx, p_up))
                    self._update_window_telemetry(ws, ctx, p_up, now_ms)

                    slug_orders = by_slug.get(ws.slug, [])
                    if self.mode == "paper" and slug_orders:
                        with self.ledger.batch():
                            self._paper_check_fills(ws, slug_orders, now_ms)

                    for o in slug_orders:
                        st = str(o["status"])
                        if st not in ("prepared", "open", "unknown", "cancelling"):
                            continue
                        if st == "cancelling":
                            if self.mode == "live":
                                oh_low = str(o["order_hash"]).lower()
                                oid_cur = str(o.get("order_id") or "")
                                if not oid_cur and oh_low in self._inflight_submit_hashes:
                                    continue
                                # In-flight cancel HTTP stays guarded by 2s; if previous cancel attempt already failed
                                # (no longer in _cancelling_oids / _cancelling_hashes), retry after 25ms (150ms after 3 fails)!
                                inflight_c = (oid_cur in self._cancelling_oids) or (oh_low in self._cancelling_hashes)
                                if inflight_c:
                                    ready_retry = (now_ms - int(o.get("cancel_sent_ms") or 0)) >= 2_000
                                else:
                                    retry_after = self._cancel_retry_after_ms.get(oh_low, 0)
                                    if retry_after > 0:
                                        ready_retry = now_ms >= retry_after
                                    else:
                                        ready_retry = (now_ms - int(o.get("cancel_sent_ms") or 0)) >= self.CANCEL_RETRY_FAST_MS
                                if ready_retry:
                                    orig_src = str(o.get("cancel_source") or "retry")
                                    retry_rsn = "撤单失败快速重试" if not inflight_c else "撤单超时重试"
                                    cancel_batch.append((o, orig_src, retry_rsn, o.get("ctx_cancel_json")))
                            continue
                        # Only drain / stop-loss force-cancels resting orders; `pause` only blocks NEW entries!
                        if self.draining or self.stop_loss_tripped:
                            rsn = "安全排空(Drain)撤单" if self.draining else (self.pause_reason or "总止损停机撤单")
                            cancel_batch.append((o, "ops", rsn, None))
                            continue
                        # Suppress wasted HTTP cancels while Wallet WS confirmed on-chain matching (<5s fail-safe TTL).
                        oh_m = str(o["order_hash"]).lower()
                        match_since = self._matching_hashes.get(oh_m)
                        if match_since is not None:
                            if (now_ms - match_since) < self.MATCHING_CANCEL_SUPPRESS_MS:
                                continue
                            self._matching_hashes.pop(oh_m, None)
                        if ctx is None:
                            # Failsafe cancels that MUST execute even when ctx is None (e.g. Spot WS blip)!
                            left_s_ws = (ws.end_ms - now_ms) / 1000.0
                            if left_s_ws < 12.0:
                                cancel_batch.append((o, "window_end", f"临近窗口收盘({left_s_ws:.1f}s)", None))
                                continue
                            age_ms_ord = now_ms - int(o.get("created_ms") or now_ms)
                            if age_ms_ord >= TTL_MS:
                                cancel_batch.append((o, "ttl", f"挂单达固定{TTL_MS // 1000}s TTL超龄({age_ms_ord / 1000.0:.1f}s)", None))
                                continue
                            tk_now = self.spot.ticks.get(ws.spec.symbol)
                            spot_stale = (tk_now is None) or (now_ms - tk_now.recv_ms > 5_000)
                            book_stale = (ws.book is None) or (ws.book.age_ms(now_ms) > 15_000)
                            if spot_stale or book_stale:
                                cancel_batch.append((o, "stale_feed", "行情/盘口断流保护撤单", None))
                            continue
                        walls_c = self._active_post_only_walls(key, now_ms) if self.mode == "live" else {}
                        oh_low = str(o["order_hash"]).lower()
                        s_sign = 1 if str(o["side"]) == "up" else -1
                        b2_since: int | None = None
                        if ctx.book is not None:
                            sb_cur, _, _, _ = side_book(ctx.book, s_sign)
                            if sb_cur >= float(o["price"]) + 0.01 - 1e-6:
                                b2_since = self._bid2_since_ms.setdefault(oh_low, now_ms)
                            else:
                                self._bid2_since_ms.pop(oh_low, None)
                        sig: CancelSignal | None = evaluate_v5e_cancel(
                            o,
                            ctx,
                            now_ms,
                            p_up,
                            is_book_event=(key in book_dirty),
                            post_only_wall_px=walls_c.get(str(o["side"])),
                            allow_cross_ask_probe=(self.mode == "live"),
                            bid2_since_ms=b2_since,
                        )
                        if sig is not None:
                            # While a place-then-cancel replacement is already in-flight/confirming for this order,
                            # suppress duplicate chase_top / bid2 grace cancels, while ALL shock shields & hard cancels still fire at 0ms!
                            if oh_low in self._replacing_old_hashes and not sig.shock and (
                                sig.source == "chase_top" or "买二滞留超时" in sig.reason
                            ):
                                continue
                            cjson = build_feature_snapshot_json(ctx, now_ms, p_up, s_sign, float(o["price"]))
                            ptc_prep = None
                            if (
                                self.mode == "live"
                                and (allow_place or key in force_entries)
                                and sig.source == "chase_top"
                                and sig.replace_price is not None
                                and len(slug_orders) == 1
                            ):
                                ptc_prep = self._try_prepare_place_then_cancel_locked(
                                    ws, o, sig, ctx, p_up, now_ms, cum_pnl, cjson
                                )
                            if ptc_prep is not None:
                                ptc_prepared.append(ptc_prep)
                            else:
                                cancel_batch.append((o, sig.source, sig.reason, cjson))

                # Phase 2: Express-First live cancel claim (ZERO SQLite commit & ZERO Phase-3 signing before HTTP flies!)
                if cancel_batch:
                    if self.mode == "live":
                        live_cancels_oid, live_cancels_rec, live_cancel_db_updates = self._claim_live_cancels_memory(
                            cancel_batch, now_ms
                        )
                        if live_cancels_oid or live_cancels_rec:
                            # Defer SQLite commit & Phase 3 entry signing until AFTER cancel HTTP is dispatched on the wire!
                            key_ctx_deferred = key_ctx
                            deferred_phase3 = True
                        elif live_cancel_db_updates:
                            self._persist_claimed_live_cancels(live_cancel_db_updates, now_ms)
                            live_cancel_db_updates = []
                    else:
                        with self.ledger.batch():
                            for o, src, rsn, cjson in cancel_batch:
                                self._apply_cancel_cooldown(str(o["spec_key"]), now_ms, now_ms, source=src, side=str(o.get("side") or ""))
                                self.ledger.update_order(
                                    str(o["order_hash"]), status="cancelled", cancel_sent_ms=now_ms,
                                    cancel_http_sent_ms=now_ms, cancelled_ms=now_ms, cancel_rtt_ms=0,
                                    cancel_ack_type="removed", cancel_source=src,
                                    cancel_reason=rsn, ctx_cancel_json=cjson, error=rsn,
                                    event="cancelled", now_ms=now_ms,
                                )
                                LOG.info("[PAPER 撤单] %s 买%s @ %.0f¢ — %s", o["spec_key"], str(o["side"]).upper(), float(o["price"]) * 100, rsn)

                if not deferred_phase3:
                    # Phase 3: Budget-checked order preparation inside decision_lock (when no urgent live cancel preempted)
                    can_place = (
                        (allow_place or bool(force_entries))
                        and not self.paused
                        and not self.draining
                        and not self.stop_loss_tripped
                        and (self.mode != "live" or self.api.cooldown_left(is_cancel=False) <= 0.0)
                    )
                    if can_place:
                        live_prepared = self._prepare_phase3_entries_locked(
                            key_ctx, now_ms, cum_pnl, allow_place=allow_place, force_entries=force_entries
                        )
                    self._refresh_active_keys()

        if stop_loss_trigger is not None:
            await self._trip_global_stop_loss(*stop_loss_trigger)
            return

        # Express-First: launch live cancels on `_cancel_pool` BEFORE SQLite commit & BEFORE Phase 3 EIP-712 signing!
        ctask: asyncio.Task[Any] | None = None
        if live_cancels_oid or live_cancels_rec:
            ctask = asyncio.create_task(
                self._execute_live_cancels_http(live_cancels_oid, live_cancels_rec, cancel_now_ms),
                name="v5e-live-cancel",
            )
            self._inflight_cancels.add(ctask)
            ctask.add_done_callback(self._inflight_cancels.discard)
            # Yield enough loop ticks so `_remove_hedged`'s `primary` task hands POST /orders/remove (or /remove-by-hash)
            # to `_cancel_pool` BEFORE SQLite commit and deferred Phase 3 run!
            await asyncio.sleep(0)
            await asyncio.sleep(0)
            if (live_cancels_oid and live_cancels_rec) or len(live_cancels_rec) > 1:
                await asyncio.sleep(0)
            if live_cancel_db_updates:
                self._persist_claimed_live_cancels(live_cancel_db_updates, cancel_now_ms)
            if wait_submits:
                await ctask

        if deferred_phase3:
            async with self.decision_lock:
                can_place = (
                    (allow_place or bool(force_entries))
                    and not self.paused
                    and not self.draining
                    and not self.stop_loss_tripped
                    and (self.mode != "live" or self.api.cooldown_left(is_cancel=False) <= 0.0)
                )
                if can_place:
                    live_prepared = self._prepare_phase3_entries_locked(
                        key_ctx_deferred, self.now_ms(), cum_pnl_deferred,
                        allow_place=allow_place, force_entries=force_entries,
                    )
                self._refresh_active_keys()

        if ptc_prepared:
            live_prepared = ptc_prepared + live_prepared

        if live_prepared:
            staged_hashes = [p[0].lower() for p in live_prepared]
            task = asyncio.create_task(self._submit_live_batch(live_prepared), name="v5e-live-submit")
            self._inflight_submits.add(task)
            task.add_done_callback(self._inflight_submits.discard)
            # Express-First Place: yield so POST /orders enters `_write_pool` BEFORE SQLite INSERT + WAL commit!
            await asyncio.sleep(0)
            if len(live_prepared) > 1:
                await asyncio.sleep(0)
            self.ledger.flush_pending_order_inserts(staged_hashes)
            if wait_submits:
                await task

    def _try_prepare_place_then_cancel_locked(
        self,
        ws: WindowState,
        old_order: dict[str, Any],
        sig: CancelSignal,
        ctx: MarketContext,
        p_up: float | None,
        now_p: int,
        cum_pnl: float,
        cjson: str | None,
    ) -> tuple[str, dict[str, Any], dict[str, float], EntryIntent, WindowState, int] | None:
        """Zero-cancel-wait place-then-cancel for chase_top leapfrog (strictly bounded by Risk Cage & same-side!)."""
        if (
            self.mode != "live"
            or self.wallet is None
            or ws.meta is None
            or self.windows.get(ws.spec.key) is not ws
            or self.paused
            or self.draining
            or self.stop_loss_tripped
            or self.api.cooldown_left(is_cancel=False) > 0.0
        ):
            return None
        if str(old_order.get("status") or "") != "open" or not old_order.get("order_id"):
            return None
        old_hash = str(old_order["order_hash"]).lower()
        if old_hash in self._replacing_old_hashes:
            return None
        st_u = (ws.meta.status or "").strip().upper()
        tr_u = (ws.meta.trading_status or "").strip().upper()
        if (
            st_u in CLOSED_MARKET_STATUSES
            or tr_u in NON_OPEN_TRADING_STATUSES
            or ws.meta.resolved_outcome is not None
        ):
            return None
        key = ws.spec.key
        if now_p < self._cooldown_until_ms.get(key, 0):
            return None
        lim = self.cfg.limit_for(ws.spec.asset)
        m_fills = self.ledger.market_fill_count(ws.slug, "live")
        # Require >= 2 remaining fill slots so even a rare worst-case overlap fill NEVER breaches `max_fills`!
        if (m_fills + 1) >= lim.max_fills:
            return None
        walls_e = self._active_post_only_walls(key, now_p)
        blocked_sides_e = self._active_shield_blocked_sides(key, now_p)
        # Note: `old_order` is STILL open in ledger, so `market_risk_usd` / `slot_risk_usd` / `unsettled_risk_usd`
        # ALREADY include `old_order`'s notional -> `evaluate_v5e_entry` enforces Risk Cage on BOTH orders combined!
        intent, _ = evaluate_v5e_entry(
            self.cfg,
            ctx,
            now_p,
            market_fill_count=m_fills,
            market_risk_usd=self.ledger.market_risk_usd(ws.slug, "live", now_ms=now_p),
            slot_risk_usd=self.ledger.slot_risk_usd(ws.start_ms, "live", now_ms=now_p),
            unsettled_risk_usd=self.ledger.unsettled_risk_usd("live", now_ms=now_p),
            cum_realized_pnl=cum_pnl,
            p_up=p_up,
            post_only_walls=walls_e,
            allow_cross_ask_probe=True,
            blocked_sides=blocked_sides_e,
            place_extra={"prev_cancel_src": "chase_top_ptc", "replace_of": old_hash[:12]},
        )
        if intent is None:
            return None
        # Strictly same-side (zero self-trade risk!), strictly higher than old order, and exact match to `sig.replace_price`!
        if (
            intent.side != str(old_order["side"])
            or intent.price < float(old_order["price"]) + 0.01 - 1e-6
            or (sig.replace_price is not None and abs(intent.price - float(sig.replace_price)) > 1e-4)
        ):
            return None
        prep = self._prepare_live_order(ws, intent, now_p)
        if prep is None:
            return None
        new_hash = prep[0].lower()
        self._replace_old_by_new[new_hash] = (dict(old_order), sig.source, sig.reason, cjson)
        self._replacing_old_hashes.add(old_hash)
        self._inflight_submit_hashes.add(new_hash)
        self._last_entry_ms[key] = now_p
        self._last_entry_spot_mid[ctx.symbol] = ctx.spot_mid
        return prep

    def _prepare_phase3_entries_locked(
        self,
        key_ctx: list[tuple[str, WindowState, MarketContext | None, float | None]],
        now_p: int,
        cum_pnl: float,
        *,
        allow_place: bool,
        force_entries: set[str],
    ) -> list[tuple[str, dict[str, Any], dict[str, float], EntryIntent, WindowState, int]]:
        live_prepared: list[tuple[str, dict[str, Any], dict[str, float], EntryIntent, WindowState, int]] = []
        with self.ledger.batch():
            for key, ws, ctx, p_up in key_ctx:
                is_forced = key in force_entries
                if not allow_place and not is_forced:
                    continue
                if ws.meta is None or self.windows.get(key) is not ws:
                    continue
                # huice 1.150.0: never quote a closed/paused/resolved market
                st_u = (ws.meta.status or "").strip().upper()
                tr_u = (ws.meta.trading_status or "").strip().upper()
                if (
                    st_u in CLOSED_MARKET_STATUSES
                    or tr_u in NON_OPEN_TRADING_STATUSES
                    or ws.meta.resolved_outcome is not None
                ):
                    ws.last_status_note = f"市场非开盘态({st_u or '?'}/{tr_u or '?'})"
                    continue
                if now_p < self._cooldown_until_ms.get(key, 0):
                    ws.last_status_note = f"noop对账锁({(self._cooldown_until_ms[key]-now_p)/1000:.1f}s)"
                    continue
                if now_p < self._reject_wait_book_until_ms.get(key, 0):
                    ws.last_status_note = "等新盘口帧"
                    continue
                if not is_forced and ENTRY_THROTTLE_MS > 0 and now_p - self._last_entry_ms.get(key, 0) < ENTRY_THROTTLE_MS:
                    continue
                # Single active order slot per market (identical to shadow_lab.py!)
                if any(o["slug"] == ws.slug for o in self.ledger.active_orders(self.mode)):
                    continue
                if ctx is None:
                    ws.last_status_note = "行情/波动率预热中"
                    continue
                self._last_entry_ms[key] = now_p
                self._last_entry_spot_mid[ctx.symbol] = ctx.spot_mid
                walls_e = self._active_post_only_walls(key, now_p) if self.mode == "live" else {}
                blocked_sides_e = self._active_shield_blocked_sides(key, now_p)
                prev_ci = self._last_cancel_info.get(key)
                place_extra_e: dict[str, Any] | None = None
                if prev_ci is not None:
                    place_extra_e = {
                        "prev_cancel_src": prev_ci[0],
                        "prev_cancel_gap_ms": max(0, now_p - prev_ci[1]),
                        "prev_cancel_side": prev_ci[2],
                    }
                intent, note = evaluate_v5e_entry(
                    self.cfg,
                    ctx,
                    now_p,
                    market_fill_count=self.ledger.market_fill_count(ws.slug, self.mode),
                    market_risk_usd=self.ledger.market_risk_usd(ws.slug, self.mode, now_ms=now_p),
                    slot_risk_usd=self.ledger.slot_risk_usd(ws.start_ms, self.mode, now_ms=now_p),
                    unsettled_risk_usd=self.ledger.unsettled_risk_usd(self.mode, now_ms=now_p),
                    cum_realized_pnl=cum_pnl,
                    p_up=p_up,
                    post_only_walls=walls_e,
                    allow_cross_ask_probe=(self.mode == "live"),
                    blocked_sides=blocked_sides_e,
                    place_extra=place_extra_e,
                )
                ws.last_status_note = note
                if intent is None:
                    continue
                if self.mode == "paper":
                    self._paper_seq += 1
                    raw_id = f"paper:{ws.slug}:{intent.side}:{intent.price:.2f}:{now_p}:{self._paper_seq}"
                    ohash = "0x" + hashlib.sha256(raw_id.encode()).hexdigest()
                    exp_ms = order_expiry(ws.end_ms, now_p) * 1000
                    self.ledger.record_order_prepared(
                        order_hash=ohash, salt=self._paper_seq, mode="paper", strategy=STRATEGY_ID,
                        slug=ws.slug, market_id=ws.meta.market_id, spec_key=ws.spec.key,
                        asset=ws.spec.asset, tf=ws.spec.tf, start_ms=ws.start_ms, side=intent.side,
                        price=intent.price, shares=intent.shares, notional_u=intent.notional_u,
                        created_ms=now_p, expiry_ms=exp_ms, model_p_at_place=intent.model_p_side,
                        edge_at_place_c=intent.edge_c, placed_bid=intent.placed_bid,
                        placed_ask=intent.placed_ask, ctx_place_json=intent.ctx_json,
                    )
                    self.ledger.update_order(
                        ohash, order_id=f"paper-{self._paper_seq}", status="open",
                        place_rtt_ms=0, active_ms=now_p, event="open", now_ms=now_p,
                    )
                    LOG.info(
                        "[PAPER 挂单] %s 买%s %.4f份 @ %.0f¢ ($%.2f | edge=%+.1f¢ | left=%.0fs)",
                        ws.spec.key, intent.side.upper(), intent.shares, intent.price * 100,
                        intent.notional_u, intent.edge_c, (ws.end_ms - now_p) / 1000.0,
                    )
                else:
                    prep = self._prepare_live_order(ws, intent, now_p)
                    if prep is not None:
                        live_prepared.append(prep)
                        self._inflight_submit_hashes.add(prep[0].lower())
        return live_prepared

    def _update_window_telemetry(
        self, ws: WindowState, ctx: MarketContext | None, p_up: float | None, now_ms: int
    ) -> None:
        ws.last_p_up = p_up
        if ctx is None:
            return
        ws.last_sigma_har = ctx.sigma_har
        left_s = (ws.end_ms - now_ms) / 1000.0
        best_s = 1
        best_e: float | None = None
        if ctx.book is not None and p_up is not None:
            for s in (1, -1):
                sb, sa, _, _ = side_book(ctx.book, s)
                if sb > 0 and sa > sb and (MIN_PRICE <= sb <= MAX_PRICE):
                    e = ((p_up if s > 0 else (1.0 - p_up)) - sb) * 100.0
                    if best_e is None or e > best_e:
                        best_e = e
                        best_s = s
            # If neither bid is in [MIN_PRICE, MAX_PRICE] (e.g. >95c extreme tail), track favorite side for shield telemetry
            if best_e is None:
                best_s = 1 if p_up >= 0.5 else -1
        ws.last_best_edge_c = best_e
        ws.last_best_side = ("UP" if best_s > 0 else "DN") if best_e is not None else ""
        sh = check_v5e_physics_shield(ctx, best_s, left_s)
        ws.last_iv_ratio = sh.iv_ratio
        ws.last_l1_pull = sh.l1_pull
        if not sh.passed:
            ws.last_status_note = sh.reason

    # --- Background Loops ---
    async def express_loop(self) -> None:
        urgent_coalesce_s = 0.0
        place_debounce_s = ENTRY_THROTTLE_MS / 1000.0
        while not self.stopping.is_set():
            now_m = time.monotonic()
            if self._pending_urgent_keys:
                timeout = max(0.001, urgent_coalesce_s - (now_m - self._last_urgent_mono))
            elif self._place_pending:
                timeout = max(0.001, place_debounce_s - (now_m - self._last_place_mono))
            elif self._active_order_keys:
                timeout = 0.05 if place_debounce_s <= 0.0 else max(0.005, place_debounce_s - (now_m - self._last_place_mono))
            else:
                timeout = 0.2
            try:
                await asyncio.wait_for(self.express_event.wait(), timeout=timeout)
            except asyncio.TimeoutError:
                pass
            self.express_event.clear()
            if self.stopping.is_set():
                break

            now_m = time.monotonic()
            allow_place = (place_debounce_s <= 0.0) or ((now_m - self._last_place_mono) >= place_debounce_s)
            if self._book_dirty_keys:
                self._pending_book_dirty_keys.update(self._book_dirty_keys)
                self._book_dirty_keys.clear()
            force_keys = set(self._force_entry_keys)
            self._force_entry_keys.clear()

            if allow_place:
                self._last_place_mono = now_m
                self._last_urgent_mono = now_m
                self._place_pending = False
                # ALWAYS include _active_order_keys on every 180ms tick so quiet coins' TTL / stale_feed / retry NEVER starve!
                pending = (
                    self.dirty_keys
                    | self._pending_place_keys
                    | self._pending_urgent_keys
                    | self._active_order_keys
                    | force_keys
                )
                keys = sorted(pending) if pending else [s.key for s in self.specs]
                self.dirty_keys.clear()
                self._pending_place_keys.clear()
                self._pending_urgent_keys.clear()
            else:
                incoming = set(self.dirty_keys)
                self.dirty_keys.clear()
                if incoming:
                    self._pending_place_keys.update(incoming)
                    self._place_pending = True
                    self._pending_urgent_keys.update(incoming & self._active_order_keys)
                urgent_due = bool(self._pending_urgent_keys) and ((now_m - self._last_urgent_mono) >= urgent_coalesce_s)
                if not urgent_due and not force_keys:
                    continue
                if urgent_due:
                    self._last_urgent_mono = now_m
                    keys = sorted(self._pending_urgent_keys | force_keys)
                    self._pending_urgent_keys.clear()
                else:
                    keys = sorted(force_keys)

            dispatched_book = self._pending_book_dirty_keys & set(keys)
            self._pending_book_dirty_keys.difference_update(keys)

            try:
                await self.step_keys(
                    keys,
                    allow_place=allow_place,
                    book_dirty_keys=dispatched_book,
                    force_entry_keys=force_keys,
                    wait_submits=False,
                )
            except Exception as exc:
                LOG.exception("决策循环异常: %s", exc)
            await asyncio.sleep(0)

    def backfill_markouts(self) -> None:
        """Pure-local 5s/30s/120s markout backfill (0 network I/O, called every 1s)."""
        now_ms = self.now_ms()
        active_slugs = [ws.slug for ws in self.windows.values() if ws.book is not None]
        if not active_slugs:
            return
        pending = self.ledger.fills_needing_markout(now_ms, self.mode, active_slugs)
        if not pending:
            return
        with self.ledger.batch():
            for fl in pending:
                ws = self.windows.get(str(fl["spec_key"]))
                if ws is None or ws.slug != fl["slug"] or ws.book is None:
                    continue
                mid = ws.book.side_mid(str(fl["side"]))
                if mid is None:
                    continue
                ref_ms = int(fl.get("match_ms") or fl["fill_ms"])
                age = now_ms - ref_ms
                mo_c = (mid - float(fl["price"])) * 100.0
                if fl["markout_5s_c"] is None and 5_000 <= age <= self.MARKOUT_5S_MAX_AGE_MS:
                    tk_m = self.spot.ticks.get(ws.spec.symbol)
                    self.ledger.update_markout(
                        int(fl["fill_id"]),
                        5,
                        mo_c,
                        spot_mid=(tk_m.mid if tk_m is not None else None),
                        book_mid=mid,
                    )
                if fl["markout_30s_c"] is None and 30_000 <= age <= self.MARKOUT_30S_MAX_AGE_MS:
                    self.ledger.update_markout(int(fl["fill_id"]), 30, mo_c)
                if fl.get("markout_120s_c") is None and 120_000 <= age <= self.MARKOUT_120S_MAX_AGE_MS:
                    self.ledger.update_markout(int(fl["fill_id"]), 120, mo_c)

    async def backfill_markouts_and_settle(self) -> None:
        self.backfill_markouts()
        now_ms = self.now_ms()

        mono_now = time.monotonic()
        if len(self._settle_retry_at) > 512:
            self._settle_retry_at = {k: v for k, v in self._settle_retry_at.items() if v > mono_now}

        for m in self.ledger.unsettled_markets(now_ms):
            slug = str(m["slug"])
            end_ms = int(m["end_ms"])
            if now_ms < end_ms + 3_000:
                continue
            age_after = now_ms - end_ms
            if not m["local_outcome"] and m["line"] and age_after <= 6 * 3_600_000:
                lk = f"loc:{slug}"
                if mono_now >= self._settle_retry_at.get(lk, 0.0):
                    spec = ALL_SPECS.get(str(m["spec_key"]))
                    if spec is not None:
                        fp = None
                        with contextlib.suppress(Exception):
                            fp = await self.spot.candle_close(spec.symbol, end_ms - 60_000)
                        if fp is not None and fp > 0:
                            line = float(m["line"])
                            if abs(fp - line) > line * spec.tie_band:
                                out = "up" if fp > line else "down"
                                res = self.ledger.settle_market(slug, out, fp, official=False, now_ms=now_ms)
                                if res and res["n_fills"] > 0:
                                    LOG.info(
                                        "[本地预结算] %s -> %s (%.2f -> %.2f) 成本 %.2fU 赔付 %.2fU PnL %+.2fU",
                                        slug, out.upper(), line, fp, res["cost_u"], res["payout_u"], res["pnl_u"],
                                    )
                            else:
                                self._settle_retry_at[lk] = mono_now + 60.0
                        else:
                            self._settle_retry_at[lk] = mono_now + 30.0

            max_off_age = (2 * 3_600_000) if m["local_outcome"] else (6 * 3_600_000)
            if not m["official_outcome"] and m["market_id"] and 30_000 <= age_after <= max_off_age:
                ok_k = f"off:{slug}"
                if mono_now >= self._settle_retry_at.get(ok_k, 0.0):
                    resolved_out: str | None = None
                    with contextlib.suppress(Exception):
                        raw_m = await self.api.get_market(str(m["market_id"]))
                        resolved_out = parse_resolution(raw_m)
                    if resolved_out is None:
                        with contextlib.suppress(Exception):
                            meta = await self.api.discover_market(slug, now_ms)
                            if meta and meta.resolved_outcome:
                                resolved_out = meta.resolved_outcome
                    if resolved_out:
                        res = self.ledger.settle_market(slug, resolved_out, m["settle_price"], official=True, now_ms=now_ms)
                        if res and res["n_fills"] > 0:
                            LOG.info("[官方结算确认] %s -> %s | PnL %+.2fU", slug, resolved_out.upper(), res["pnl_u"])
                    else:
                        self._settle_retry_at[ok_k] = mono_now + 60.0

        # Check $50 hard stop-loss immediately after any settlement update!
        cum_pnl = self.ledger.cumulative_realized_pnl(self.mode)
        if cum_pnl <= -self.cfg.max_total_loss_usd and not self.stop_loss_tripped:
            await self._trip_global_stop_loss(
                cum_pnl, f"结算后累计亏损触发-{self.cfg.max_total_loss_usd:.0f}U总止损", self.now_ms()
            )

    async def sync_live_orders_once(self) -> None:
        if self.mode != "live":
            return
        now_ms = self.now_ms()
        active = self.ledger.active_orders("live")
        late = self.ledger.pending_late_check_orders(now_ms, LATE_FILL_MS, recent_ms=6_500)
        if not active and not late:
            return

        need_detail: dict[str, dict[str, Any]] = {}
        if active:
            open_rows: list[dict[str, Any]] | None = None
            complete = False
            try:
                open_rows, complete = await self.api.get_open_orders()
            except Exception as err:
                LOG.debug("批量拉取开放订单失败，降级逐笔核对: %s", err)
            if open_rows is not None and complete:
                by_hash: dict[str, dict[str, Any]] = {}
                by_id: dict[str, dict[str, Any]] = {}
                for row in open_rows:
                    oh, oid = extract_order_keys(row)
                    if oh:
                        by_hash[oh] = row
                    if oid:
                        by_id[oid] = row
                for o in active:
                    oh = str(o["order_hash"]).lower()
                    oid = str(o.get("order_id") or "")
                    row = by_hash.get(oh) or (by_id.get(oid) if oid else None)
                    if row is not None:
                        self._apply_live_order_row(o, row, now_ms)
                    else:
                        age_ms = now_ms - int(o.get("created_ms") or 0)
                        if oh in self._inflight_submit_hashes and age_ms < 6_000:
                            continue
                        if o["status"] == "open" and age_ms < self.LIVE_NEW_ORDER_GRACE_MS:
                            continue
                        need_detail[oh] = o
            else:
                for o in active:
                    oh = str(o["order_hash"]).lower()
                    if oh in self._inflight_submit_hashes and now_ms - int(o.get("created_ms") or 0) < 6_000:
                        continue
                    need_detail[oh] = o

        checkpoints_ms = (1_200, 2_800, 5_000)
        for o in late:
            oh = str(o["order_hash"]).lower()
            if oh in need_detail:
                continue
            c_ms = int(o.get("cancelled_ms") or 0)
            age_ms = max(0, now_ms - c_ms) if c_ms > 0 else LATE_FILL_MS
            if age_ms >= LATE_FILL_MS:
                need_detail[oh] = o
                self._late_check_stage.pop(oh, None)
                continue
            stage = self._late_check_stage.get(oh, 0)
            if stage < len(checkpoints_ms) and age_ms >= checkpoints_ms[stage]:
                need_detail[oh] = o
                while stage < len(checkpoints_ms) and age_ms >= checkpoints_ms[stage]:
                    stage += 1
                self._late_check_stage[oh] = stage

        if need_detail:
            open_complete = (open_rows is not None and complete) if active else False
            await asyncio.gather(
                *(
                    self._reconcile_live_order(o, now_ms, open_list_complete=open_complete)
                    for o in need_detail.values()
                ),
                return_exceptions=True,
            )
        prev_active_keys = set(self._active_order_keys)
        self._refresh_active_keys()
        for freed_key in prev_active_keys - self._active_order_keys:
            self._wake_requote(freed_key)

    async def sync_live_orders_loop(self) -> None:
        while not self.stopping.is_set():
            if self.mode == "live":
                try:
                    await self.sync_live_orders_once()
                except Exception as exc:
                    LOG.warning("实盘订单同步异常: %s", exc)
            with contextlib.suppress(asyncio.TimeoutError):
                await asyncio.wait_for(self.stopping.wait(), timeout=self.LIVE_SYNC_INTERVAL_S)

    async def _maintain_live_infra(self) -> None:
        """Off-hot-path maintenance: proactive JWT refresh, hot-pool TLS keep-alive, and quiet-tail WAL checkpoint."""
        now_ms = self.now_ms()
        now_m = time.monotonic()

        if self.mode == "live" and not self.stopping.is_set() and self.api.cooldown_left(is_cancel=False) <= 0.0:
            # 1) Proactive JWT refresh (< 600s left) so urgent cancels never block on /auth/message + /auth
            if self.wallet is not None and (
                not self.api.jwt
                or (self.api.jwt_exp and time.time() >= self.api.jwt_exp - self.api.JWT_PROACTIVE_REFRESH_S)
            ):
                try:
                    await self.api.ensure_auth(min_ttl_s=self.api.JWT_PROACTIVE_REFRESH_S)
                    if self.api.jwt:
                        self.predict_ws.set_wallet_jwt(self.api.jwt)
                except Exception as exc:
                    LOG.warning("后台提前续期 JWT 失败: %s", exc)
            elif self.api.jwt:
                self.predict_ws.set_wallet_jwt(self.api.jwt)

            # 2) Hot-pool Keep-Alive warm-up: strictly warm `_cancel_pool` ONLY when 0 active/inflight orders exist!
            probe_path = ""
            pre_open = False
            for ws in self.windows.values():
                if not probe_path and ws.meta is not None and ws.meta.market_id:
                    probe_path = f"/markets/{urllib.parse.quote(str(ws.meta.market_id))}"
                left_s = (ws.end_ms - now_ms) / 1000.0
                elapsed_s = (now_ms - ws.start_ms) / 1000.0
                if (0.0 < left_s <= 10.0) or (0.0 <= elapsed_s < 4.5):
                    pre_open = True
            if probe_path:
                warm_interval = 5.0 if pre_open else 10.0
                if (now_m - self._last_pool_warm_mono) >= warm_interval:
                    self._last_pool_warm_mono = now_m
                    min_idle = 10.0 if pre_open else self.api.WARM_IDLE_S
                    no_active = not (
                        self._active_order_keys
                        or self._inflight_submits
                        or self._inflight_cancels
                        or self._cancelling_oids
                        or self._cancelling_hashes
                        or self.ledger.active_orders(self.mode)
                    )
                    no_cancel_busy = not (self._inflight_cancels or self._cancelling_oids or self._cancelling_hashes)
                    no_place_busy = not self._inflight_submits
                    # With CANCEL_WORKERS=6 and WRITE_WORKERS=6: warm all 6 when completely idle; while trading
                    # (and lane not busy), warm at most 2 idle workers so >=4 in BOTH pools stay 100% free!
                    cancel_budget = self.api.CANCEL_WORKERS if no_active else (2 if no_cancel_busy else 0)
                    write_budget = self.api.WRITE_WORKERS if no_active else (2 if no_place_busy else 0)
                    with contextlib.suppress(Exception):
                        await self.api.warm_hot_pools(
                            probe_path,
                            min_idle_s=min_idle,
                            include_cancel=cancel_budget > 0,
                            cancel_budget=cancel_budget,
                            write_budget=write_budget,
                        )

        # 3) Quiet-tail manual SQLite WAL PASSIVE checkpoint (moves EBS fsync completely off hot trading period)
        if (
            self.windows
            and (now_m - self._last_wal_checkpoint_mono) >= 60.0
            and not self._inflight_submits
            and not self._inflight_cancels
            and not self.ledger.active_orders(self.mode)
        ):
            in_quiet_tail = all(
                15.0 < (ws.end_ms - now_ms) / 1000.0 < (V5_MIN_LEFT_S_15M - 5.0)
                for ws in self.windows.values()
            )
            if in_quiet_tail:
                self._last_wal_checkpoint_mono = now_m
                try:
                    res = self.ledger.checkpoint_wal()
                    if res is not None:
                        LOG.debug(
                            "尾盘静默期 WAL checkpoint(PASSIVE): busy=%d log=%d checkpointed=%d",
                            res[0], res[1], res[2],
                        )
                except Exception as exc:
                    LOG.debug("尾盘 WAL checkpoint 跳过: %s", exc)

    async def housekeeping_loop(self) -> None:
        while not self.stopping.is_set():
            try:
                await self.roll_and_discover()
                await self.refresh_volatility(force=False)
                await self.backfill_markouts_and_settle()
                await self._maintain_live_infra()
            except Exception as exc:
                LOG.warning("后台维护任务异常: %s", exc)
            with contextlib.suppress(asyncio.TimeoutError):
                await asyncio.wait_for(self.stopping.wait(), timeout=2.5)

    async def live_redeem_loop(self) -> None:
        while not self.stopping.is_set():
            if self.mode == "live" and self.cfg.live_redeem_enabled and self.redeemer is not None:
                try:
                    await self.api.ensure_auth()
                    res = await self.redeemer.run_pass(self.now_ms(), dry_run=False)
                    self._last_redeem_info = {**res, "at": fmt_bjt(self.now_ms())}
                except Exception as exc:
                    LOG.warning("自动领奖异常: %s", exc)
            with contextlib.suppress(asyncio.TimeoutError):
                await asyncio.wait_for(self.stopping.wait(), timeout=float(self.cfg.live_redeem_interval_seconds))

    async def console_snapshot_loop(self) -> None:
        while not self.stopping.is_set():
            with contextlib.suppress(Exception):
                self.backfill_markouts()
            with contextlib.suppress(Exception):
                self.refresh_console_snapshot()
            with contextlib.suppress(asyncio.TimeoutError):
                await asyncio.wait_for(self.stopping.wait(), timeout=1.0)

    # --- Console Snapshot & Safe Ops Actions ---
    def get_console_snapshot(self) -> dict[str, Any]:
        return self._console_snapshot

    def refresh_console_snapshot(self) -> None:
        now_ms = self.now_ms()
        active_orders = self.ledger.active_orders(self.mode)
        cur_starts = {ws.start_ms for ws in self.windows.values()}
        cur_slot_start = max(cur_starts) if cur_starts else (now_ms - (now_ms % 900_000))
        min_left_s = min(((ws.end_ms - now_ms) / 1000.0 for ws in self.windows.values()), default=0.0)

        mkt_rows: list[dict[str, Any]] = []
        for spec in self.specs:
            ws = self.windows.get(spec.key)
            lim = self.cfg.limit_for(spec.asset)
            if ws is None:
                mkt_rows.append({"spec_key": spec.key, "status_note": "待初始化"})
                continue
            bk = ws.book
            mkt_rows.append({
                "spec_key": spec.key,
                "slug": ws.slug,
                "left_s": max(0.0, round((ws.end_ms - now_ms) / 1000.0, 1)),
                "up_bid": bk.best_up_bid[0] if (bk and bk.best_up_bid) else None,
                "up_ask": bk.best_up_ask[0] if (bk and bk.best_up_ask) else None,
                "p_xex_up": ws.last_p_up,
                "best_edge_c": ws.last_best_edge_c,
                "best_side": ws.last_best_side,
                "sigma_har": ws.last_sigma_har,
                "iv_ratio": ws.last_iv_ratio,
                "l1_pull": ws.last_l1_pull,
                "fills_n": self.ledger.market_fill_count(ws.slug, self.mode),
                "max_fills": lim.max_fills,
                "market_risk_usd": round(self.ledger.market_risk_usd(ws.slug, self.mode, now_ms=now_ms), 4),
                "status_note": ws.last_status_note,
            })

        drain_ready = bool(
            self.draining and not active_orders and not self._inflight_submits and not self._inflight_cancels
        )
        self._console_snapshot = {
            "generated_at": fmt_bjt(now_ms),
            "mode": self.mode,
            "is_live": self.mode == "live",
            "strategy": STRATEGY_ID,
            "uptime_s": max(0, (now_ms - self._started_ms) // 1000),
            "paused": self.paused,
            "pause_reason": self.pause_reason,
            "draining": self.draining,
            "drain_ready": drain_ready,
            "stop_loss_tripped": self.stop_loss_tripped,
            "min_left_s": round(max(0.0, min_left_s), 1),
            "ws": {
                "spot_bbo": self.spot.connected,
                "spot_flow": self.spot.flow_connected,
                "perp_bbo": self.perp.bbo_connected,
                "perp_depth": self.perp.depth_connected,
                "okx": self.xex.okx_connected,
                "bybit": self.xex.bybit_connected,
                "deribit": self.deribit.connected,
                "predict_ws": self.predict_ws.connected,
            },
            "metrics": {
                "cum_realized_pnl": round(self.ledger.cumulative_realized_pnl(self.mode), 4),
                "slot_risk_usd": round(self.ledger.slot_risk_usd(cur_slot_start, self.mode, now_ms=now_ms), 4),
                "unsettled_risk_usd": round(self.ledger.unsettled_risk_usd(self.mode, now_ms=now_ms), 4),
                "active_orders_n": len(active_orders),
            },
            "risk": {
                "assets": {
                    a: {"order_usd": lim.order_usd, "max_fills": lim.max_fills}
                    for a, lim in self.cfg.asset_limits.items()
                },
                "max_slot_risk_usd": self.cfg.max_slot_risk_usd,
                "max_open_usd": self.cfg.max_open_usd,
                "max_total_loss_usd": self.cfg.max_total_loss_usd,
                "env_max_total_loss_usd": self._env_max_total_loss_usd,
            },
            "account": dict(self._last_chain_info),
            "auto_redeem_enabled": bool(self.cfg.live_redeem_enabled),
            "last_redeem": dict(self._last_redeem_info),
            "available_markets": list(ALL_MARKET_KEYS),
            "active_markets": list(self.cfg.markets),
            "require_top_improve": bool(self.cfg.require_top_improve),
            "allow_bid2_preposition": bool(self.cfg.allow_bid2_preposition),
            "markets": mkt_rows,
            "active_orders": [
                {
                    "order_hash": o["order_hash"],
                    "order_id": o.get("order_id") or "",
                    "spec_key": o["spec_key"],
                    "side": o["side"],
                    "price": o["price"],
                    "shares": o["shares"],
                    "notional_u": o["notional_u"],
                    "edge_at_place_c": o.get("edge_at_place_c"),
                    "status": o["status"],
                }
                for o in active_orders
            ],
        }

    async def console_action(self, data: dict[str, Any]) -> dict[str, Any]:
        action = str(data.get("action") or "").strip().lower()
        try:
            if action == "pause":
                self.paused = True
                self.pause_reason = "控制台手动暂停开新仓"
                self.refresh_console_snapshot()
                return {"ok": True, "message": "已暂停开新仓"}

            if action == "resume":
                if self.stop_loss_tripped:
                    return {
                        "ok": False,
                        "message": f"已触发 {self.cfg.max_total_loss_usd:.0f}U 总止损锁定，必须通过 CLI --reset-stop-loss 人工解锁",
                    }
                self.paused = False
                self.draining = False
                self.pause_reason = ""
                self.refresh_console_snapshot()
                return {"ok": True, "message": "已恢复 V5-E 正常交易"}

            if action == "drain":
                self.draining = True
                self.paused = True
                self.pause_reason = "安全排空(Drain)等待代码更新"
                n = await self.cancel_all_open("安全排空(Drain)撤单")
                inflight = list(self._inflight_submits) + list(self._inflight_cancels)
                if inflight:
                    with contextlib.suppress(Exception):
                        await asyncio.wait_for(asyncio.gather(*inflight, return_exceptions=True), timeout=6.0)
                n2 = await self.cancel_all_open("安全排空(Drain)二次清理")
                self.refresh_console_snapshot()
                return {"ok": True, "message": f"已进入排空模式，撤单 {n + n2} 笔，drain_ready={self._console_snapshot.get('drain_ready')}"}

            if action == "emergency_stop":
                self.paused = True
                self.pause_reason = "控制台紧急停机"
                n = await self.cancel_all_open("控制台紧急停机全撤")
                extra = 0
                if self.mode == "live" and data.get("include_account"):
                    st = await self.cleanup_startup_orphan_orders()
                    extra = st.get("cancelled", 0)
                self.refresh_console_snapshot()
                return {"ok": True, "message": f"⛔ 已紧急暂停并全撤 {max(n, extra)} 笔"}

            if action == "cancel_all":
                n = await self.cancel_all_open("控制台一键全撤")
                extra = 0
                if self.mode == "live" and data.get("include_account"):
                    st = await self.cleanup_startup_orphan_orders()
                    extra = st.get("cancelled", 0)
                self.refresh_console_snapshot()
                return {"ok": True, "message": f"已执行全撤挂单（{max(n, extra)} 笔）"}

            if action == "cancel_order":
                oh = str(data.get("order_hash") or "").strip().lower()
                if not oh:
                    return {"ok": False, "message": "缺少 order_hash"}
                live_oid_c: list[tuple[dict[str, Any], str, str, str | None]] = []
                live_rec_c: list[tuple[dict[str, Any], str, str, str | None]] = []
                now_c = 0
                async with self.decision_lock:
                    now_c = self.now_ms()
                    target = [o for o in self.ledger.active_orders(self.mode) if str(o["order_hash"]).lower() == oh]
                    if not target:
                        return {"ok": False, "message": "未找到该活跃挂单"}
                    if self.mode == "live":
                        live_oid_c, live_rec_c = self._prepare_live_cancels_locked([(target[0], "ops", "控制台单笔撤单", None)], now_c)
                    else:
                        self.ledger.update_order(oh, status="cancelled", cancelled_ms=now_c, cancel_source="ops", cancel_reason="控制台单笔撤单", event="cancelled", now_ms=now_c)
                    self._refresh_active_keys()
                if live_oid_c or live_rec_c:
                    await self._execute_live_cancels_http(live_oid_c, live_rec_c, now_c)
                self.refresh_console_snapshot()
                return {"ok": True, "message": "已发送单笔撤单"}

            if action == "set_markets":
                raw_mkts = data.get("markets")
                if raw_mkts is not None:
                    if not isinstance(raw_mkts, list):
                        return {"ok": False, "message": "markets 必须为数组"}
                    req_set: set[str] = set()
                    for item in raw_mkts:
                        k = str(item or "").strip().upper()
                        if k not in ALL_SPECS:
                            return {"ok": False, "message": f"不允许的市场 {k!r}：仅允许 {','.join(ALL_MARKET_KEYS)}"}
                        req_set.add(k)
                    if not req_set:
                        return {"ok": False, "message": "至少需要保留 1 个启用市场"}
                    new_mkts = tuple(k for k in ALL_MARKET_KEYS if k in req_set)
                else:
                    new_mkts = self.cfg.markets

                raw_rti = data.get("require_top_improve")
                if raw_rti is not None:
                    if isinstance(raw_rti, bool):
                        new_rti = raw_rti
                    elif isinstance(raw_rti, str) and raw_rti.strip().lower() in ("true", "false", "1", "0"):
                        new_rti = raw_rti.strip().lower() in ("true", "1")
                    else:
                        return {"ok": False, "message": "require_top_improve 必须为布尔值"}
                else:
                    new_rti = self.cfg.require_top_improve

                raw_b2 = data.get("allow_bid2_preposition")
                if raw_b2 is not None:
                    if isinstance(raw_b2, bool):
                        new_b2 = raw_b2
                    elif isinstance(raw_b2, str) and raw_b2.strip().lower() in ("true", "false", "1", "0"):
                        new_b2 = raw_b2.strip().lower() in ("true", "1")
                    else:
                        return {"ok": False, "message": "allow_bid2_preposition 必须为布尔值"}
                else:
                    new_b2 = self.cfg.allow_bid2_preposition

                live_oid_c: list[tuple[dict[str, Any], str, str, str | None]] = []
                live_rec_c: list[tuple[dict[str, Any], str, str, str | None]] = []
                cancelled_n = 0
                now_c = 0
                added_keys: list[str] = []
                removed_keys: list[str] = []

                async with self.decision_lock:
                    now_c = self.now_ms()
                    old_set = set(self.cfg.markets)
                    new_set = set(new_mkts)
                    removed_keys = sorted(old_set - new_set)
                    added_keys = sorted(new_set - old_set)

                    if removed_keys:
                        rem_set = set(removed_keys)
                        to_cancel = [
                            o for o in self.ledger.active_orders(self.mode)
                            if str(o.get("spec_key") or "").upper() in rem_set
                        ]
                        cancelled_n = len(to_cancel)
                        if to_cancel:
                            if self.mode == "live":
                                batch = [(o, "ops", "控制台动态停用该市场撤单", None) for o in to_cancel]
                                live_oid_c, live_rec_c = self._prepare_live_cancels_locked(batch, now_c)
                            else:
                                with self.ledger.batch():
                                    for o in to_cancel:
                                        self.ledger.update_order(
                                            str(o["order_hash"]),
                                            status="cancelled",
                                            cancel_sent_ms=now_c,
                                            cancelled_ms=now_c,
                                            cancel_rtt_ms=0,
                                            cancel_source="ops",
                                            cancel_reason="控制台动态停用该市场撤单",
                                            error="控制台动态停用该市场撤单",
                                            event="cancelled",
                                            now_ms=now_c,
                                        )
                        for rk in removed_keys:
                            self.windows.pop(rk, None)
                            self.dirty_keys.discard(rk)
                            self._pending_place_keys.discard(rk)
                            self._pending_urgent_keys.discard(rk)
                            self._force_entry_keys.discard(rk)
                            self._book_dirty_keys.discard(rk)
                            self._pending_book_dirty_keys.discard(rk)

                    self.cfg = replace(
                        self.cfg,
                        markets=new_mkts,
                        require_top_improve=new_rti,
                        allow_bid2_preposition=new_b2,
                    )
                    self.specs = self.cfg.active_specs()
                    for ak in added_keys:
                        self.dirty_keys.add(ak)
                    # Immediately prune Predict WS wanted list for removed markets
                    wanted_ids: set[str] = set()
                    new_map: dict[str, str] = {}
                    for spec in self.specs:
                        ws_cur = self.windows.get(spec.key)
                        if ws_cur is not None and ws_cur.meta is not None:
                            wanted_ids.add(ws_cur.meta.market_id)
                            new_map[ws_cur.meta.market_id] = spec.key
                    self.market_id_to_key = new_map
                    self.predict_ws.set_wanted(wanted_ids)
                    self._refresh_active_keys()

                if live_oid_c or live_rec_c:
                    await self._execute_live_cancels_http(live_oid_c, live_rec_c, now_c)
                if added_keys:
                    asyncio.create_task(self.roll_and_discover(), name="v5e-dynamic-discover")
                self.express_event.set()
                self.refresh_console_snapshot()
                mode_lbl = "仅+1¢抢新队首" if new_rti else ("模型主导+买二占坑" if new_b2 else "模型主导(买一/+1¢抢队首)")
                canc_msg = f"（停用 {', '.join(removed_keys)} 已撤 {cancelled_n} 笔）" if cancelled_n else ""
                LOG.info(
                    "[控制台动态配置] markets=%s require_top_improve=%s allow_bid2=%s removed=%s added=%s cancelled=%d",
                    ",".join(new_mkts), new_rti, new_b2, removed_keys, added_keys, cancelled_n,
                )
                return {
                    "ok": True,
                    "message": f"已热生效：{', '.join(new_mkts)}{canc_msg} ｜ 挂单模式：{mode_lbl}",
                    "active_markets": list(new_mkts),
                    "require_top_improve": new_rti,
                    "allow_bid2_preposition": new_b2,
                }

            if action == "set_max_loss":
                if self.stop_loss_tripped:
                    return {
                        "ok": False,
                        "message": "已触发总止损硬停机锁定，须先排查并用 CLI --reset-stop-loss 解锁，不能在控制台直接修改额度",
                    }
                raw_val = data.get("max_total_loss_usd")
                if raw_val is None:
                    raw_val = data.get("loss_limit")
                if raw_val is None or isinstance(raw_val, bool):
                    return {"ok": False, "message": "请填入有效的亏损额度数值 (5 ~ 10000 U)"}
                try:
                    new_loss = round(float(raw_val), 2)
                except (TypeError, ValueError):
                    return {"ok": False, "message": f"亏损额度格式无效: {raw_val!r}"}
                if (not math.isfinite(new_loss)) or new_loss < 5.0 or new_loss > 10_000.0:
                    return {"ok": False, "message": f"亏损额度必须在 $5.00 ~ $10000.00 之间（收到 {raw_val!r}）"}
                async with self.decision_lock:
                    cum_pnl = self.ledger.cumulative_realized_pnl(self.mode)
                    if cum_pnl <= -new_loss:
                        return {
                            "ok": False,
                            "message": (
                                f"当前累计已实现为 {cum_pnl:+.2f}U（已用止损 ${abs(cum_pnl):.2f}），"
                                f"新额度 ${new_loss:.2f} 必须大于当前已用亏损"
                            ),
                        }
                    old_loss = float(self.cfg.max_total_loss_usd)
                    self.cfg = replace(self.cfg, max_total_loss_usd=new_loss)
                    for sp in self.specs:
                        self.dirty_keys.add(sp.key)
                self.express_event.set()
                self.refresh_console_snapshot()
                LOG.info("[控制台动态配置] max_total_loss_usd: $%.2f -> $%.2f (env默认 $%.2f)", old_loss, new_loss, self._env_max_total_loss_usd)
                return {
                    "ok": True,
                    "message": f"总止损额度已热更新：-${old_loss:.2f} → -${new_loss:.2f}（重启按 .env 默认 ${self._env_max_total_loss_usd:.2f} 恢复）",
                    "max_total_loss_usd": new_loss,
                    "env_max_total_loss_usd": self._env_max_total_loss_usd,
                }

            if action == "redeem":
                if self.mode != "live" or self.redeemer is None:
                    return {"ok": False, "message": "仅实盘模式支持链上领奖"}
                await self.api.ensure_auth()
                res = await self.redeemer.run_pass(self.now_ms(), dry_run=False, force=True)
                self._last_redeem_info = {**res, "at": fmt_bjt(self.now_ms())}
                self.refresh_console_snapshot()
                return {
                    "ok": True,
                    "message": f"领奖完成：新领 {res['redeemed']} 笔 (+${res['redeemed_usd']:.2f})，可领 {res['claimable']}，待确认 {res['pending_tx']}",
                }

            if action == "check":
                if self.wallet is None or self.chain is None:
                    return {"ok": False, "message": "当前为模拟盘（未加载实盘钱包）"}
                info: dict[str, Any] = {
                    "maker": self.wallet.maker,
                    "signer": self.wallet.signer,
                    "chain_id": self.wallet.chain_id,
                    "is_kernel": bool(self.wallet.predict_account),
                    "last_check_err": "",
                }
                errs: list[str] = []
                try:
                    usdt_w, bnb_w = await asyncio.gather(self.chain.usdt_balance(), self.chain.bnb_balance())
                    info["usdt_u"] = round(from_wei(usdt_w), 4)
                    info["bnb_text"] = bnb_text(bnb_w)
                    info["balance_at"] = fmt_bjt(self.now_ms())[11:]
                except Exception as err:
                    errs.append(f"余额读取失败:{err}")
                try:
                    std_chk, yb_chk = await asyncio.gather(
                        self.chain.check_approvals(False),
                        self.chain.check_approvals(True),
                    )
                    info["approvals_std_ok"] = all(ok for _, ok in std_chk)
                    info["approvals_yb_ok"] = all(ok for _, ok in yb_chk)
                except Exception as err:
                    errs.append(f"授权读取失败:{err}")
                try:
                    await self.api.ensure_auth()
                    rows, _ = await self.api.get_open_orders()
                    info["exchange_open_count"] = len(rows)
                except Exception as err:
                    errs.append(f"挂单读取失败:{err}")
                info["last_check_err"] = "；".join(errs)
                self._last_chain_info = info
                self.refresh_console_snapshot()
                if errs:
                    return {"ok": False, "message": "自检部分异常：" + info["last_check_err"]}
                return {
                    "ok": True,
                    "message": f"自检正常：USDT ${info.get('usdt_u', 0):.2f} | BNB {info.get('bnb_text', '?')} | 标准授权={'OK' if info.get('approvals_std_ok') else '缺失'} | 交易所挂单 {info.get('exchange_open_count', 0)} 张",
                }

            return {"ok": False, "message": f"未知或已禁用的控制台指令：{action}"}
        except Exception as exc:
            LOG.warning("[控制台指令异常] action=%s: %s", action, exc)
            return {"ok": False, "message": f"执行异常：{exc}"}

    # --- CLI Diagnostic & Ops Commands ---
    def _require_chain_tools(self) -> tuple[Wallet, BnbChainClient, AutoRedeemer]:
        if self.wallet is None or self.chain is None or self.redeemer is None:
            raise RuntimeError("请先在 .env 中配置 PREDICT_PRIVATE_KEY 与 PREDICT_API_KEY")
        return self.wallet, self.chain, self.redeemer

    async def run_live_check(self) -> None:
        wallet, chain, redeemer = self._require_chain_tools()
        kind = "Predict 智能钱包(Kernel 0.3.1)" if wallet.predict_account else "普通 EOA 钱包"
        print(f"=== V5-E 实盘账户与链上体检 (--live-check) | chain={wallet.chain_id} | {kind} ===")
        print(f"  maker  = {wallet.maker}")
        print(f"  signer = {wallet.signer}")
        print(f"  rpc    = {chain.rpc_url}")
        lock = read_stop_loss_lock(self.cfg.stop_loss_lock_path)
        print(f"  [50U总止损锁] {'⚠️ 已锁定! ' + str(lock) if lock else '未锁定 (OK)'}")
        if wallet.predict_account:
            try:
                owner = await chain.account_owner(wallet.predict_account)
                ok = owner.lower() == wallet.signer.lower()
                print(f"  [账户归属] owner={owner} -> {'OK' if ok else 'MISMATCH! 请检查 PREDICT_ACCOUNT 与私钥!'}")
            except Exception as err:
                print(f"  [账户归属] 失败: {err}")
        try:
            await self.api.ensure_auth()
            print("  [Predict JWT] 登录成功 (OK)")
        except Exception as err:
            print(f"  [Predict JWT] 登录失败: {err}")
        try:
            usdt_w, bnb_w = await asyncio.gather(chain.usdt_balance(), chain.bnb_balance())
            print(f"  [链上余额] USDT = {from_wei(usdt_w):,.2f} U | 签名钱包 BNB = {bnb_text(bnb_w)} BNB")
        except Exception as err:
            print(f"  [链上余额] 读取失败: {err}")
        for yb, title in ((False, "标准轨道 5 项授权"), (True, "收益型轨道 5 项授权")):
            try:
                checks = await chain.check_approvals(yield_bearing=yb)
                missing = [lbl for lbl, ok in checks if not ok]
                print(f"  [{title}] {'全部已授权 (OK)' if not missing else f'缺失 {len(missing)} 项!'}")
                for lbl, ok in checks:
                    print(f"    - {'[OK]' if ok else '[缺失]'} {lbl}")
            except Exception as err:
                print(f"  [{title}] 读取失败: {err}")
        try:
            open_rows, complete = await self.api.get_open_orders()
            print(f"  [当前开放挂单] {len(open_rows)} 张 (complete={complete})")
        except Exception as err:
            print(f"  [当前开放挂单] 读取失败: {err}")
        try:
            rdm = await redeemer.run_pass(self.now_ms(), dry_run=True)
            print(
                f"  [持仓与待领奖(只读)] 总持仓={rdm['positions']} | 可领赢单={rdm['claimable']} (~{rdm['claimable_usd']:.2f} U) "
                f"| 未结算={rdm['open']} | 输单={rdm['lost']}"
            )
        except Exception as err:
            print(f"  [持仓与待领奖] 读取失败: {err}")

    async def run_approve(self, include_yield: bool = False) -> None:
        _, chain, _ = self._require_chain_tools()
        for yb in ((False, True) if include_yield else (False,)):
            print(f"=== 开始补齐{'收益型' if yb else '标准'}轨道 5 项授权 ===")
            results = await chain.set_approvals(yield_bearing=yb, log_fn=print)
            for lbl, res in results:
                print(f"  {lbl}: {res}")

    async def run_redeem_once(self) -> None:
        _, _, redeemer = self._require_chain_tools()
        await self.api.ensure_auth()
        res = await redeemer.run_pass(self.now_ms(), dry_run=False, force=True)
        print(
            f"=== 单次领奖完成 === 新领={res['redeemed']} (+{res['redeemed_usd']:.2f} U) | "
            f"仍可领={res['claimable']} | 待确认={res['pending_tx']} | 未结算={res['open']} | 异常={res['errors']}"
        )

    async def run_bench_cancel(self, live_roundtrip: bool = False) -> None:
        wallet, _, _ = self._require_chain_tools()
        print(f"=== V5-E 实盘撤单测速 ({'含1¢真实挂单秒撤' if live_roundtrip else '无挂单noop探针'}) ===")
        t0 = time.perf_counter()
        await self.api.ensure_auth()
        print(f"  [1] JWT 登录完成: {(time.perf_counter()-t0)*1000:.1f}ms")

        def _pct(vals: list[float], p: float) -> float:
            s = sorted(vals)
            return s[min(len(s) - 1, max(0, int(round((len(s) - 1) * p))))] if s else 0.0

        rtts: list[float] = []
        first_ms = 0.0
        for i in range(16):
            ts = time.perf_counter()
            try:
                await self.api.remove_orders(["999999999999999999"])
            except Exception as err:
                if "do not belong to this wallet" not in str(err).lower() and "400" not in str(err) and "404" not in str(err):
                    raise
            dt_ms = (time.perf_counter() - ts) * 1000.0
            if i == 0:
                first_ms = dt_ms
            else:
                rtts.append(dt_ms)
        print(
            f"  [2] POST /orders/remove Keep-Alive (15次): "
            f"首包 {first_ms:.1f}ms | P50 {_pct(rtts,0.5):.1f}ms | P95 {_pct(rtts,0.95):.1f}ms | P99 {_pct(rtts,0.99):.1f}ms"
        )
        if not live_roundtrip:
            return
        await self.roll_and_discover()
        now_ms = self.now_ms()
        cands = [w for w in self.windows.values() if w.meta and w.meta.up_token and (w.end_ms - now_ms) > 45_000]
        if not cands:
            print("  [3] 未找到剩余时间充足的可测市场")
            return
        w = cands[0]
        assert w.meta is not None
        rb, ra = await self.api.get_orderbook(w.meta.market_id)
        bk = normalize_book(w.meta.market_id, rb, ra, w.meta.up_is_first, now_ms, "rest")
        if bk.best_up_bid is None or bk.best_up_bid[0] <= 0.04 or bk.best_up_ask is None or bk.best_up_ask[0] <= 0.05:
            print("  [3] 盘口过低，安全跳过 1¢ 测试单")
            return
        exp = order_expiry(w.end_ms, now_ms)
        p_rtts, c_rtts = [], []
        ok_n = 0
        for r_idx in range(5):
            _, body, _ = make_post_only_body(
                wallet=wallet, token_id=w.meta.up_token, price=0.01, shares=100.0,
                fee_bps=w.meta.fee_bps, expiration_sec=exp,
                neg_risk=w.meta.neg_risk, yield_bearing=w.meta.yield_bearing, action="buy",
            )
            tp = time.perf_counter()
            res = await self.api.create_order(body)
            p_ms = (time.perf_counter() - tp) * 1000.0
            oid = res["order_id"]
            tc = time.perf_counter()
            ans = await self.api.remove_orders([oid])
            c_ms = (time.perf_counter() - tc) * 1000.0
            ok_rm = oid in (set(ans["removed"]) | set(ans["noop"]))
            p_rtts.append(p_ms)
            c_rtts.append(c_ms)
            ok_n += int(ok_rm)
            print(f"      第{r_idx+1}/5轮 ({w.spec.key} 100@1¢ #{oid}): 下单 {p_ms:.1f}ms | 撤单 {c_ms:.1f}ms | {'OK' if ok_rm else 'CHECK!'}")
        print(
            f"  [3] 汇总 ({ok_n}/5): 下单 P50 {_pct(p_rtts,0.5):.1f}ms (max {max(p_rtts):.1f}ms) | "
            f"撤单 P50 {_pct(c_rtts,0.5):.1f}ms (max {max(c_rtts):.1f}ms)"
        )

    async def run_probe(self) -> None:
        print("=== V5-E 只读行情与物理盾探针 (--probe) ===")
        await self.roll_and_discover()
        await self.refresh_volatility(force=True)
        await self.deribit.poll_once()
        stop_ev = asyncio.Event()
        ws_tasks = [
            asyncio.create_task(self.spot.run_ws(stop_ev)),
            asyncio.create_task(self.perp.run_ws(stop_ev)),
            asyncio.create_task(self.xex.run_okx_ws(stop_ev)),
            asyncio.create_task(self.xex.run_bybit_ws(stop_ev)),
            asyncio.create_task(self.predict_ws.run(stop_ev)),
        ]
        try:
            await asyncio.sleep(5.0)
            now_ms = self.now_ms()
            reg = self._current_deribit_regime_ratio(now_ms)
            for spec in self.specs:
                ws = self.windows.get(spec.key)
                if ws is None:
                    continue
                ctx = self._build_market_context(ws, now_ms, reg)
                p_up = compute_v5e_p_up(ctx, now_ms) if ctx else None
                intent, note = (
                    evaluate_v5e_entry(
                        self.cfg, ctx, now_ms,
                        market_fill_count=0, market_risk_usd=0.0, slot_risk_usd=0.0,
                        unsettled_risk_usd=0.0, cum_realized_pnl=0.0, p_up=p_up,
                    )
                    if ctx is not None
                    else (None, "未就绪")
                )
                bk_s = f"{ws.book.best_up_bid[0]*100:.0f}/{ws.book.best_up_ask[0]*100:.0f}¢" if (ws.book and ws.book.best_up_bid and ws.book.best_up_ask) else "无盘口"
                print(
                    f"  [{spec.key}] left={(ws.end_ms-now_ms)/1000:.0f}s | book={bk_s} | "
                    f"p_xex={f'{p_up*100:.1f}%' if p_up else 'N/A'} | "
                    f"intent={f'{intent.side.upper()}@{intent.price*100:.0f}¢ (${intent.notional_u:.2f})' if intent else '无'} | {note}"
                )
        finally:
            stop_ev.set()
            for t in ws_tasks:
                t.cancel()
            await asyncio.gather(*ws_tasks, return_exceptions=True)

    # --- Main Runner ---
    async def run(self, once: bool = False) -> None:
        # HARD STARTUP GUARD: refuse to run if -$50 STOP_LOSS_LOCK exists!
        lock = read_stop_loss_lock(self.cfg.stop_loss_lock_path)
        if lock is not None:
            LOG.critical(
                "🛑 检测到总止损锁定文件 %s (%s)，拒绝启动交易！确认排查后请先运行 --reset-stop-loss 解锁。",
                self.cfg.stop_loss_lock_path, lock,
            )
            self.stop_loss_tripped = True
            return

        cum_pnl = self.ledger.cumulative_realized_pnl(self.mode)
        if cum_pnl <= -self.cfg.max_total_loss_usd:
            await self._trip_global_stop_loss(
                cum_pnl, f"启动自检发现累计亏损已达 {cum_pnl:+.2f}U <= -{self.cfg.max_total_loss_usd:.0f}U", self.now_ms()
            )
            return

        LOG.info(
            "启动 Predict.fun V5-E 微仓交易器 | MODE=%s | 策略=%s(与影子盘1:1锁死) | 市场=%s | "
            "仓位=BTC:$%.2fx%d ETH:$%.2fx%d BNB:$%.2fx%d | 单局上限=$%.2f | 总止损=-$%.2f",
            self.mode.upper(), STRATEGY_ID, ",".join(self.cfg.markets),
            self.cfg.limit_for("BTC").order_usd, self.cfg.limit_for("BTC").max_fills,
            self.cfg.limit_for("ETH").order_usd, self.cfg.limit_for("ETH").max_fills,
            self.cfg.limit_for("BNB").order_usd, self.cfg.limit_for("BNB").max_fills,
            self.cfg.max_slot_risk_usd, self.cfg.max_total_loss_usd,
        )

        if self.mode == "live":
            assert self.wallet is not None
            LOG.info("实盘钱包 maker=%s signer=%s chain=%d", self.wallet.maker, self.wallet.signer, self.cfg.chain_id)
            await self.api.ensure_auth()
            if self.api.jwt:
                self.predict_ws.set_wallet_jwt(self.api.jwt)
            LOG.info("Predict JWT 登录成功（已同步钱包事件 WS）")
            await self.cleanup_startup_orphan_orders()

        await self.roll_and_discover()
        await self.refresh_volatility(force=True)
        await self.deribit.poll_once()

        if once:
            await self.step_keys([s.key for s in self.specs], allow_place=True, wait_submits=True)
            await self.backfill_markouts_and_settle()
            return

        if self.cfg.web_console_enabled and self.cfg.web_console_port > 0:
            try:
                self.console = WebConsoleServer(
                    self,
                    asyncio.get_running_loop(),
                    host=self.cfg.web_console_host,
                    port=self.cfg.web_console_port,
                    token=self.cfg.web_token,
                    control_key=self.cfg.web_control_key,
                )
                url = self.console.start()
                safe_url = url.replace(f"/p/{self.cfg.web_token}", "/p/<WEB_TOKEN>") if self.cfg.web_token else url
                auth_note = (
                    "需口令(WEB_CONTROL_KEY)"
                    if self.cfg.web_control_key
                    else ("仅本机免密" if self.console.is_loopback else "⚠️非本机未设口令，API已锁定403")
                )
                LOG.info("[控制台已启动] %s (bind=%s:%d | %s)", safe_url, self.cfg.web_console_host, self.console.port, auth_note)
            except Exception as exc:
                LOG.warning("[控制台启动失败，不影响策略运行] %s", exc)
                self.console = None

        tasks = [
            asyncio.create_task(self.spot.run_ws(self.stopping), name="spot-ws"),
            asyncio.create_task(self.perp.run_ws(self.stopping), name="perp-ws"),
            asyncio.create_task(self.xex.run_okx_ws(self.stopping), name="okx-ws"),
            asyncio.create_task(self.xex.run_bybit_ws(self.stopping), name="bybit-ws"),
            asyncio.create_task(self.deribit.run(self.stopping), name="deribit-ws"),
            asyncio.create_task(self.predict_ws.run(self.stopping), name="predict-ws"),
            asyncio.create_task(self.express_loop(), name="express"),
            asyncio.create_task(self.housekeeping_loop(), name="housekeeping"),
            asyncio.create_task(self.sync_live_orders_loop(), name="live-sync"),
            asyncio.create_task(self.console_snapshot_loop(), name="console-snap"),
        ]
        if self.mode == "live" and self.cfg.live_redeem_enabled and self.redeemer is not None:
            tasks.append(asyncio.create_task(self.live_redeem_loop(), name="live-redeem"))
        if self.mode == "live" and self.chain is not None:
            async def _init_chain_check() -> None:
                with contextlib.suppress(Exception):
                    await self.console_action({"action": "check"})
            tasks.append(asyncio.create_task(_init_chain_check(), name="init-chain-check"))

        try:
            await self.stopping.wait()
        finally:
            self.stopping.set()
            if self.console is not None:
                self.console.stop()
                self.console = None
            LOG.info("收到退出信号，停止交易循环并安全撤光活跃挂单...")
            for t in tasks:
                t.cancel()
            await asyncio.gather(*tasks, return_exceptions=True)
            inflight_all = list(self._inflight_submits) + list(self._inflight_cancels)
            if inflight_all:
                with contextlib.suppress(Exception):
                    await asyncio.wait_for(asyncio.gather(*inflight_all, return_exceptions=True), timeout=6.0)
            with contextlib.suppress(Exception):
                await asyncio.wait_for(self.cancel_all_open("进程优雅退出撤单"), timeout=15.0)


def compare_live_vs_shadow(live_db: Path, shadow_db: Path, track: str = "fast_vps") -> None:
    """1:1 offline comparison report between live `ledger.sqlite3` and local shadow `benchmark.sqlite3`."""
    if not live_db.exists():
        raise FileNotFoundError(f"未找到实盘账本: {live_db}")
    if not shadow_db.exists():
        raise FileNotFoundError(f"未找到影子盘账本: {shadow_db}")

    l_uri = f"file:{urllib.parse.quote(live_db.resolve().as_posix(), safe='/:')}?mode=ro"
    s_uri = f"file:{urllib.parse.quote(shadow_db.resolve().as_posix(), safe='/:')}?mode=ro"
    lcon = sqlite3.connect(l_uri, uri=True)
    lcon.row_factory = sqlite3.Row
    scon = sqlite3.connect(s_uri, uri=True)
    scon.row_factory = sqlite3.Row
    try:
        lfills = lcon.execute(
            "SELECT slug, spec_key, side, fill_ms, price, shares, notional_u, place_rtt_ms, "
            "slip_at_fill_c, is_hard_fill, markout_5s_c, markout_30s_c, outcome, realized_pnl_u "
            "FROM fills WHERE mode='live' ORDER BY fill_ms ASC"
        ).fetchall()
        if not lfills:
            print("实盘账本中暂无 live 成交记录。")
            return
        t0, t1 = int(lfills[0]["fill_ms"]) - 60_000, int(lfills[-1]["fill_ms"]) + 60_000
        l_slugs = {str(r["slug"]) for r in lfills}
        s_rows = scon.execute(
            "SELECT slug, spec_key, side, fill_ms, price, slip_at_fill_c, markout_5s_c, markout_30s_c, realized_edge_c, outcome "
            "FROM shadow_orders WHERE strategy_id=? AND track=? AND status='FILLED' AND fill_ms BETWEEN ? AND ?",
            (STRATEGY_ID, track, t0, t1),
        ).fetchall()

        def _avg(vals: list[float]) -> str:
            return f"{sum(vals)/len(vals):+.2f}¢" if vals else "N/A"

        l_edges = [
            ((1.0 if r["outcome"] == r["side"] else (0.5 if r["outcome"] == "tie" else 0.0)) - float(r["price"])) * 100.0
            for r in lfills if r["outcome"] in ("up", "down", "tie")
        ]
        l_mo5 = [float(r["markout_5s_c"]) for r in lfills if r["markout_5s_c"] is not None]
        l_hard = sum(int(r["is_hard_fill"] or 0) for r in lfills)
        l_pnl = sum(float(r["realized_pnl_u"] or 0.0) for r in lfills if r["realized_pnl_u"] is not None)

        s_edges = [float(r["realized_edge_c"]) for r in s_rows if r["realized_edge_c"] is not None]
        s_mo5 = [float(r["markout_5s_c"]) for r in s_rows if r["markout_5s_c"] is not None]
        s_slugs = {str(r["slug"]) for r in s_rows}
        overlap = len(l_slugs & s_slugs)

        print(f"=== V5-E 实盘 vs 本地影子盘 ({track}) 1:1 比对报告 ===")
        print(f"  时间范围: {fmt_bjt(t0)} ~ {fmt_bjt(t1)}")
        print(f"  实盘 LIVE : fills={len(lfills)} (HARD={l_hard}) | 窗口数={len(l_slugs)} | 实得Edge={_avg(l_edges)} | 5sMO={_avg(l_mo5)} | 已结PnL={l_pnl:+.2f}U")
        print(f"  影子 SHADOW: fills={len(s_rows)} | 窗口数={len(s_slugs)} | 实得Edge={_avg(s_edges)} | 5sMO={_avg(s_mo5)}")
        print(f"  同窗口重叠: {overlap}/{len(l_slugs)} 个实盘成交窗口在影子盘同样成交")
    finally:
        lcon.close()
        scon.close()


def setup_logging(cfg: Config) -> None:
    cfg.data_dir.mkdir(parents=True, exist_ok=True)

    class _BjtFormatter(logging.Formatter):
        def formatTime(self, record: logging.LogRecord, datefmt: str | None = None) -> str:
            t = dt.datetime.fromtimestamp(record.created, BEIJING)
            if datefmt:
                return t.strftime(datefmt)
            return t.strftime("%Y-%m-%d %H:%M:%S") + f",{int(record.msecs):03d}"

    formatter = _BjtFormatter("%(asctime)s [%(levelname)s] %(name)s: %(message)s")
    handlers: list[logging.Handler] = [
        logging.StreamHandler(sys.stdout),
        logging.handlers.RotatingFileHandler(
            cfg.data_dir / "bot.log", maxBytes=20 * 1024 * 1024, backupCount=5, encoding="utf-8"
        ),
    ]
    for h in handlers:
        h.setFormatter(formatter)
    logging.basicConfig(level=getattr(logging, cfg.log_level, logging.INFO), handlers=handlers, force=True)
    # Keep third-party wire loggers at WARNING so bot.log stays spotless & never leaks HTTP auth headers in DEBUG!
    for noisy in ("urllib3", "requests", "websockets", "websockets.client", "websockets.protocol", "asyncio"):
        logging.getLogger(noisy).setLevel(logging.WARNING)


def main() -> None:
    ap = argparse.ArgumentParser(description="Predict.fun V5-E Live Micro-Trader")
    ap.add_argument("--probe", action="store_true", help="只读探测行情、盘口与 V5-E 物理盾状态，不下单")
    ap.add_argument("--once", action="store_true", help="跑完单轮决策后退出")
    ap.add_argument("--live-check", action="store_true", help="只读体检 JWT、账户归属、USDT/BNB、5项授权与待领奖")
    ap.add_argument("--approve", action="store_true", help="补齐标准轨道 5 项链上授权")
    ap.add_argument("--approve-yield", action="store_true", help="同时补齐标准 + 收益型轨道授权")
    ap.add_argument("--redeem", action="store_true", help="执行一次已结算赢单自动领奖")
    ap.add_argument("--bench-cancel", action="store_true", help="实测带 JWT 的撤单 Keep-Alive 延迟（零挂单风险）")
    ap.add_argument("--bench-cancel-live", action="store_true", help="挂 5 轮 1¢ ($1) 远端测试单并秒撤，测真实端到端 RTT")
    ap.add_argument("--reset-stop-loss", action="store_true", help="人工解除 50U 总止损锁定文件并重置止损累计起点")
    ap.add_argument("--compare-shadow", metavar="BENCHMARK_DB", default="", help="将实盘账本与本地影子盘 benchmark.sqlite3 1:1 比对")
    args = ap.parse_args()

    base_dir = Path(__file__).resolve().parent
    readonly_cli = bool(
        args.probe or args.live_check or args.approve or args.approve_yield
        or args.redeem or args.bench_cancel or args.bench_cancel_live
        or args.reset_stop_loss or args.compare_shadow
    )
    cfg = Config.from_env(base_dir=base_dir, allow_live_cli_readonly=readonly_cli)

    if args.compare_shadow:
        compare_live_vs_shadow(cfg.data_dir / "ledger.sqlite3", Path(args.compare_shadow))
        return

    if args.reset_stop_loss:
        setup_logging(cfg)
        ledger = Ledger(cfg.data_dir)
        try:
            now_ms = int(time.time() * 1000)
            cleared = clear_stop_loss_lock(cfg.stop_loss_lock_path)
            ledger.reset_stop_loss_anchor(now_ms)
            print(f"✅ 已重置总止损锚点 ({fmt_bjt(now_ms)}) | 删除锁文件={'已删除' if cleared else '原本不存在'}")
        finally:
            ledger.close()
        return

    setup_logging(cfg)
    force_wallet = bool(args.live_check or args.approve or args.approve_yield or args.redeem or args.bench_cancel or args.bench_cancel_live)
    bot = V5ELiveBot(cfg, force_wallet_for_cli=force_wallet)

    async def _runner() -> None:
        loop = asyncio.get_running_loop()
        fallback_sigs: list[tuple[int, Any]] = []
        for sig in (signal.SIGINT, signal.SIGTERM):
            try:
                loop.add_signal_handler(sig, bot.stopping.set)
            except NotImplementedError:
                prev = signal.getsignal(sig)
                def _on_win_sig(_signum: int, _frame: Any) -> None:
                    if bot.stopping.is_set():
                        raise KeyboardInterrupt
                    loop.call_soon_threadsafe(bot.stopping.set)
                with contextlib.suppress(Exception):
                    signal.signal(sig, _on_win_sig)
                    fallback_sigs.append((sig, prev))
        try:
            if args.live_check:
                await bot.run_live_check()
            elif args.approve or args.approve_yield:
                await bot.run_approve(include_yield=args.approve_yield)
            elif args.redeem:
                await bot.run_redeem_once()
            elif args.bench_cancel or args.bench_cancel_live:
                await bot.run_bench_cancel(live_roundtrip=args.bench_cancel_live)
            elif args.probe:
                await bot.run_probe()
            else:
                await bot.run(once=args.once)
        finally:
            for sig, prev in fallback_sigs:
                with contextlib.suppress(Exception):
                    signal.signal(sig, prev)
            bot.close()

    try:
        asyncio.run(_runner())
    except KeyboardInterrupt:
        pass


if __name__ == "__main__":
    main()

"""Comprehensive Offline Unit, Parity, Risk-Cage, Live-Reconcile & Console Security Tests for V5-E Live."""
from __future__ import annotations

import asyncio
import io
import json
import math
import random
import sqlite3
import sys
import tarfile
import tempfile
import unittest
import zipfile
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from bot import V5ELiveBot, WindowState
from config import ALL_SPECS, Config
from console import WebConsoleServer
from feeds import OrderBook
from ledger import Ledger, clear_stop_loss_lock, read_stop_loss_lock
from predict_client import (
    ApiError,
    MarketMeta,
    OrderRejected,
    compute_buy_shares,
    limit_order_amounts,
    order_expiry,
)
from pricing_v5e import (
    bs_prob_up,
    build_vol_shape,
    compute_iv_ratio,
    compute_multiscale_vol,
    compute_sigma_har,
    quick_spot_base_prob,
    quick_xex_lead_prob,
)
from strategy_v5e import (
    STRATEGY_ID,
    L1PullState,
    MarketContext,
    check_v5e_physics_shield,
    compute_v5e_p_up,
    evaluate_v5e_cancel,
    evaluate_v5e_entry,
)


def _make_cfg(tmp: Path, extra: dict[str, str] | None = None) -> Config:
    env = {
        "MODE": "paper",
        "LIVE_TRADING_ALLOWED": "false",
        "DATA_DIR": str(tmp / "data"),
        "WEB_CONSOLE_ENABLED": "false",
    }
    if extra:
        env.update(extra)
    return Config.from_mapping(env, base_dir=tmp)


def _make_ctx(
    *,
    spec_key: str = "BTC-15M",
    slug: str = "btc-updown-15m-1700000100",
    asset: str = "BTC",
    symbol: str = "BTCUSDT",
    tf: str = "15m",
    start_ms: int = 1_700_000_100_000,
    end_ms: int = 1_700_001_000_000,
    now_ms: int = 1_700_000_300_000,
    line: float = 50_000.0,
    spot_mid: float = 50_080.0,
    sigma_har: float = 0.55,
    deribit_iv: float | None = 0.60,
    deribit_regime_ratio: float | None = 1.0,
    vol_shape_ratio: float = 1.0,
    xex_lead_bps: float | None = 1.5,
    perp_lead_bps: float = 0.5,
    perp_obi_5: float | None = 0.2,
    perp_ofi_5s: float | None = 0.1,
    perp_ofi_1s: float | None = None,
    spot_ofi_5s: float | None = 0.1,
    mom_3s_bps: float | None = 0.4,
    mom_10s_bps: float | None = 0.8,
    up_bid: float = 0.60,
    up_ask: float = 0.62,
    up_bid_sz: float = 100.0,
    up_ask_sz: float = 100.0,
    l1_state: L1PullState | None = None,
) -> MarketContext:
    bk = OrderBook(
        market_id="m1",
        up_bids=((up_bid, up_bid_sz),),
        up_asks=((up_ask, up_ask_sz),),
        fetched_ms=now_ms,
        source="ws",
    )
    st = l1_state if l1_state is not None else L1PullState()
    if l1_state is None:
        st.update(bk, now_ms)
    return MarketContext(
        spec_key=spec_key,
        slug=slug,
        asset=asset,
        symbol=symbol,
        tf=tf,
        start_ms=start_ms,
        end_ms=end_ms,
        line=line,
        spot_mid=spot_mid,
        spot_recv_ms=now_ms,
        sigma_har=sigma_har,
        deribit_iv=deribit_iv,
        deribit_regime_ratio=deribit_regime_ratio,
        vol_shape_ratio=vol_shape_ratio,
        xex_lead_bps=xex_lead_bps,
        okx_lead_bps=xex_lead_bps,
        bybit_lead_bps=xex_lead_bps,
        perp_lead_bps=perp_lead_bps,
        perp_obi_5=perp_obi_5,
        perp_ofi_5s=perp_ofi_5s,
        spot_ofi_5s=spot_ofi_5s,
        mom_3s_bps=mom_3s_bps,
        mom_10s_bps=mom_10s_bps,
        book=bk,
        l1_state=st,
        perp_ofi_1s=perp_ofi_1s,
    )


class TestConfigAndSizing(unittest.TestCase):
    def test_config_fail_closed_and_15m_only(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            p = Path(td)
            cfg = _make_cfg(p)
            self.assertFalse(cfg.is_live)
            self.assertEqual(cfg.markets, ("BTC-15M", "ETH-15M", "BNB-15M"))
            self.assertAlmostEqual(cfg.limit_for("BTC").order_usd, 1.50)
            self.assertEqual(cfg.limit_for("BTC").max_fills, 2)
            self.assertAlmostEqual(cfg.limit_for("ETH").order_usd, 1.02)
            self.assertAlmostEqual(cfg.limit_for("BNB").order_usd, 1.02)
            self.assertAlmostEqual(cfg.max_slot_risk_usd, 7.20)
            self.assertAlmostEqual(cfg.max_total_loss_usd, 50.00)

            # Reject 5m markets permanently
            with self.assertRaises(ValueError):
                _make_cfg(p, {"MARKETS": "BTC-5M,BTC-15M"})

            # Fail-closed: MODE=live without LIVE_TRADING_ALLOWED=true must fail!
            with self.assertRaises(ValueError):
                _make_cfg(p, {"MODE": "live", "LIVE_TRADING_ALLOWED": "false", "PREDICT_API_KEY": "k", "PREDICT_PRIVATE_KEY": "0x" + "11" * 32})

            # Secrets never appear in repr(cfg)
            cfg_sec = _make_cfg(p, {
                "PREDICT_API_KEY": "SUPER_SECRET_API_KEY",
                "PREDICT_PRIVATE_KEY": "0x" + "ab" * 32,
                "WEB_CONTROL_KEY": "MY_CONTROL_SECRET",
                "WEB_TOKEN": "MY_SECRET_TOKEN",
            })
            r = repr(cfg_sec)
            for s in ("SUPER_SECRET_API_KEY", "ababab", "MY_CONTROL_SECRET", "MY_SECRET_TOKEN"):
                self.assertNotIn(s, r)

    def test_buy_shares_quantization_never_under_min_usd(self) -> None:
        """Across ALL valid V5-E cent ticks [50c..95c], 5-sig-digit rounding MUST satisfy >= max($1, target_usd)."""
        for target_usd in (1.00, 1.02, 1.50):
            for cents in range(50, 96):
                px = cents / 100.0
                sh = compute_buy_shares(px, target_usd)
                amt = limit_order_amounts(True, px, sh)
                notional = amt["notional"] / 1e18
                self.assertGreaterEqual(notional, max(1.00, target_usd) - 1e-9, f"px={px} target={target_usd}")
                self.assertLessEqual(notional, target_usd + 0.015, f"excessive rounding px={px} target={target_usd}")

    def test_tightened_order_expiry(self) -> None:
        now_ms = 1_700_000_000_000
        # Far from end: end + 60s
        end_far = now_ms + 600_000
        self.assertEqual(order_expiry(end_far, now_ms), end_far // 1000 + 60)
        # Near end (<75s left): floored at now + 135s (Predict hard min is 120s)
        end_near = now_ms + 30_000
        self.assertEqual(order_expiry(end_near, now_ms), now_ms // 1000 + 135)


class TestShadowParityAndShields(unittest.TestCase):
    def test_bit_for_bit_parity_with_model_vs_book_lab(self) -> None:
        """Verify calibrated Stage-2 v2 zero-drift 15m pricing invariants (`df=6.5`, pure 4-scale HAR)."""
        p_gold = quick_xex_lead_prob(
            spot_mid=50_080.0, line=50_000.0, left_s=600.0, sigma_har=0.55,
            deribit_iv=0.60, deribit_regime_ratio=1.0, vol_shape_ratio=1.05,
            xex_lead_bps=1.8, perp_lead_bps=0.7, perp_obi_5=0.25, perp_ofi_5s=0.15,
            spot_ofi_5s=0.10, mom_10s_bps=1.2,
        )
        p_spot = quick_spot_base_prob(
            spot_mid=50_080.0, line=50_000.0, left_s=600.0, sigma_har=0.55,
            deribit_iv=0.60, deribit_regime_ratio=1.0, vol_shape_ratio=1.05,
        )
        p_direct = bs_prob_up(50_080.0, 50_000.0, 0.55, 600.0, df=6.5)
        self.assertIsNotNone(p_gold)
        self.assertIsNotNone(p_spot)
        self.assertIsNotNone(p_direct)
        assert p_gold is not None and p_spot is not None and p_direct is not None
        # Zero fake drift & pure 4-scale sigma_har (decoupled from Deribit VRP inflation)
        self.assertAlmostEqual(p_gold, p_spot, places=12)
        self.assertAlmostEqual(p_gold, p_direct, places=12)
        self.assertAlmostEqual(p_gold, 0.7739573147312351, places=12)

        rng = random.Random(20261205)
        for i in range(100):
            spot = rng.uniform(300.0, 100_000.0)
            line = spot * math.exp(rng.uniform(-0.008, 0.008))
            left_s = rng.uniform(5.0, 895.0)
            sig_har = rng.uniform(0.06, 1.80)
            d_iv = rng.uniform(0.10, 1.60) if (i % 3 != 0) else None
            d_reg = rng.uniform(0.60, 1.80) if (i % 4 != 0) else None
            vsr = rng.uniform(0.60, 1.60)

            p_a = quick_xex_lead_prob(
                spot_mid=spot, line=line, left_s=left_s, sigma_har=sig_har,
                deribit_iv=d_iv, deribit_regime_ratio=d_reg, vol_shape_ratio=vsr,
                xex_lead_bps=4.0, perp_obi_5=0.95, perp_ofi_5s=0.90, mom_10s_bps=8.0,
            )
            p_b = quick_xex_lead_prob(
                spot_mid=spot, line=line, left_s=left_s, sigma_har=sig_har,
                deribit_iv=d_iv, deribit_regime_ratio=d_reg, vol_shape_ratio=0.65,
                xex_lead_bps=-4.0, perp_obi_5=-0.95, perp_ofi_5s=-0.90, mom_10s_bps=-8.0,
            )
            self.assertEqual(p_a, p_b)

            r_live = compute_iv_ratio(sigma_har=sig_har, deribit_iv=d_iv, deribit_regime_ratio=d_reg, vol_shape_ratio=vsr)
            expected_r: float | None = (d_iv / sig_har) if d_iv is not None else d_reg
            if expected_r is None:
                self.assertIsNone(r_live)
            else:
                self.assertIsNotNone(r_live)
                assert r_live is not None
                self.assertLess(abs(r_live - expected_r), 1e-12)

    def test_fail_closed_physical_shields(self) -> None:
        now_ms = 1_700_000_300_000
        # Valid context passes
        ctx_ok = _make_ctx(now_ms=now_ms)
        self.assertTrue(check_v5e_physics_shield(ctx_ok, 1, 600.0).passed)

        # 1) left_s < 120s blocked, 120.0s passes
        self.assertFalse(check_v5e_physics_shield(ctx_ok, 1, 119.9).passed)
        self.assertTrue(check_v5e_physics_shield(ctx_ok, 1, 120.0).passed)
        # 2) sigma_har > 1.50 blocked, NaN blocked
        self.assertFalse(check_v5e_physics_shield(_make_ctx(now_ms=now_ms, sigma_har=1.51), 1, 600.0).passed)
        self.assertFalse(check_v5e_physics_shield(_make_ctx(now_ms=now_ms, sigma_har=float("nan")), 1, 600.0).passed)
        # 3) Missing Deribit IV & missing regime ratio -> Fail-Closed!
        self.assertFalse(check_v5e_physics_shield(_make_ctx(now_ms=now_ms, deribit_iv=None, deribit_regime_ratio=None), 1, 600.0).passed)
        # 4) Un-discounted iv_ratio (`deribit_iv / sigma_har`, V5_MAX_IV_RATIO=1.60):
        #    - Quiet Asian noon (sig_har=0.63, deribit_iv=0.863 -> 1.37 <= 1.60) -> PASSES!
        sh_norm = check_v5e_physics_shield(
            _make_ctx(now_ms=now_ms, sigma_har=0.63, deribit_iv=0.863, vol_shape_ratio=0.85), 1, 600.0
        )
        self.assertTrue(sh_norm.passed)
        self.assertAlmostEqual(sh_norm.iv_ratio or 0.0, 0.863 / 0.63, places=6)
        #    - Elevated IV surge vs realized vol: sig_har=0.70, deribit_iv=1.15 -> 1.6429 > 1.60 -> BLOCKED!
        sh_quiet = check_v5e_physics_shield(
            _make_ctx(now_ms=now_ms, sigma_har=0.70, deribit_iv=1.15, vol_shape_ratio=0.85), 1, 600.0
        )
        self.assertFalse(sh_quiet.passed)
        self.assertAlmostEqual(sh_quiet.iv_ratio or 0.0, 1.15 / 0.70, places=6)
        #    - Pre-event extreme IV surge: deribit_iv=2.00 -> 2.857 > 1.60 -> BLOCKED!
        sh_event = check_v5e_physics_shield(
            _make_ctx(now_ms=now_ms, sigma_har=0.70, deribit_iv=2.00, vol_shape_ratio=0.85), 1, 600.0
        )
        self.assertFalse(sh_event.passed)
        self.assertGreater(sh_event.iv_ratio or 0.0, 1.60)
        #    - Neutral shape (1.0): 0.85 / 0.50 = 1.70 > 1.60 -> BLOCKED!
        self.assertFalse(check_v5e_physics_shield(_make_ctx(now_ms=now_ms, sigma_har=0.50, deribit_iv=0.85), 1, 600.0).passed)
        #    - BNB proxy (deribit_iv=None): returns deribit_regime_ratio directly without double-dividing!
        sh_bnb_ok = check_v5e_physics_shield(
            _make_ctx(now_ms=now_ms, asset="BNB", sigma_har=0.70, deribit_iv=None, deribit_regime_ratio=1.40, vol_shape_ratio=0.85),
            1, 600.0,
        )
        self.assertTrue(sh_bnb_ok.passed)
        self.assertAlmostEqual(sh_bnb_ok.iv_ratio or 0.0, 1.40, places=6)
        sh_bnb_hi = check_v5e_physics_shield(
            _make_ctx(now_ms=now_ms, asset="BNB", sigma_har=0.70, deribit_iv=None, deribit_regime_ratio=1.65, vol_shape_ratio=0.85),
            1, 600.0,
        )
        self.assertFalse(sh_bnb_hi.passed)
        self.assertAlmostEqual(sh_bnb_hi.iv_ratio or 0.0, 1.65, places=6)
        # 5) L1 depth missing (uninitialized L1PullState) -> Fail-Closed!
        self.assertFalse(check_v5e_physics_shield(_make_ctx(now_ms=now_ms, l1_state=L1PullState()), 1, 600.0).passed)
        # 6) L1 pull > 25% blocked
        st = L1PullState()
        st.update(OrderBook("m1", ((0.60, 100.0),), ((0.62, 100.0),), now_ms - 400, "ws"), now_ms - 400)
        ctx_pull = _make_ctx(now_ms=now_ms, up_bid=0.60, up_bid_sz=70.0, l1_state=st)
        st.update(ctx_pull.book, now_ms)  # type: ignore[arg-type]
        sh = check_v5e_physics_shield(ctx_pull, 1, 600.0)
        self.assertFalse(sh.passed)
        self.assertAlmostEqual(sh.l1_pull or 0.0, 0.30, places=3)

    def test_exact_cancel_shields_and_15s_ttl(self) -> None:
        now_ms = 1_700_000_300_000
        ctx = _make_ctx(now_ms=now_ms, up_bid=0.60, up_ask=0.62, spot_mid=50_150.0)
        p_up = compute_v5e_p_up(ctx, now_ms)
        assert p_up is not None and p_up > 0.65
        base_order = {
            "slug": ctx.slug,
            "side": "up",
            "price": 0.60,
            "created_ms": now_ms - 5_000,
            "model_p_at_place": p_up,
        }
        # Calm book -> no cancel
        self.assertIsNone(evaluate_v5e_cancel(base_order, ctx, now_ms, p_up, is_book_event=True))
        # Exact 15s TTL triggers
        old_ord = {**base_order, "created_ms": now_ms - 15_000}
        sig = evaluate_v5e_cancel(old_ord, ctx, now_ms, p_up, is_book_event=False)
        self.assertIsNotNone(sig)
        assert sig is not None
        self.assertEqual(sig.source, "ttl")
        # xex <= -1.2bp triggers
        sig = evaluate_v5e_cancel(base_order, _make_ctx(now_ms=now_ms, xex_lead_bps=-1.25), now_ms, p_up, is_book_event=False)
        self.assertIsNotNone(sig)
        assert sig is not None
        self.assertEqual(sig.source, "xex_shield")
        # perp <= -1.5bp triggers
        sig = evaluate_v5e_cancel(base_order, _make_ctx(now_ms=now_ms, perp_lead_bps=-1.6), now_ms, p_up, is_book_event=False)
        self.assertIsNotNone(sig)
        assert sig is not None
        self.assertEqual(sig.source, "perp_shield")
        # perp obi + ofi double-flip hysteresis: (-0.55/-0.40) stays inside deadband, (-0.70/-0.55) triggers cancel!
        self.assertIsNone(evaluate_v5e_cancel(base_order, _make_ctx(now_ms=now_ms, spot_mid=50_150.0, perp_obi_5=-0.55, perp_ofi_5s=-0.40), now_ms, p_up, is_book_event=False))
        sig = evaluate_v5e_cancel(base_order, _make_ctx(now_ms=now_ms, spot_mid=50_150.0, perp_obi_5=-0.70, perp_ofi_5s=-0.55), now_ms, p_up, is_book_event=False)
        self.assertIsNotNone(sig)
        assert sig is not None
        self.assertEqual(sig.source, "perp_shield")
        # mom3 <= -2.0 triggers
        sig = evaluate_v5e_cancel(base_order, _make_ctx(now_ms=now_ms, mom_3s_bps=-2.1), now_ms, p_up, is_book_event=False)
        self.assertIsNotNone(sig)
        assert sig is not None
        self.assertEqual(sig.source, "spot_shield")
        # dp_spot <= -1.8c triggers on real spot_mid drop (decoupled from perp_obi_5)
        ctx_drop = _make_ctx(now_ms=now_ms, spot_mid=50_090.0)
        sig = evaluate_v5e_cancel(base_order, ctx_drop, now_ms, p_up, is_book_event=False)
        self.assertIsNotNone(sig)
        assert sig is not None
        self.assertEqual(sig.source, "spot_shield")
        # edge < 0.0c triggers edge_decay (fair value dropped below our bid); +0.2c stays resting
        self.assertIsNone(evaluate_v5e_cancel({**base_order, "model_p_at_place": 0.605}, ctx, now_ms, 0.602, is_book_event=False))
        sig = evaluate_v5e_cancel({**base_order, "model_p_at_place": 0.605}, ctx, now_ms, 0.599, is_book_event=False)
        self.assertIsNotNone(sig)
        assert sig is not None
        self.assertEqual(sig.source, "edge_decay")
        # drift >= 2c triggers ONLY on is_book_event=True
        ctx_drift = _make_ctx(now_ms=now_ms, up_bid=0.62, up_ask=0.64, spot_mid=50_150.0)
        self.assertIsNone(evaluate_v5e_cancel(base_order, ctx_drift, now_ms, p_up, is_book_event=False))
        sig_d = evaluate_v5e_cancel(base_order, ctx_drift, now_ms, p_up, is_book_event=True)
        self.assertIsNotNone(sig_d)
        assert sig_d is not None
        self.assertEqual(sig_d.source, "drift")


class TestRiskCageAndStopLoss(unittest.TestCase):
    def test_scheme_c_slot_cap_and_worst_case_50u_guard(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            cfg = _make_cfg(Path(td), {"REQUIRE_TOP_IMPROVE": "false"})
            cfg_strict = _make_cfg(Path(td), {"REQUIRE_TOP_IMPROVE": "true"})
            now_ms = 1_700_000_300_000
            # Build clean UP divergence inside <=5.0c vs BookMid (63/65c mid=64c, p_up ~ 0.67 -> +3.0c <= 5.0c)
            ctx_btc = _make_ctx(now_ms=now_ms, spot_mid=50_050.0, up_bid=0.63, up_ask=0.65)
            intent, note = evaluate_v5e_entry(
                cfg_strict, ctx_btc, now_ms,
                market_fill_count=0, market_risk_usd=0.0, slot_risk_usd=0.0,
                unsettled_risk_usd=0.0, cum_realized_pnl=0.0,
            )
            self.assertIsNotNone(intent, note)
            assert intent is not None
            self.assertEqual(intent.side, "up")
            # 2c spread (63/65c) -> model-led +1c improve to 64c (strictly <= bid1 + 1c)
            self.assertAlmostEqual(intent.price, 0.64)
            self.assertGreaterEqual(intent.notional_u, 1.50 - 1e-6)
            self.assertLessEqual(intent.notional_u, 1.52)

            # Verify model-led pricing (margin=0.8c, Model-BookMid<=3.5c, no Ask1 pre-block in live mode):
            # 1) 1c spread (60/61c) with p_up=0.635 (Mod-Mid=+3.0c<=3.5c):
            #    - Live (allow_cross_ask_probe=True): probes 61c (+1c ahead of stale Ask1 via isPostOnly)!
            #    - Paper (allow_cross_ask_probe=False): caps to 60c (Ask1 - 1c)
            ctx_sp1 = _make_ctx(now_ms=now_ms, spot_mid=50_050.0, up_bid=0.60, up_ask=0.61)
            it_sp1_live, n_sp1_live = evaluate_v5e_entry(
                cfg, ctx_sp1, now_ms,
                market_fill_count=0, market_risk_usd=0.0, slot_risk_usd=0.0,
                unsettled_risk_usd=0.0, cum_realized_pnl=0.0, p_up=0.635,
                allow_cross_ask_probe=True,
            )
            self.assertIsNotNone(it_sp1_live, n_sp1_live)
            assert it_sp1_live is not None
            self.assertAlmostEqual(it_sp1_live.price, 0.61)
            it_sp1, n_sp1 = evaluate_v5e_entry(
                cfg, ctx_sp1, now_ms,
                market_fill_count=0, market_risk_usd=0.0, slot_risk_usd=0.0,
                unsettled_risk_usd=0.0, cum_realized_pnl=0.0, p_up=0.635,
                allow_cross_ask_probe=False,
            )
            self.assertIsNotNone(it_sp1, n_sp1)
            assert it_sp1 is not None
            self.assertAlmostEqual(it_sp1.price, 0.60)
            # 1b) 1c spread (60/61c): p_up=0.607 (margin<0.8c -> px_model=59c<Bid1) BLOCKED; p_up=0.609 -> px_model=60c PASSES!
            it_sp1_blk, _ = evaluate_v5e_entry(
                cfg, ctx_sp1, now_ms,
                market_fill_count=0, market_risk_usd=0.0, slot_risk_usd=0.0,
                unsettled_risk_usd=0.0, cum_realized_pnl=0.0, p_up=0.607,
            )
            self.assertIsNone(it_sp1_blk)
            it_sp1_ok, n_sp1_ok = evaluate_v5e_entry(
                cfg, ctx_sp1, now_ms,
                market_fill_count=0, market_risk_usd=0.0, slot_risk_usd=0.0,
                unsettled_risk_usd=0.0, cum_realized_pnl=0.0, p_up=0.609,
            )
            self.assertIsNotNone(it_sp1_ok, n_sp1_ok)
            assert it_sp1_ok is not None
            self.assertAlmostEqual(it_sp1_ok.price, 0.60)
            # 2) 4c spread (60/64c, mid=62c) with p_up=0.650 (Mod-Mid=+3.0c<=3.5c) -> anti-overpay caps strictly to 61c (NOT 64c!)
            ctx_sp4 = _make_ctx(now_ms=now_ms, spot_mid=50_050.0, up_bid=0.60, up_ask=0.64)
            it_sp4, n_sp4 = evaluate_v5e_entry(
                cfg, ctx_sp4, now_ms,
                market_fill_count=0, market_risk_usd=0.0, slot_risk_usd=0.0,
                unsettled_risk_usd=0.0, cum_realized_pnl=0.0, p_up=0.650,
            )
            self.assertIsNotNone(it_sp4, n_sp4)
            assert it_sp4 is not None
            self.assertAlmostEqual(it_sp4.price, 0.61)
            self.assertAlmostEqual(it_sp4.edge_c, 4.0, places=4)
            # 3) 2c spread (63/65c) with p_up=0.656 (px_model=64c = Bid1+1c) -> strict REQUIRE_TOP_IMPROVE passes at 64c!
            it_i3, n_i3 = evaluate_v5e_entry(
                cfg_strict, ctx_btc, now_ms,
                market_fill_count=0, market_risk_usd=0.0, slot_risk_usd=0.0,
                unsettled_risk_usd=0.0, cum_realized_pnl=0.0, p_up=0.656,
            )
            self.assertIsNotNone(it_i3, n_i3)
            assert it_i3 is not None
            self.assertAlmostEqual(it_i3.price, 0.64)
            self.assertAlmostEqual(it_i3.edge_c, 1.6, places=4)
            # 3b) 2c spread (63/65c) with p_up=0.637 (px_model=62c < Bid1=63c) -> BLOCKED when allow_bid2=False!
            it_blk, _ = evaluate_v5e_entry(
                cfg, ctx_btc, now_ms,
                market_fill_count=0, market_risk_usd=0.0, slot_risk_usd=0.0,
                unsettled_risk_usd=0.0, cum_realized_pnl=0.0, p_up=0.637,
            )
            self.assertIsNone(it_blk)
            # 4) 2c spread at MAX_PRICE boundary (95/97c, mid=96c): p_up=0.959 -> px_model=95c (Bid1)
            ctx_cap = _make_ctx(now_ms=now_ms, spot_mid=50_050.0, up_bid=0.95, up_ask=0.97)
            it_cap, n_cap = evaluate_v5e_entry(
                cfg, ctx_cap, now_ms,
                market_fill_count=0, market_risk_usd=0.0, slot_risk_usd=0.0,
                unsettled_risk_usd=0.0, cum_realized_pnl=0.0, p_up=0.959,
            )
            self.assertIsNotNone(it_cap, n_cap)
            assert it_cap is not None
            self.assertAlmostEqual(it_cap.price, 0.95)
            # 4b) Strict REQUIRE_TOP_IMPROVE=True: paper 1c spread (capped to 60c < 61c), ask-wall, & 95/97c at 95c MUST be blocked!
            it_sp1_strict, n_sp1_strict = evaluate_v5e_entry(
                cfg_strict, ctx_sp1, now_ms,
                market_fill_count=0, market_risk_usd=0.0, slot_risk_usd=0.0,
                unsettled_risk_usd=0.0, cum_realized_pnl=0.0, p_up=0.635,
                allow_cross_ask_probe=False,
            )
            self.assertIsNone(it_sp1_strict)
            self.assertIn("仅抢队首未达", n_sp1_strict)
            it_wall_strict, n_wall_strict = evaluate_v5e_entry(
                cfg_strict, ctx_sp1, now_ms,
                market_fill_count=0, market_risk_usd=0.0, slot_risk_usd=0.0,
                unsettled_risk_usd=0.0, cum_realized_pnl=0.0, p_up=0.625,
                post_only_walls={"up": 0.61}, allow_cross_ask_probe=True,
            )
            self.assertIsNone(it_wall_strict)
            self.assertIn("撞卖一墙", n_wall_strict)
            it_cap_strict, _ = evaluate_v5e_entry(
                cfg_strict, ctx_cap, now_ms,
                market_fill_count=0, market_risk_usd=0.0, slot_risk_usd=0.0,
                unsettled_risk_usd=0.0, cum_realized_pnl=0.0, p_up=0.959,
            )
            self.assertIsNone(it_cap_strict)

            # 5) Anti-10ms-self-cancel pre-entry guards: mom3 <= -2.0bp, perp_lead <= -1.5bp, perp_obi<=-0.45 & ofi<=-0.35 MUST block entry!
            ctx_m3 = _make_ctx(now_ms=now_ms, spot_mid=50_050.0, up_bid=0.60, up_ask=0.62, mom_3s_bps=-2.5)
            it_m3, n_m3 = evaluate_v5e_entry(
                cfg_strict, ctx_m3, now_ms,
                market_fill_count=0, market_risk_usd=0.0, slot_risk_usd=0.0,
                unsettled_risk_usd=0.0, cum_realized_pnl=0.0, p_up=0.635,
            )
            self.assertIsNone(it_m3)
            self.assertIn("币安3s逆向", n_m3)

            ctx_pl = _make_ctx(now_ms=now_ms, spot_mid=50_050.0, up_bid=0.60, up_ask=0.62, perp_lead_bps=-1.6)
            it_pl, n_pl = evaluate_v5e_entry(
                cfg_strict, ctx_pl, now_ms,
                market_fill_count=0, market_risk_usd=0.0, slot_risk_usd=0.0,
                unsettled_risk_usd=0.0, cum_realized_pnl=0.0, p_up=0.635,
            )
            self.assertIsNone(it_pl)
            self.assertIn("永续逆向", n_pl)

            ctx_oo = _make_ctx(now_ms=now_ms, spot_mid=50_050.0, up_bid=0.60, up_ask=0.62, perp_obi_5=-0.50, perp_ofi_5s=-0.40)
            it_oo, n_oo = evaluate_v5e_entry(
                cfg_strict, ctx_oo, now_ms,
                market_fill_count=0, market_risk_usd=0.0, slot_risk_usd=0.0,
                unsettled_risk_usd=0.0, cum_realized_pnl=0.0, p_up=0.64,
            )
            self.assertIsNone(it_oo)
            self.assertIn("永续深度+OFI逆向", n_oo)

            # 2 fills reached -> blocked!
            it2, n2 = evaluate_v5e_entry(
                cfg, ctx_btc, now_ms,
                market_fill_count=2, market_risk_usd=3.00, slot_risk_usd=3.00,
                unsettled_risk_usd=3.00, cum_realized_pnl=0.0,
            )
            self.assertIsNone(it2)
            self.assertIn("本局已满", n2)

            # Same-slot risk cap ($7.20) blocks order pushing above $7.20
            it3, n3 = evaluate_v5e_entry(
                cfg, ctx_btc, now_ms,
                market_fill_count=1, market_risk_usd=1.50, slot_risk_usd=6.10,
                unsettled_risk_usd=6.10, cum_realized_pnl=0.0,
            )
            self.assertIsNone(it3)
            self.assertIn("单局三币总风险超限", n3)

            # Worst-case -$50 pre-trade guard: cum_pnl = -48.60, new BTC $1.50 -> -50.10 <= -50 -> blocked!
            it4, n4 = evaluate_v5e_entry(
                cfg, ctx_btc, now_ms,
                market_fill_count=0, market_risk_usd=0.0, slot_risk_usd=0.0,
                unsettled_risk_usd=0.0, cum_realized_pnl=-48.60,
            )
            self.assertIsNone(it4)
            self.assertIn("止损线", n4)

    def test_global_50u_stop_loss_persists_lock_and_blocks_restart(self) -> None:
        async def _run() -> None:
            with tempfile.TemporaryDirectory() as td:
                p = Path(td)
                cfg = _make_cfg(p, {"MAX_TOTAL_LOSS_USD": "50.0"})
                bot = V5ELiveBot(cfg)
                try:
                    now_ms = bot.now_ms()
                    # Seed a settled market with -$50.50 realized loss
                    slug = "btc-updown-15m-1700000100"
                    bot.ledger.upsert_market(slug, "m1", "BTC-15M", "BTC", "15m", now_ms - 900_000, now_ms - 10_000, 50_000.0, True, now_ms)
                    bot.ledger.record_fill(
                        order_hash="0x" + "1" * 64, order_id="o1", mode="paper", strategy=STRATEGY_ID,
                        slug=slug, spec_key="BTC-15M", asset="BTC", tf="15m", side="up",
                        fill_ms=now_ms - 300_000, shares=84.1667, price=0.60, source="paper",
                        place_rtt_ms=0, fill_book_mid=0.61, ctx_json="{}", fee_u=0.0,
                    )
                    bot.ledger.settle_market(slug, "down", 49_000.0, official=True, now_ms=now_ms)
                    self.assertLessEqual(bot.ledger.cumulative_realized_pnl("paper"), -50.0)

                    # Seed an active order to verify stop-loss cancels it!
                    bot.ledger.record_order_prepared(
                        order_hash="0x" + "2" * 64, salt=2, mode="paper", strategy=STRATEGY_ID,
                        slug="btc-updown-15m-1700001000", market_id="m2", spec_key="BTC-15M",
                        asset="BTC", tf="15m", start_ms=now_ms, side="up", price=0.60, shares=2.5,
                        notional_u=1.50, created_ms=now_ms, expiry_ms=now_ms + 900_000,
                        model_p_at_place=0.68, edge_at_place_c=8.0, placed_bid=0.60, placed_ask=0.62,
                        ctx_place_json="{}",
                    )
                    bot.ledger.update_order("0x" + "2" * 64, order_id="o2", status="open", now_ms=now_ms)

                    await bot.step_keys(["BTC-15M"], allow_place=True, wait_submits=True)
                    self.assertTrue(bot.stop_loss_tripped)
                    self.assertTrue(bot.stopping.is_set())
                    self.assertEqual(len(bot.ledger.active_orders("paper")), 0)
                    lock = read_stop_loss_lock(cfg.stop_loss_lock_path)
                    self.assertIsNotNone(lock)
                    assert lock is not None
                    self.assertTrue(lock.get("locked"))
                finally:
                    bot.close()

                # New bot instance MUST immediately refuse to run while STOP_LOSS_LOCK.json exists!
                bot2 = V5ELiveBot(cfg)
                try:
                    await bot2.run(once=True)
                    self.assertTrue(bot2.stop_loss_tripped)
                finally:
                    bot2.close()

                # Manual unlock + anchor reset clears lock & resets cumulative PnL anchor cleanly!
                self.assertTrue(clear_stop_loss_lock(cfg.stop_loss_lock_path))
                ld = Ledger(cfg.data_dir)
                try:
                    ld.reset_stop_loss_anchor(bot.now_ms() + 1000)
                    self.assertAlmostEqual(ld.cumulative_realized_pnl("paper"), 0.0)
                finally:
                    ld.close()

        asyncio.run(_run())


class TestLiveReconcileAndInflightCancel(unittest.TestCase):
    def test_http_409_stays_unknown_and_inflight_cancel_fires(self) -> None:
        async def _run() -> None:
            with tempfile.TemporaryDirectory() as td:
                p = Path(td)
                cfg = _make_cfg(p)
                bot = V5ELiveBot(cfg)
                bot.mode = "live"  # test live state machine with mocked API!
                try:
                    now_ms = bot.now_ms()
                    spec = ALL_SPECS["BTC-15M"]
                    st_ms, en_ms = spec.current_window(now_ms)
                    slug = spec.slug_of(st_ms)
                    ws = WindowState(spec=spec, start_ms=st_ms, end_ms=en_ms, slug=slug)
                    ws.meta = MarketMeta(
                        market_id="m1", slug=slug, condition_id="0x" + "1" * 64, question="q",
                        status="OPEN", trading_status="OPEN", fee_bps=200, neg_risk=False,
                        yield_bearing=False, up_token="1", down_token="2", up_index_set=1,
                        down_index_set=2, up_is_first=True, start_price=50_000.0,
                        resolved_outcome=None, fetched_ms=now_ms,
                    )
                    bot.windows[spec.key] = ws
                    bot.ledger.upsert_market(slug, "m1", spec.key, "BTC", "15m", st_ms, en_ms, 50_000.0, True, now_ms)

                    # 1) Prepare order & simulate HTTP 409 / timeout on create_order
                    oh1 = "0x" + "a" * 64
                    bot.ledger.record_order_prepared(
                        order_hash=oh1, salt=1, mode="live", strategy=STRATEGY_ID, slug=slug,
                        market_id="m1", spec_key=spec.key, asset="BTC", tf="15m", start_ms=st_ms,
                        side="up", price=0.60, shares=2.5, notional_u=1.50, created_ms=now_ms,
                        expiry_ms=en_ms + 60_000, model_p_at_place=0.68, edge_at_place_c=8.0,
                        placed_bid=0.60, placed_ask=0.62, ctx_place_json="{}",
                    )

                    async def _raise_timeout(_body: dict, **_kw: Any) -> dict[str, str]:
                        raise ApiError("网络错误: read timeout", status=0)

                    bot.api.create_order = _raise_timeout  # type: ignore[method-assign]
                    intent_stub = type("I", (), {"side": "up", "edge_c": 8.0})()
                    meta_stub = {"price": 0.60, "shares": 2.5, "notional_usd": 1.50}
                    await bot._submit_live_order((oh1, {}, meta_stub, intent_stub, ws, now_ms))  # type: ignore[arg-type]

                    row1 = bot.ledger.get_order(oh1)
                    self.assertIsNotNone(row1)
                    assert row1 is not None
                    self.assertEqual(row1["status"], "unknown")
                    # Slot & risk cap MUST remain reserved while `unknown`!
                    self.assertGreaterEqual(bot.ledger.slot_risk_usd(st_ms, "live"), 1.49)

                    # 2) In-flight cancel (`在途即撤`): arm cancel while POST /orders is awaiting!
                    oh2 = "0x" + "b" * 64
                    bot.ledger.record_order_prepared(
                        order_hash=oh2, salt=2, mode="live", strategy=STRATEGY_ID, slug=slug,
                        market_id="m1", spec_key=spec.key, asset="BTC", tf="15m", start_ms=st_ms,
                        side="up", price=0.60, shares=2.5, notional_u=1.50, created_ms=now_ms,
                        expiry_ms=en_ms + 60_000, model_p_at_place=0.68, edge_at_place_c=8.0,
                        placed_bid=0.60, placed_ask=0.62, ctx_place_json="{}",
                    )
                    removed_calls: list[list[str]] = []

                    async def _slow_create(_body: dict, **_kw: Any) -> dict[str, str]:
                        bot._cancel_on_submit[oh2] = ("xex_shield", "OKX逆向急跳")
                        return {"order_id": "oid-999", "hash": oh2, "code": "OK"}

                    async def _mock_remove(ids: list[str]) -> dict[str, list[str]]:
                        removed_calls.append(list(ids))
                        return {"removed": list(ids), "noop": []}

                    bot.api.create_order = _slow_create  # type: ignore[method-assign]
                    bot.api.remove_orders = _mock_remove  # type: ignore[method-assign]
                    await bot._submit_live_order((oh2, {}, meta_stub, intent_stub, ws, now_ms))  # type: ignore[arg-type]
                    self.assertEqual(removed_calls, [["oid-999"]])
                    row2 = bot.ledger.get_order(oh2)
                    assert row2 is not None
                    self.assertEqual(row2["status"], "cancelled_pending_check")
                    self.assertEqual(row2["inflight_cancel"], 1)
                finally:
                    bot.close()

        asyncio.run(_run())


class TestConsoleSecurityAndDrain(unittest.TestCase):
    def test_console_fail_closed_hmac_lockout_drain_and_export(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            p = Path(td)
            # Create a dummy .env file with secret to verify log export NEVER includes .env!
            (p / ".env").write_text("PREDICT_PRIVATE_KEY=SUPER_SECRET_NEVER_EXPORT\n", encoding="utf-8")
            cfg = _make_cfg(p)
            bot = V5ELiveBot(cfg)
            try:
                # 1) Non-loopback without key -> 403 Fail-Closed!
                c_bad = WebConsoleServer(bot, None, host="0.0.0.0", port=8788, control_key="")
                st, _, _ = c_bad.dispatch("GET", "/api/state", {}, peer_ip="1.2.3.4")
                self.assertEqual(st, 403)
                # /health still returns 200 ok
                st_h, _, body_h = c_bad.dispatch("GET", "/health", {}, peer_ip="127.0.0.1")
                self.assertEqual((st_h, body_h), (200, b"ok"))

                # 2) Loopback rejects proxied non-loopback X-Forwarded-For without key!
                c_lo = WebConsoleServer(bot, None, host="127.0.0.1", port=8788, control_key="")
                st_xff, _, _ = c_lo.dispatch("GET", "/api/state", {"X-Forwarded-For": "8.8.8.8"}, peer_ip="127.0.0.1")
                self.assertEqual(st_xff, 403)

                # 3) Token prefix + HMAC key + 5-try IP lockout
                c_sec = WebConsoleServer(bot, None, host="0.0.0.0", port=8788, token="sec99", control_key="StrongPass!1")
                self.assertEqual(c_sec.dispatch("GET", "/api/state", {"X-Control-Key": "StrongPass!1"})[0], 404)
                st_ok, _, body_ok = c_sec.dispatch("GET", "/p/sec99/api/state", {"X-Control-Key": "StrongPass!1"})
                self.assertEqual(st_ok, 200)
                snap = json.loads(body_ok.decode("utf-8"))
                self.assertEqual(snap["strategy"], STRATEGY_ID)

                for _ in range(5):
                    self.assertEqual(c_sec.dispatch("GET", "/p/sec99/api/state", {"X-Control-Key": "wrong"}, peer_ip="9.9.9.9")[0], 403)
                self.assertEqual(c_sec.dispatch("GET", "/p/sec99/api/state", {"X-Control-Key": "StrongPass!1"}, peer_ip="9.9.9.9")[0], 429)

                # 4) Safe log export (.zip default + .tar.gz fallback) contains ledger.sqlite3 + snapshot_now.json and NEVER .env
                st_exp, ctype_exp, zip_bytes = c_sec.dispatch(
                    "POST", "/p/sec99/api/export-logs", {"X-Control-Key": "StrongPass!1"}, b'{"format":"zip"}'
                )
                self.assertEqual(st_exp, 200)
                self.assertEqual(ctype_exp, "application/zip")
                with zipfile.ZipFile(io.BytesIO(zip_bytes), mode="r") as zf:
                    names = zf.namelist()
                    self.assertIn("ledger.sqlite3", names)
                    self.assertIn("snapshot_now.json", names)
                    self.assertNotIn(".env", names)

                st_tgz, ctype_tgz, tar_bytes = c_sec.dispatch(
                    "POST", "/p/sec99/api/export-logs", {"X-Control-Key": "StrongPass!1"}, b'{"format":"tar.gz"}'
                )
                self.assertEqual(st_tgz, 200)
                self.assertEqual(ctype_tgz, "application/gzip")
                with tarfile.open(fileobj=io.BytesIO(tar_bytes), mode="r:gz") as tf:
                    self.assertIn("ledger.sqlite3", tf.getnames())
                    self.assertNotIn(".env", tf.getnames())

                # 5) Drain action cancels resting orders and sets drain_ready=True
                async def _test_drain() -> None:
                    now_ms = bot.now_ms()
                    bot.ledger.record_order_prepared(
                        order_hash="0x" + "c" * 64, salt=3, mode="paper", strategy=STRATEGY_ID,
                        slug="btc-updown-15m-1700001000", market_id="m2", spec_key="BTC-15M",
                        asset="BTC", tf="15m", start_ms=now_ms, side="up", price=0.60, shares=2.5,
                        notional_u=1.50, created_ms=now_ms, expiry_ms=now_ms + 900_000,
                        model_p_at_place=0.68, edge_at_place_c=8.0, placed_bid=0.60, placed_ask=0.62,
                        ctx_place_json="{}",
                    )
                    bot.ledger.update_order("0x" + "c" * 64, order_id="p3", status="open", now_ms=now_ms)
                    res = await bot.console_action({"action": "drain"})
                    self.assertTrue(res["ok"])
                    self.assertTrue(bot.draining)
                    self.assertEqual(len(bot.ledger.active_orders("paper")), 0)
                    self.assertTrue(bot.get_console_snapshot()["drain_ready"])

                asyncio.run(_test_drain())
            finally:
                bot.close()


class TestSignerParityAndMarkoutAndNoop(unittest.TestCase):
    def test_eip712_and_kernel_signer_matches_reference(self) -> None:
        try:
            import eth_account  # noqa: F401
        except ImportError:
            self.skipTest("eth-account not installed in local system python")

        from chain_ops import BnbChainClient
        from predict_client import Wallet, _eth_deps, make_post_only_body

        self.assertEqual(len(_eth_deps()), 6)
        dummy_pk = "0x" + "11" * 32
        dummy_kernel = "0x2222222222222222222222222222222222222222"
        self.assertEqual(len(BnbChainClient.encode("balanceOf(address)", ["address"], [dummy_kernel])), 36)
        w_eoa = Wallet(dummy_pk, chain_id=56)
        w_ker = Wallet(dummy_pk, chain_id=56, predict_account=dummy_kernel)

        h1, b1, m1 = make_post_only_body(
            wallet=w_eoa, token_id="123456789", price=0.67, shares=compute_buy_shares(0.67, 1.02),
            fee_bps=200, expiration_sec=1_800_000_000, neg_risk=False, yield_bearing=False, salt=42,
        )
        self.assertTrue(h1.startswith("0x") and len(h1) == 66)
        self.assertGreaterEqual(m1["notional_usd"], 1.02)
        self.assertTrue(b1["data"]["isPostOnly"])

        h2, b2, _ = make_post_only_body(
            wallet=w_ker, token_id="123456789", price=0.67, shares=compute_buy_shares(0.67, 1.02),
            fee_bps=200, expiration_sec=1_800_000_000, neg_risk=False, yield_bearing=False, salt=42,
        )
        self.assertTrue(b2["data"]["order"]["signature"].startswith("0x01"))

        ref_dir = ROOT.parent / "crypto_tail_maker_m"
        if (ref_dir / "predict_client.py").exists():
            import importlib.util
            spec = importlib.util.spec_from_file_location("ref_ctm_pc", ref_dir / "predict_client.py")
            assert spec is not None and spec.loader is not None
            ref_pc = importlib.util.module_from_spec(spec)
            sys.modules["ref_ctm_pc"] = ref_pc
            try:
                spec.loader.exec_module(ref_pc)
            finally:
                sys.modules.pop("ref_ctm_pc", None)
            ref_eoa = ref_pc.Wallet(dummy_pk, chain_id=56)
            ref_ker = ref_pc.Wallet(dummy_pk, chain_id=56, predict_account=dummy_kernel)
            rh1, rb1, _ = ref_pc.make_post_only_body(
                wallet=ref_eoa, token_id="123456789", price=0.67, shares=compute_buy_shares(0.67, 1.02),
                fee_bps=200, expiration_sec=1_800_000_000, neg_risk=False, yield_bearing=False, salt=42,
            )
            rh2, rb2, _ = ref_pc.make_post_only_body(
                wallet=ref_ker, token_id="123456789", price=0.67, shares=compute_buy_shares(0.67, 1.02),
                fee_bps=200, expiration_sec=1_800_000_000, neg_risk=False, yield_bearing=False, salt=42,
            )
            self.assertEqual(h1, rh1)
            self.assertEqual(b1["data"]["order"]["signature"], rb1["data"]["order"]["signature"])
            self.assertEqual(h2, rh2)
            self.assertEqual(b2["data"]["order"]["signature"], rb2["data"]["order"]["signature"])

    def test_multi_market_slot_risk_noop_fill_and_markout_backfill(self) -> None:
        async def _run() -> None:
            with tempfile.TemporaryDirectory() as td:
                cfg = _make_cfg(Path(td))
                bot = V5ELiveBot(cfg)
                bot.mode = "live"
                try:
                    now_ms = 1_700_000_500_000
                    st_ms, en_ms = ALL_SPECS["BTC-15M"].current_window(now_ms)
                    for key, usd in (("BTC-15M", 3.00), ("ETH-15M", 2.04), ("BNB-15M", 1.02)):
                        sp = ALL_SPECS[key]
                        sl = sp.slug_of(st_ms)
                        bot.ledger.upsert_market(sl, key, key, sp.asset, "15m", st_ms, en_ms, 100.0, True, now_ms)
                        bot.ledger.record_fill(
                            order_hash="0x" + key[0].lower() * 64, order_id=f"oid-{key}", mode="live",
                            strategy=STRATEGY_ID, slug=sl, spec_key=key, asset=sp.asset, tf="15m",
                            side="up", fill_ms=now_ms - 35_000, shares=usd / 0.60, price=0.60,
                            source="predict_api:FILLED", place_rtt_ms=18, fill_book_mid=0.59, ctx_json="{}",
                        )
                    # Total across all 3 markets in same 15m slot = 3.00 + 2.04 + 1.02 = $6.06
                    self.assertAlmostEqual(bot.ledger.slot_risk_usd(st_ms, "live"), 6.06, places=2)

                    # Markout backfill for 5s, 30s, and 120s on BTC-15M
                    btc_sp = ALL_SPECS["BTC-15M"]
                    btc_ws = WindowState(spec=btc_sp, start_ms=st_ms, end_ms=en_ms, slug=btc_sp.slug_of(st_ms))
                    btc_ws.book = OrderBook("BTC-15M", ((0.64, 50.0),), ((0.66, 50.0),), now_ms, "ws")
                    bot.windows["BTC-15M"] = btc_ws
                    pending = bot.ledger.fills_needing_markout(now_ms, "live", [btc_ws.slug])
                    self.assertEqual(len(pending), 1)
                    bot.ledger.update_markout(int(pending[0]["fill_id"]), 5, 5.0)
                    bot.ledger.update_markout(int(pending[0]["fill_id"]), 30, 5.0)
                    # Still pending 120s markout until filled!
                    self.assertEqual(len(bot.ledger.fills_needing_markout(now_ms, "live", [btc_ws.slug])), 1)
                    bot.ledger.update_markout(int(pending[0]["fill_id"]), 120, 5.0)
                    self.assertEqual(len(bot.ledger.fills_needing_markout(now_ms, "live", [btc_ws.slug])), 0)

                    # Noop cancel triggers immediate get_order_by_hash and books the filled shares
                    oh_np = "0x" + "d" * 64
                    bot.ledger.record_order_prepared(
                        order_hash=oh_np, salt=9, mode="live", strategy=STRATEGY_ID,
                        slug=btc_ws.slug, market_id="BTC-15M", spec_key="BTC-15M", asset="BTC", tf="15m",
                        start_ms=st_ms, side="up", price=0.60, shares=2.5, notional_u=1.50,
                        created_ms=now_ms - 2_000, expiry_ms=en_ms + 60_000, model_p_at_place=0.68,
                        edge_at_place_c=8.0, placed_bid=0.60, placed_ask=0.62, ctx_place_json="{}",
                    )
                    bot.ledger.update_order(oh_np, order_id="oid-np", status="open", now_ms=now_ms - 1_500)

                    async def _mock_rm(_ids: list[str]) -> dict[str, list[str]]:
                        return {"removed": [], "noop": ["oid-np"]}

                    async def _mock_get(_oh: str, **_kw: Any) -> dict[str, Any]:
                        return {"id": "oid-np", "hash": oh_np, "status": "FILLED", "amount": "2500000000000000000", "amountFilled": "2500000000000000000"}

                    bot.api.remove_orders = _mock_rm  # type: ignore[method-assign]
                    bot.api.get_order_by_hash = _mock_get  # type: ignore[method-assign]
                    ord_np = bot.ledger.get_order(oh_np)
                    assert ord_np is not None
                    await bot._cancel_single_live_oid(ord_np, "xex_shield", "OKX急跳", now_ms)
                    after_np = bot.ledger.get_order(oh_np)
                    assert after_np is not None
                    self.assertEqual(after_np["status"], "filled")
                    self.assertAlmostEqual(float(after_np["filled_shares"]), 2.5, places=4)
                finally:
                    bot.close()

        asyncio.run(_run())


class TestAuditRegressionGuards(unittest.TestCase):
    def test_env_aliases_and_strict_format_validation_and_full_price_grid(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            p = Path(td)
            # Default config must have BNB auto-redeem OFF (Predict account auto-claims)
            cfg_def = _make_cfg(p)
            self.assertFalse(cfg_def.live_redeem_enabled)

            cfg = _make_cfg(p, {
                "PREDICT_ADDRESS": "0x1111111111111111111111111111111111111111",
                "PREDICT_CHAIN_ID": "56",
                "LIVE_AUTO_REDEEM": "true",
                "PORT": "9099",
                "WEB_TOKEN": "Token_Good-1234",
            })
            self.assertEqual(cfg.predict_account, "0x1111111111111111111111111111111111111111")
            self.assertEqual(cfg.chain_id, 56)
            self.assertTrue(cfg.live_redeem_enabled)
            self.assertEqual(cfg.web_console_port, 9099)
            self.assertEqual(cfg.web_token, "Token_Good-1234")

            # Testnet 97 strictly rejected (mainnet 56 only!)
            with self.assertRaises(ValueError):
                _make_cfg(p, {"CHAIN_ID": "97"})

            # Invalid private key rejected
            with self.assertRaises(ValueError):
                _make_cfg(p, {"PREDICT_PRIVATE_KEY": "not_hex_key"})
            # Invalid predict address rejected
            with self.assertRaises(ValueError):
                _make_cfg(p, {"PREDICT_ACCOUNT": "0x12345"})
            # Invalid WEB_TOKEN (too short or bad chars) rejected
            with self.assertRaises(ValueError):
                _make_cfg(p, {"WEB_TOKEN": "short"})
            with self.assertRaises(ValueError):
                _make_cfg(p, {"WEB_TOKEN": "bad/token with space"})

        # Exhaustive 1c..99c x ($1.00, $1.02, $1.50) upward quantization check
        for target_usd in (1.00, 1.02, 1.50):
            for cents in range(1, 100):
                px = cents / 100.0
                sh = compute_buy_shares(px, target_usd)
                amt = limit_order_amounts(True, px, sh)
                self.assertGreaterEqual(amt["notional"] / 1e18, max(1.00, target_usd) - 1e-9)

    def test_express_loop_preserves_book_dirty_keys_across_coalesce_skip(self) -> None:
        async def _run() -> None:
            with tempfile.TemporaryDirectory() as td:
                cfg = _make_cfg(Path(td))
                bot = V5ELiveBot(cfg)
                try:
                    seen_calls: list[tuple[list[str], set[str]]] = []

                    async def _spy_step(
                        keys: list[str], *, allow_place: bool = True,
                        book_dirty_keys: set[str] | None = None,
                        force_entry_keys: set[str] | None = None,
                        wait_submits: bool = True,
                    ) -> None:
                        seen_calls.append((list(keys), set(book_dirty_keys or set())))
                        bot.stopping.set()

                    bot.step_keys = _spy_step  # type: ignore[method-assign]
                    # Put express_loop inside placement debounce + urgent coalesce window!
                    import time
                    now_m = time.monotonic()
                    bot._last_place_mono = now_m
                    bot._last_urgent_mono = now_m
                    bot._active_order_keys = {"BTC-15M"}
                    bot.dirty_keys.add("BTC-15M")
                    bot._book_dirty_keys.add("BTC-15M")
                    bot.express_event.set()

                    await asyncio.wait_for(bot.express_loop(), timeout=2.0)
                    self.assertTrue(seen_calls)
                    self.assertIn("BTC-15M", seen_calls[0][1])
                finally:
                    bot.close()

        asyncio.run(_run())

    def test_cancel_race_never_downgrades_terminal_filled_order(self) -> None:
        async def _run() -> None:
            with tempfile.TemporaryDirectory() as td:
                cfg = _make_cfg(Path(td))
                bot = V5ELiveBot(cfg)
                bot.mode = "live"
                try:
                    now_ms = 1_700_000_500_000
                    st_ms, en_ms = ALL_SPECS["BTC-15M"].current_window(now_ms)
                    slug = ALL_SPECS["BTC-15M"].slug_of(st_ms)
                    bot.ledger.upsert_market(slug, "m1", "BTC-15M", "BTC", "15m", st_ms, en_ms, 50_000.0, True, now_ms)
                    oh = "0x" + "e" * 64
                    bot.ledger.record_order_prepared(
                        order_hash=oh, salt=11, mode="live", strategy=STRATEGY_ID,
                        slug=slug, market_id="m1", spec_key="BTC-15M", asset="BTC", tf="15m",
                        start_ms=st_ms, side="up", price=0.60, shares=2.5, notional_u=1.50,
                        created_ms=now_ms - 1000, expiry_ms=en_ms + 60_000, model_p_at_place=0.68,
                        edge_at_place_c=8.0, placed_bid=0.60, placed_ask=0.62, ctx_place_json="{}",
                    )
                    bot.ledger.update_order(oh, order_id="oid-race", status="open", now_ms=now_ms - 900)

                    # Simulate sync_live_orders_once marking order FILLED *while* remove_orders() is in flight!
                    async def _racing_remove(_ids: list[str]) -> dict[str, list[str]]:
                        bot.ledger.update_order(oh, status="filled", filled_shares=2.5, final_checked_ms=now_ms, now_ms=now_ms)
                        return {"removed": [], "noop": ["oid-race"]}

                    async def _failing_get(_oh: str, **_kw: Any) -> dict[str, Any]:
                        raise ApiError("transient timeout")

                    bot.api.remove_orders = _racing_remove  # type: ignore[method-assign]
                    bot.api.get_order_by_hash = _failing_get  # type: ignore[method-assign]
                    ord_snap = bot.ledger.get_order(oh)
                    assert ord_snap is not None
                    await bot._cancel_single_live_oid(ord_snap, "xex_shield", "并发竞态测试", now_ms)

                    # MUST remain terminal `filled` and NEVER resurrect into active_orders as `unknown`!
                    after = bot.ledger.get_order(oh)
                    assert after is not None
                    self.assertEqual(after["status"], "filled")
                    self.assertEqual(len(bot.ledger.active_orders("live")), 0)

                    # Direct ledger defense-in-depth check too:
                    bot.ledger.update_order(oh, status="unknown", filled_shares=0.0, now_ms=now_ms + 10)
                    after2 = bot.ledger.get_order(oh)
                    assert after2 is not None
                    self.assertEqual(after2["status"], "filled")
                    self.assertAlmostEqual(float(after2["filled_shares"]), 2.5, places=4)
                    self.assertEqual(len(bot.ledger.active_orders("live")), 0)
                finally:
                    bot.close()

        asyncio.run(_run())

    def test_step_keys_cancels_ttl_window_end_and_stale_feed_when_ctx_is_none(self) -> None:
        async def _run() -> None:
            with tempfile.TemporaryDirectory() as td:
                cfg = _make_cfg(Path(td))
                bot = V5ELiveBot(cfg)
                try:
                    spec = ALL_SPECS["BTC-15M"]
                    now_ms = bot.now_ms()
                    st_ms, en_ms = spec.current_window(now_ms)
                    slug = spec.slug_of(st_ms)
                    ws = WindowState(spec=spec, start_ms=st_ms, end_ms=en_ms, slug=slug)
                    bot.windows["BTC-15M"] = ws
                    bot.ledger.upsert_market(slug, "m1", "BTC-15M", "BTC", "15m", st_ms, en_ms, None, False, now_ms)

                    # Note: ws.line is None & no spot ticks -> _build_market_context() returns None!
                    # Case A: 15s TTL exceeded -> MUST still cancel!
                    oh_ttl = "0x" + "f" * 64
                    bot.ledger.record_order_prepared(
                        order_hash=oh_ttl, salt=21, mode="paper", strategy=STRATEGY_ID,
                        slug=slug, market_id="m1", spec_key="BTC-15M", asset="BTC", tf="15m",
                        start_ms=st_ms, side="up", price=0.60, shares=2.5, notional_u=1.50,
                        created_ms=now_ms - 16_000, expiry_ms=en_ms + 60_000, model_p_at_place=0.68,
                        edge_at_place_c=8.0, placed_bid=0.60, placed_ask=0.62, ctx_place_json="{}",
                    )
                    bot.ledger.update_order(oh_ttl, order_id="p-ttl", status="open", now_ms=now_ms - 16_000)
                    await bot.step_keys(["BTC-15M"], allow_place=False, wait_submits=True)
                    r_ttl = bot.ledger.get_order(oh_ttl)
                    assert r_ttl is not None
                    self.assertEqual(r_ttl["status"], "cancelled")
                    self.assertEqual(r_ttl["cancel_source"], "ttl")

                    # Case B: Fresh order (2s old) but Spot/Book missing -> stale_feed emergency cancel!
                    oh_stale = "0x" + "9" * 64
                    bot.ledger.record_order_prepared(
                        order_hash=oh_stale, salt=22, mode="paper", strategy=STRATEGY_ID,
                        slug=slug, market_id="m1", spec_key="BTC-15M", asset="BTC", tf="15m",
                        start_ms=st_ms, side="up", price=0.60, shares=2.5, notional_u=1.50,
                        created_ms=now_ms - 2_000, expiry_ms=en_ms + 60_000, model_p_at_place=0.68,
                        edge_at_place_c=8.0, placed_bid=0.60, placed_ask=0.62, ctx_place_json="{}",
                    )
                    bot.ledger.update_order(oh_stale, order_id="p-stale", status="open", now_ms=now_ms - 2_000)
                    await bot.step_keys(["BTC-15M"], allow_place=False, wait_submits=True)
                    r_st = bot.ledger.get_order(oh_stale)
                    assert r_st is not None
                    self.assertEqual(r_st["status"], "cancelled")
                    self.assertEqual(r_st["cancel_source"], "stale_feed")
                finally:
                    bot.close()

        asyncio.run(_run())

    def test_pending_cancel_blind_window_reserves_risk_for_3500ms(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            ld = Ledger(Path(td) / "data")
            try:
                t0 = 1_700_000_500_000
                st_ms, en_ms = ALL_SPECS["BTC-15M"].current_window(t0)
                slug = ALL_SPECS["BTC-15M"].slug_of(st_ms)
                ld.upsert_market(slug, "m1", "BTC-15M", "BTC", "15m", st_ms, en_ms, 50_000.0, True, t0)
                oh = "0x" + "7" * 64
                ld.record_order_prepared(
                    order_hash=oh, salt=31, mode="live", strategy=STRATEGY_ID,
                    slug=slug, market_id="m1", spec_key="BTC-15M", asset="BTC", tf="15m",
                    start_ms=st_ms, side="up", price=0.60, shares=2.5, notional_u=1.50,
                    created_ms=t0, expiry_ms=en_ms + 60_000, model_p_at_place=0.68,
                    edge_at_place_c=8.0, placed_bid=0.60, placed_ask=0.62, ctx_place_json="{}",
                )
                ld.update_order(oh, order_id="oid-7", status="cancelled_pending_check", cancelled_ms=t0 + 500, now_ms=t0 + 500)
                # 1.5s after cancel -> STILL reserved in slot/unsettled/market risk!
                self.assertAlmostEqual(ld.slot_risk_usd(st_ms, "live", now_ms=t0 + 2_000), 1.50, places=2)
                self.assertAlmostEqual(ld.unsettled_risk_usd("live", now_ms=t0 + 2_000), 1.50, places=2)
                self.assertAlmostEqual(ld.market_risk_usd(slug, "live", now_ms=t0 + 2_000), 1.50, places=2)
                # 4.0s after cancel (>3.5s) -> reserve auto-expires!
                self.assertAlmostEqual(ld.slot_risk_usd(st_ms, "live", now_ms=t0 + 4_500), 0.0, places=4)
            finally:
                ld.close()

    def test_console_trailing_slash_and_mode_isolated_market_history(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            p = Path(td)
            cfg = _make_cfg(p)
            bot = V5ELiveBot(cfg)
            try:
                now_ms = 1_700_000_500_000
                st_ms, en_ms = ALL_SPECS["BTC-15M"].current_window(now_ms)
                slug = ALL_SPECS["BTC-15M"].slug_of(st_ms)
                bot.ledger.upsert_market(slug, "m1", "BTC-15M", "BTC", "15m", st_ms, en_ms, 50_000.0, True, now_ms)
                # Record a PAPER fill of $3.00 and settle it
                bot.ledger.record_fill(
                    order_hash="0x" + "5" * 64, order_id="p5", mode="paper", strategy=STRATEGY_ID,
                    slug=slug, spec_key="BTC-15M", asset="BTC", tf="15m", side="up",
                    fill_ms=now_ms - 5_000, shares=5.0, price=0.60, source="paper",
                    place_rtt_ms=0, fill_book_mid=0.61, ctx_json="{}",
                )
                bot.ledger.settle_market(slug, "up", 51_000.0, official=True, now_ms=now_ms)

                # Switch bot to live view -> /control/ returns 200 and /api/history markets shows $0.00 live cost (not paper's $3.00!)
                bot.mode = "live"
                c = WebConsoleServer(bot, None, host="127.0.0.1", port=8788)
                st_ctrl, _, _ = c.dispatch("GET", "/control/", {})
                self.assertEqual(st_ctrl, 200)
                st_h, _, raw_h = c.dispatch("GET", "/api/history", {})
                self.assertEqual(st_h, 200)
                hist = json.loads(raw_h.decode("utf-8"))
                self.assertEqual(len(hist["fills"]), 0)
                self.assertEqual(len(hist["markets"]), 1)
                self.assertAlmostEqual(float(hist["markets"][0]["cost_u"]), 0.0, places=4)
                self.assertAlmostEqual(float(hist["markets"][0]["pnl_u"]), 0.0, places=4)
            finally:
                bot.close()

    def test_nonblocking_live_cancel_does_not_block_other_coin_urgent_cancel(self) -> None:
        async def _run() -> None:
            with tempfile.TemporaryDirectory() as td:
                cfg = _make_cfg(Path(td))
                bot = V5ELiveBot(cfg)
                bot.mode = "live"
                try:
                    now_ms = bot.now_ms()
                    for key, oh, oid in (
                        ("BTC-15M", "0x" + "1" * 64, "oid-btc"),
                        ("ETH-15M", "0x" + "2" * 64, "oid-eth"),
                    ):
                        sp = ALL_SPECS[key]
                        st_ms, en_ms = sp.current_window(now_ms)
                        sl = sp.slug_of(st_ms)
                        bot.windows[key] = WindowState(spec=sp, start_ms=st_ms, end_ms=en_ms, slug=sl)
                        bot.ledger.upsert_market(sl, key, key, sp.asset, "15m", st_ms, en_ms, None, False, now_ms)
                        bot.ledger.record_order_prepared(
                            order_hash=oh, salt=1, mode="live", strategy=STRATEGY_ID,
                            slug=sl, market_id=key, spec_key=key, asset=sp.asset, tf="15m",
                            start_ms=st_ms, side="up", price=0.60, shares=2.5, notional_u=1.50,
                            created_ms=now_ms - 16_000, expiry_ms=en_ms + 60_000, model_p_at_place=0.68,
                            edge_at_place_c=8.0, placed_bid=0.60, placed_ask=0.62, ctx_place_json="{}",
                        )
                        bot.ledger.update_order(oh, order_id=oid, status="open", now_ms=now_ms - 16_000)

                    btc_started = asyncio.Event()
                    btc_release = asyncio.Event()
                    eth_done = asyncio.Event()

                    async def _mock_rm(ids: list[str]) -> dict[str, list[str]]:
                        if "oid-btc" in ids:
                            btc_started.set()
                            await btc_release.wait()
                            return {"removed": list(ids), "noop": []}
                        eth_done.set()
                        return {"removed": list(ids), "noop": []}

                    bot.api.remove_orders = _mock_rm  # type: ignore[method-assign]

                    # 1) BTC cancel starts & hangs on network, yet step_keys(wait_submits=False) returns immediately!
                    await asyncio.wait_for(bot.step_keys(["BTC-15M"], allow_place=False, wait_submits=False), timeout=0.5)
                    await asyncio.wait_for(btc_started.wait(), timeout=0.5)
                    self.assertFalse(bot.decision_lock.locked())

                    # 2) While BTC HTTP cancel is STILL hung, ETH urgent cancel completes immediately!
                    await asyncio.wait_for(bot.step_keys(["ETH-15M"], allow_place=False, wait_submits=False), timeout=0.5)
                    await asyncio.wait_for(eth_done.wait(), timeout=0.5)

                    # Clean up BTC task
                    btc_release.set()
                    if bot._inflight_cancels:
                        await asyncio.wait_for(asyncio.gather(*list(bot._inflight_cancels)), timeout=1.0)
                finally:
                    bot.close()

        asyncio.run(_run())

    def test_express_loop_includes_active_order_keys_so_quiet_coin_ttl_never_starves(self) -> None:
        async def _run() -> None:
            with tempfile.TemporaryDirectory() as td:
                cfg = _make_cfg(Path(td))
                bot = V5ELiveBot(cfg)
                try:
                    seen: list[list[str]] = []

                    async def _spy_step(
                        keys: list[str], *, allow_place: bool = True,
                        book_dirty_keys: set[str] | None = None,
                        force_entry_keys: set[str] | None = None,
                        wait_submits: bool = True,
                    ) -> None:
                        seen.append(list(keys))
                        bot.stopping.set()

                    bot.step_keys = _spy_step  # type: ignore[method-assign]
                    # Only BTC is ticking, BNB is dead silent but has an active resting order!
                    bot._last_place_mono = 0.0
                    bot._active_order_keys = {"BNB-15M"}
                    bot.dirty_keys = {"BTC-15M"}
                    bot.express_event.set()

                    await asyncio.wait_for(bot.express_loop(), timeout=2.0)
                    self.assertTrue(seen)
                    self.assertIn("BTC-15M", seen[0])
                    self.assertIn("BNB-15M", seen[0])
                finally:
                    bot.close()

        asyncio.run(_run())

    def test_pause_keeps_resting_orders_while_drain_cancels_and_rollover_throttles(self) -> None:
        async def _run() -> None:
            with tempfile.TemporaryDirectory() as td:
                cfg = _make_cfg(Path(td))
                bot = V5ELiveBot(cfg)
                try:
                    spec = ALL_SPECS["BTC-15M"]
                    now_ms = bot.now_ms()
                    st_ms, en_ms = spec.current_window(now_ms)
                    slug = spec.slug_of(st_ms)
                    ws = WindowState(spec=spec, start_ms=st_ms, end_ms=en_ms, slug=slug)
                    ws.line = 50_000.0
                    ws.book = OrderBook("m1", ((0.60, 100.0),), ((0.62, 100.0),), now_ms, "ws")
                    ws.l1_state.update(ws.book, now_ms)
                    bot.windows["BTC-15M"] = ws
                    bot.ledger.upsert_market(slug, "m1", "BTC-15M", "BTC", "15m", st_ms, en_ms, 50_000.0, True, now_ms)

                    # Seed calm context so normal shield won't cancel
                    from feeds import SpotTick
                    from pricing_v5e import MultiScaleVol
                    bot.spot.ticks["BTCUSDT"] = SpotTick("BTCUSDT", 50_149.0, 50_151.0, 50_150.0, now_ms, 1.0, 1.0)
                    bot.vol_multi["BTCUSDT"] = MultiScaleVol(0.55, 0.55, 0.55, 0.55)
                    bot.deribit.quotes["BTC"] = type("Q", (), {"atm_iv": 0.60, "ts_ms": now_ms})()  # type: ignore[assignment]
                    ctx = bot._build_market_context(ws, now_ms, 1.0)
                    assert ctx is not None
                    p_up = compute_v5e_p_up(ctx, now_ms)
                    assert p_up is not None

                    oh = "0x" + "8" * 64
                    bot.ledger.record_order_prepared(
                        order_hash=oh, salt=81, mode="paper", strategy=STRATEGY_ID,
                        slug=slug, market_id="m1", spec_key="BTC-15M", asset="BTC", tf="15m",
                        start_ms=st_ms, side="up", price=0.60, shares=2.5, notional_u=1.50,
                        created_ms=now_ms - 1_000, expiry_ms=en_ms + 60_000, model_p_at_place=p_up,
                        edge_at_place_c=(p_up - 0.60) * 100.0, placed_bid=0.60, placed_ask=0.62, ctx_place_json="{}",
                    )
                    bot.ledger.update_order(oh, order_id="p81", status="open", now_ms=now_ms - 1_000)

                    # `pause` must NOT force-cancel resting order!
                    await bot.console_action({"action": "pause"})
                    await bot.step_keys(["BTC-15M"], allow_place=True, wait_submits=True)
                    r_p = bot.ledger.get_order(oh)
                    assert r_p is not None
                    self.assertEqual(r_p["status"], "open")

                    # `drain` MUST force-cancel resting order!
                    await bot.console_action({"action": "drain"})
                    r_d = bot.ledger.get_order(oh)
                    assert r_d is not None
                    self.assertEqual(r_d["status"], "cancelled")

                    # Rolled-over live order already in `cancelling` (<2s ago) must NOT spam remove_orders!
                    bot.mode = "live"
                    bot.draining = False
                    bot.paused = False
                    old_slug = "btc-updown-15m-1000000000"
                    oh_old = "0x" + "6" * 64
                    bot.ledger.upsert_market(old_slug, "m0", "BTC-15M", "BTC", "15m", 1_000_000_000_000, 1_000_000_900_000, 50_000.0, True, now_ms)
                    bot.ledger.record_order_prepared(
                        order_hash=oh_old, salt=82, mode="live", strategy=STRATEGY_ID,
                        slug=old_slug, market_id="m0", spec_key="BTC-15M", asset="BTC", tf="15m",
                        start_ms=1_000_000_000_000, side="up", price=0.60, shares=2.5, notional_u=1.50,
                        created_ms=now_ms - 5_000, expiry_ms=en_ms + 60_000, model_p_at_place=0.68,
                        edge_at_place_c=8.0, placed_bid=0.60, placed_ask=0.62, ctx_place_json="{}",
                    )
                    bot.ledger.update_order(
                        oh_old, order_id="oid-old", status="cancelling",
                        cancel_sent_ms=now_ms - 200, now_ms=now_ms - 200,
                    )
                    calls: list[list[str]] = []

                    async def _spy_rm(ids: list[str]) -> dict[str, list[str]]:
                        calls.append(list(ids))
                        return {"removed": list(ids), "noop": []}

                    bot.api.remove_orders = _spy_rm  # type: ignore[method-assign]
                    await bot.step_keys(["BTC-15M"], allow_place=False, wait_submits=True)
                    self.assertEqual(calls, [])
                finally:
                    bot.close()

        asyncio.run(_run())

    def test_shadow_parity_oracle_upgrade_crossed_book_and_strong_xex_force_entry(self) -> None:
        async def _run() -> None:
            with tempfile.TemporaryDirectory() as td:
                cfg = _make_cfg(Path(td), {"MARKETS": "BTC-15M"})
                bot = V5ELiveBot(cfg)
                try:
                    now_ms = bot.now_ms()
                    spec = ALL_SPECS["BTC-15M"]
                    st_ms, en_ms = spec.current_window(now_ms)
                    slug = spec.slug_of(st_ms)

                    # 1) Oracle strike upgrade: first discover returns start_price=None, second returns official 50123.45!
                    call_n = 0

                    async def _mock_discover(sl: str, t_ms: int) -> MarketMeta:
                        nonlocal call_n
                        call_n += 1
                        return MarketMeta(
                            market_id="m-orc", slug=sl, condition_id="0x" + "1" * 64, question="q",
                            status="OPEN", trading_status="OPEN", fee_bps=200, neg_risk=False,
                            yield_bearing=False, up_token="1", down_token="2", up_index_set=1,
                            down_index_set=2, up_is_first=True,
                            start_price=None if call_n == 1 else 50_123.45,
                            resolved_outcome=None, fetched_ms=t_ms,
                        )

                    async def _mock_candle(_sym: str, _oms: int) -> float:
                        return 50_100.0

                    async def _mock_ob(_mid: str) -> tuple[tuple[tuple[float, float], ...], tuple[tuple[float, float], ...]]:
                        return ((0.60, 100.0),), ((0.62, 100.0),)

                    bot.api.discover_market = _mock_discover  # type: ignore[method-assign]
                    bot.spot.candle_close = _mock_candle  # type: ignore[method-assign]
                    bot.api.get_orderbook = _mock_ob  # type: ignore[method-assign]
                    await bot.roll_and_discover()
                    ws = bot.windows["BTC-15M"]
                    self.assertFalse(ws.line_is_oracle)
                    # Simulate >=8s elapsed -> roll_and_discover MUST upgrade ws.line to official oracle!
                    ws.last_meta_try -= 9.0
                    await bot.roll_and_discover()
                    self.assertTrue(ws.line_is_oracle)
                    self.assertAlmostEqual(ws.line or 0.0, 50_123.45, places=2)

                    # 2) Crossed / one-sided Predict WS book MUST be rejected without corrupting ws.book or L1PullState!
                    good_bk = OrderBook("m-orc", ((0.60, 100.0),), ((0.62, 100.0),), now_ms, "ws")
                    ws.book = good_bk
                    ws.l1_state.update(good_bk, now_ms)
                    bot._on_ws_book("m-orc", ((0.65, 50.0),), ((0.62, 50.0),), now_ms + 10)  # crossed!
                    self.assertIs(ws.book, good_bk)
                    self.assertAlmostEqual(ws.l1_state.up_l1_peak, 100.0)
                    bot._on_ws_book("m-orc", ((0.60, 10.0),), (), now_ms + 20)  # empty ask!
                    self.assertIs(ws.book, good_bk)

                    # 3) Strong OKX/Bybit xex pulse (|xex| >= 2.0bp) sets _force_entry_keys & bypasses 180ms throttle!
                    from feeds import SpotTick
                    bot.spot.ticks["BTCUSDT"] = SpotTick("BTCUSDT", 50_000.0, 50_000.0, 50_000.0, now_ms, 1.0, 1.0)
                    bot.xex.update_spot_ref("BTCUSDT", 50_000.0, now_ms - 500)
                    bot.xex.on_ext_bbo("okx", "BTCUSDT", 50_000.0, 50_000.0, now_ms - 400, 1.0, 1.0)
                    bot._force_entry_keys.clear()
                    # Jump OKX by +4bp -> consensus xex ~ +4bp >= 2.0bp -> triggers _on_ext_tick -> _force_entry_keys!
                    bot.xex.on_ext_bbo("okx", "BTCUSDT", 50_020.0, 50_020.0, now_ms, 1.0, 1.0)
                    self.assertIn("BTC-15M", bot._force_entry_keys)
                finally:
                    bot.close()

        asyncio.run(_run())

    def test_before_send_aborts_live_order_unsent_on_pause_or_cancel_on_submit(self) -> None:
        async def _run() -> None:
            with tempfile.TemporaryDirectory() as td:
                cfg = _make_cfg(Path(td), {"MARKETS": "BTC-15M"})
                bot = V5ELiveBot(cfg)
                bot.mode = "live"
                try:
                    now_ms = bot.now_ms()
                    spec = ALL_SPECS["BTC-15M"]
                    st_ms, en_ms = spec.current_window(now_ms)
                    slug = spec.slug_of(st_ms)
                    ws = WindowState(spec=spec, start_ms=st_ms, end_ms=en_ms, slug=slug)
                    bot.windows["BTC-15M"] = ws
                    bot.ledger.upsert_market(slug, "m1", "BTC-15M", "BTC", "15m", st_ms, en_ms, 50_000.0, True, now_ms)

                    oh = "0x" + "a" * 64
                    bot.ledger.record_order_prepared(
                        order_hash=oh, salt=101, mode="live", strategy=STRATEGY_ID,
                        slug=slug, market_id="m1", spec_key="BTC-15M", asset="BTC", tf="15m",
                        start_ms=st_ms, side="up", price=0.60, shares=2.5, notional_u=1.50,
                        created_ms=now_ms, expiry_ms=en_ms + 60_000, model_p_at_place=0.68,
                        edge_at_place_c=8.0, placed_bid=0.60, placed_ask=0.62, ctx_place_json="{}",
                    )

                    # Simulate operator clicking `pause` WHILE ensure_auth() is running (BEFORE HTTP bytes go out!)
                    http_sent = False

                    async def _slow_auth() -> None:
                        bot.paused = True
                        bot.pause_reason = "紧急暂停"
                        bot.api.jwt = "fake.jwt.tok"

                    def _forbid_http(*_a: Any, **_kw: Any) -> str:
                        nonlocal http_sent
                        http_sent = True
                        raise AssertionError("HTTP MUST NOT be transmitted when before_send aborts!")

                    bot.api.ensure_auth = _slow_auth  # type: ignore[method-assign]
                    import predict_client as pc
                    orig_http = pc._http_sync
                    pc._http_sync = _forbid_http
                    try:
                        from strategy_v5e import EntryIntent
                        intent = EntryIntent(
                            "BTC-15M", slug, "BTC", "15m", "up", 1, 0.60, 2.5, 1.50,
                            0.68, 8.0, 0.60, 0.62, 0.0, 1.0, "{}",
                        )
                        meta = {"price": 0.60, "shares": 2.5, "notional_usd": 1.50, "salt": 101, "expiration": en_ms // 1000 + 60}
                        await bot._submit_live_order((oh, {"data": {}}, meta, intent, ws, now_ms))
                    finally:
                        pc._http_sync = orig_http

                    self.assertFalse(http_sent)
                    row = bot.ledger.get_order(oh)
                    assert row is not None
                    self.assertEqual(row["status"], "cancelled")
                    self.assertEqual(row["cancel_source"], "before_send")
                    self.assertEqual(len(bot.ledger.active_orders("live")), 0)
                finally:
                    bot.close()

        asyncio.run(_run())

    def test_cancelling_oids_prevents_concurrent_duplicate_remove_orders(self) -> None:
        async def _run() -> None:
            with tempfile.TemporaryDirectory() as td:
                cfg = _make_cfg(Path(td), {"MARKETS": "BTC-15M"})
                bot = V5ELiveBot(cfg)
                bot.mode = "live"
                try:
                    now_ms = bot.now_ms()
                    spec = ALL_SPECS["BTC-15M"]
                    st_ms, en_ms = spec.current_window(now_ms)
                    slug = spec.slug_of(st_ms)
                    bot.windows["BTC-15M"] = WindowState(spec=spec, start_ms=st_ms, end_ms=en_ms, slug=slug)
                    bot.ledger.upsert_market(slug, "m1", "BTC-15M", "BTC", "15m", st_ms, en_ms, None, False, now_ms)
                    oh = "0x" + "b" * 64
                    bot.ledger.record_order_prepared(
                        order_hash=oh, salt=201, mode="live", strategy=STRATEGY_ID,
                        slug=slug, market_id="m1", spec_key="BTC-15M", asset="BTC", tf="15m",
                        start_ms=st_ms, side="up", price=0.60, shares=2.5, notional_u=1.50,
                        created_ms=now_ms - 16_000, expiry_ms=en_ms + 60_000, model_p_at_place=0.68,
                        edge_at_place_c=8.0, placed_bid=0.60, placed_ask=0.62, ctx_place_json="{}",
                    )
                    bot.ledger.update_order(oh, order_id="oid-dup-guard", status="open", now_ms=now_ms - 16_000)

                    entered = asyncio.Event()
                    release = asyncio.Event()
                    calls: list[list[str]] = []

                    async def _slow_rm(ids: list[str]) -> dict[str, list[str]]:
                        calls.append(list(ids))
                        entered.set()
                        await release.wait()
                        return {"removed": list(ids), "noop": []}

                    bot.api.remove_orders = _slow_rm  # type: ignore[method-assign]

                    # 1) First cancel enters HTTP and holds oid in `_cancelling_oids`
                    await bot.step_keys(["BTC-15M"], allow_place=False, wait_submits=False)
                    await asyncio.wait_for(entered.wait(), timeout=0.5)
                    self.assertIn("oid-dup-guard", bot._cancelling_oids)

                    # 2) Concurrent `cancel_all_open` AND direct `_cancel_single_live_oid` MUST NOT double-fire!
                    await bot.cancel_all_open("并发全撤测试")
                    snap = bot.ledger.get_order(oh)
                    assert snap is not None
                    res2 = await bot._cancel_single_live_oid(snap, "retry", "并发重试测试", now_ms + 3_000)
                    self.assertFalse(res2)
                    self.assertEqual(len(calls), 1)

                    # 3) Release first cancel -> `_cancelling_oids` cleanly emptied
                    release.set()
                    if bot._inflight_cancels:
                        await asyncio.wait_for(asyncio.gather(*list(bot._inflight_cancels)), timeout=1.0)
                    self.assertNotIn("oid-dup-guard", bot._cancelling_oids)
                finally:
                    bot.close()

        asyncio.run(_run())

    def test_discover_market_falls_back_to_get_market_when_category_incomplete(self) -> None:
        async def _run() -> None:
            from predict_client import PredictApi
            api = PredictApi("https://api.predict.fun/v1", api_key="k")
            try:
                # Category omits isNegRisk, isYieldBearing, feeRateBps and startPrice!
                async def _mock_cat(_slug: str) -> dict[str, Any]:
                    return {
                        "success": True,
                        "data": {
                            "markets": [{
                                "id": "777",
                                "conditionId": "0x" + "c" * 64,
                                "question": "BTC 15m",
                                "status": "REGISTERED",
                                "outcomes": [
                                    {"name": "Up", "indexSet": 1},
                                    {"name": "Down", "indexSet": 2},
                                ],
                            }]
                        },
                    }

                async def _mock_mkt(mid: str) -> dict[str, Any]:
                    self.assertEqual(mid, "777")
                    return {
                        "id": "777",
                        "conditionId": "0x" + "c" * 64,
                        "question": "BTC 15m",
                        "status": "REGISTERED",
                        "tradingStatus": "OPEN",
                        "feeRateBps": 150,
                        "isNegRisk": True,
                        "isYieldBearing": True,
                        "startPrice": 88_888.5,
                        "outcomes": [
                            {"name": "Up", "indexSet": 1, "onChainId": "111"},
                            {"name": "Down", "indexSet": 2, "onChainId": "222"},
                        ],
                    }

                api.get_category = _mock_cat  # type: ignore[method-assign]
                api.get_market = _mock_mkt  # type: ignore[method-assign]
                meta = await api.discover_market("btc-updown-15m-1700000100", 1_700_000_200_000)
                assert meta is not None
                self.assertTrue(meta.neg_risk)
                self.assertTrue(meta.yield_bearing)
                self.assertEqual(meta.fee_bps, 150)
                self.assertEqual(meta.up_token, "111")
                self.assertEqual(meta.down_token, "222")
                self.assertAlmostEqual(meta.start_price or 0.0, 88_888.5, places=2)
            finally:
                api.close()

        asyncio.run(_run())

    def test_closed_or_paused_market_status_blocks_quoting(self) -> None:
        async def _run() -> None:
            with tempfile.TemporaryDirectory() as td:
                cfg = _make_cfg(Path(td), {"MARKETS": "BTC-15M"})
                bot = V5ELiveBot(cfg)
                try:
                    spec = ALL_SPECS["BTC-15M"]
                    st_ms = 1_700_000_100_000 - (1_700_000_100_000 % 900_000)
                    en_ms = st_ms + 900_000
                    now_ms = st_ms + 60_000
                    bot.now_ms = lambda: now_ms  # type: ignore[method-assign]
                    slug = spec.slug_of(st_ms)
                    ws = WindowState(spec=spec, start_ms=st_ms, end_ms=en_ms, slug=slug)
                    ws.meta = MarketMeta(
                        market_id="m-closed", slug=slug, condition_id="0x" + "1" * 64, question="q",
                        status="RESOLVED", trading_status="CLOSED", fee_bps=200, neg_risk=False,
                        yield_bearing=False, up_token="1", down_token="2", up_index_set=1,
                        down_index_set=2, up_is_first=True, start_price=50_000.0,
                        resolved_outcome="up", fetched_ms=now_ms,
                    )
                    ws.line = 50_000.0
                    ws.book = OrderBook("m-closed", ((0.55, 100.0),), ((0.57, 100.0),), now_ms, "ws")
                    ws.l1_state.update(ws.book, now_ms)
                    bot.windows["BTC-15M"] = ws
                    bot.ledger.upsert_market(slug, "m-closed", "BTC-15M", "BTC", "15m", st_ms, en_ms, 50_000.0, True, now_ms)
                    from feeds import SpotTick
                    from pricing_v5e import MultiScaleVol
                    bot.spot.ticks["BTCUSDT"] = SpotTick("BTCUSDT", 50_250.0, 50_252.0, 50_251.0, now_ms, 1.0, 1.0)
                    bot.vol_multi["BTCUSDT"] = MultiScaleVol(0.55, 0.55, 0.55, 0.55)
                    bot.deribit.quotes["BTC"] = type("Q", (), {"atm_iv": 0.60, "ts_ms": now_ms})()  # type: ignore[assignment]

                    await bot.step_keys(["BTC-15M"], allow_place=True, wait_submits=True)
                    self.assertEqual(len(bot.ledger.active_orders("paper")), 0)
                    self.assertIn("非开盘态", ws.last_status_note)
                finally:
                    bot.close()

        asyncio.run(_run())

    def test_predict_ws_type_r_refusal_unsubscribes_and_schedules_retry(self) -> None:
        from feeds import PredictOrderbookWS
        ws = PredictOrderbookWS("wss://ws.predict.fun/ws", "k", on_book=lambda *_a: None)
        ws.subscribed.add("m999")
        ws._pending_req[7] = ("subscribe", "m999")
        ws.wake.clear()
        ws.handle_response({"type": "R", "requestId": 7, "success": False, "error": {"code": "RATE_LIMIT", "message": "slow down"}})
        self.assertNotIn("m999", ws.subscribed)
        self.assertIn("m999", ws._refused_until)
        self.assertTrue(ws.wake.is_set())

    def test_chain_ops_revert_decoder_200_pages_dedup_and_mainnet_lock(self) -> None:
        from chain_ops import AutoRedeemer, _rpc_err_text
        # 1) Custom error selector decoding (both data field and BNB client inline message format)
        txt1 = _rpc_err_text({"message": "execution reverted", "data": "0xcd7769ff"})
        self.assertIn("NotApprovedForAll", txt1)
        txt2 = _rpc_err_text({"message": "execution reverted: 0x03dee4c500000000"})
        self.assertIn("ERC1155InsufficientBalance", txt2)
        self.assertEqual(AutoRedeemer.POSITIONS_MAX_PAGES, 200)

        # 2) Only BNB Mainnet (56) allowed; testnet 97 rejected
        with tempfile.TemporaryDirectory() as td:
            with self.assertRaises(ValueError):
                _make_cfg(Path(td), {"CHAIN_ID": "97"})

        # 3) AutoRedeemer deduplicates duplicate /positions rows and passes max_pages=200
        async def _run_rdm() -> None:
            with tempfile.TemporaryDirectory() as td:
                ld = Ledger(Path(td) / "data")
                seen_pages: list[int] = []

                class _FakeApi:
                    async def get_positions(self, max_pages: int = 20) -> tuple[list[dict[str, Any]], bool]:
                        seen_pages.append(max_pages)
                        row = {"market": {"id": "m1", "title": "BTC"}, "outcome": {"indexSet": 1}, "amount": str(2 * 10**18)}
                        return [row, dict(row)], True  # duplicate row from cursor pagination!

                    async def get_market(self, _mid: str) -> dict[str, Any]:
                        return {
                            "id": "m1", "status": "RESOLVED", "conditionId": "0x" + "1" * 64,
                            "isNegRisk": False, "isYieldBearing": False,
                            "outcomes": [{"name": "Up", "indexSet": 1, "status": "WON"}, {"name": "Down", "indexSet": 2, "status": "LOST"}],
                        }

                class _FakeChain:
                    wallet = type("W", (), {"signer": "0x" + "1" * 40})()
                    async def bnb_balance(self) -> int:
                        return 10**16

                try:
                    rdm = AutoRedeemer(_FakeApi(), _FakeChain(), ld, min_usd=1.0)  # type: ignore[arg-type]
                    res = await rdm.run_pass(1_700_000_500_000, dry_run=True)
                    self.assertEqual(seen_pages, [200])
                    # Duplicate row counted ONCE (not twice!)
                    self.assertEqual(res["claimable"], 1)
                finally:
                    ld.close()

        asyncio.run(_run_rdm())

    def test_idle_session_recycle_and_unknown_order_404_fast_self_heal(self) -> None:
        from predict_client import PredictApi
        # 1) Hot-path _get_session() MUST keep warm session even after >= 45s idle (no self-inflicted TLS
        #    handshake during urgent cancel); only _reset_session() recycles on real transport/timeout error!
        api = PredictApi("https://api.predict.fun/v1", api_key="k")
        try:
            s1 = api._get_session()
            if s1 is not None:
                api._tls.last_used -= (api.SESSION_MAX_IDLE_S + 5.0)
                s2 = api._get_session()
                self.assertIs(s1, s2)
                s3 = api._reset_session()
                self.assertIsNot(s1, s3)
        finally:
            api.close()

        # 2) Stuck no-oid `cancelling`/`unknown` order self-heals to `not_found` after >=6 404s over >=15s & >=20s age!
        async def _run_heal() -> None:
            with tempfile.TemporaryDirectory() as td:
                cfg = _make_cfg(Path(td), {"MARKETS": "BNB-15M"})
                bot = V5ELiveBot(cfg)
                bot.mode = "live"
                try:
                    t0 = 1_700_000_500_000
                    spec = ALL_SPECS["BNB-15M"]
                    st_ms, en_ms = spec.current_window(t0)
                    slug = spec.slug_of(st_ms)
                    bot.ledger.upsert_market(slug, "m-bnb", "BNB-15M", "BNB", "15m", st_ms, en_ms, 450.0, True, t0)
                    oh = "0x" + "3" * 64
                    bot.ledger.record_order_prepared(
                        order_hash=oh, salt=303, mode="live", strategy=STRATEGY_ID,
                        slug=slug, market_id="m-bnb", spec_key="BNB-15M", asset="BNB", tf="15m",
                        start_ms=st_ms, side="down", price=0.54, shares=1.89, notional_u=1.02,
                        created_ms=t0, expiry_ms=en_ms + 60_000, model_p_at_place=0.59,
                        edge_at_place_c=5.0, placed_bid=0.54, placed_ask=0.56, ctx_place_json="{}",
                    )
                    bot.ledger.update_order(oh, status="cancelling", error="Read timed out", now_ms=t0 + 8_000)

                    async def _mock_404(_h: str, **_kw: Any) -> dict[str, Any] | None:
                        return None

                    bot.api.get_order_by_hash = _mock_404  # type: ignore[method-assign]
                    ord_row = bot.ledger.get_order(oh)
                    assert ord_row is not None

                    # Checks 1..5 inside 12s -> MUST still hold `cancelling` (conservative grace)
                    for i in range(5):
                        await bot._reconcile_live_order(ord_row, t0 + 9_000 + i * 2_000, open_list_complete=True)
                    r_mid = bot.ledger.get_order(oh)
                    assert r_mid is not None
                    self.assertEqual(r_mid["status"], "cancelling")

                    # Check 6 at t0 + 25s (span 16s >= 15s, age 25s >= 20s) -> MUST auto-release to `not_found`!
                    await bot._reconcile_live_order(ord_row, t0 + 25_000, open_list_complete=True)
                    r_done = bot.ledger.get_order(oh)
                    assert r_done is not None
                    self.assertEqual(r_done["status"], "not_found")
                    self.assertEqual(len(bot.ledger.active_orders("live")), 0)
                finally:
                    bot.close()

        asyncio.run(_run_heal())

    def test_non_shock_drift_ttl_cooldown_250ms_vs_shock_3000ms_and_noop_fail_closed(self) -> None:
        from strategy_v5e import (
            ENTRY_THROTTLE_MS,
            NON_SHOCK_CANCEL_COOLDOWN_MS,
            POST_CANCEL_BLIND_LOCK_MS,
            POST_CANCEL_COOLDOWN_MS,
            POST_FILL_COOLDOWN_MS,
            POST_ONLY_REJECT_FALLBACK_MS,
        )

        async def _run_cd() -> None:
            with tempfile.TemporaryDirectory() as td:
                cfg = _make_cfg(Path(td), {"MARKETS": "BTC-15M,ETH-15M"})
                bot = V5ELiveBot(cfg)
                bot.mode = "live"
                try:
                    t0 = 1_700_000_500_000
                    # HFT zero-artificial-delay defaults (320 RPS tier)
                    self.assertEqual(ENTRY_THROTTLE_MS, 0)
                    self.assertEqual(NON_SHOCK_CANCEL_COOLDOWN_MS, 0)
                    self.assertEqual(POST_CANCEL_COOLDOWN_MS, 0)
                    self.assertEqual(POST_FILL_COOLDOWN_MS, 0)

                    # 1) All confirmed non-noop cancels (drift/ttl/shields/edge_decay) -> 0ms artificial cooldown!
                    for src in ("drift", "ttl", "spot_shield", "xex_shield", "perp_shield", "book_shield", "edge_decay"):
                        bot._cooldown_until_ms.clear()
                        bot._apply_cancel_cooldown("BTC-15M", t0, source=src)
                        self.assertEqual(bot._cooldown_until_ms.get("BTC-15M", 0), 0)
                        bot._apply_cancel_cooldown("BTC-15M", t0, t0 + 40, source=src, was_noop=False)
                        self.assertEqual(bot._cooldown_until_ms.get("BTC-15M", 0), 0)

                    # 2) Fill cooldown -> 0ms (real-time shields + max_fills guard re-entry)
                    bot._apply_fill_cooldown("BTC-15M", t0)
                    self.assertEqual(bot._cooldown_until_ms.get("BTC-15M", 0), 0)

                    # 3) noop cancel -> Fail-Closed MUST keep 2000ms reconciliation blind lock!
                    bot._cooldown_until_ms.clear()
                    bot._apply_cancel_cooldown("BTC-15M", t0, t0 + 40, source="drift", was_noop=True)
                    self.assertEqual(bot._cooldown_until_ms["BTC-15M"], t0 + POST_CANCEL_BLIND_LOCK_MS)

                    # 4) post_only_reject -> waits only for next fresh Predict WS book frame (100ms fallback, 0ms WS unlock!)
                    bot._cooldown_until_ms.clear()
                    bot._reject_wait_book_until_ms.clear()
                    bot._apply_cancel_cooldown("ETH-15M", t0, t0 + 20, source="post_only_reject")
                    self.assertEqual(bot._cooldown_until_ms.get("ETH-15M", 0), 0)
                    self.assertEqual(bot._reject_wait_book_until_ms["ETH-15M"], t0 + 20 + POST_ONLY_REJECT_FALLBACK_MS)
                    self.assertFalse(bot._try_force_entry("ETH-15M", t0 + 30))

                    # Fresh WS book frame on ETH-15M immediately clears post_only_reject wait at 0ms & wakes entry!
                    spec_eth = ALL_SPECS["ETH-15M"]
                    st_e, en_e = spec_eth.current_window(t0)
                    slug_e = spec_eth.slug_of(st_e)
                    bot.windows["ETH-15M"] = WindowState(
                        spec=spec_eth, start_ms=st_e, end_ms=en_e, slug=slug_e,
                        meta=MarketMeta(
                            market_id="m-eth-rej", slug=slug_e, condition_id="0xc", question="ETH 15m",
                            status="REGISTERED", trading_status="OPEN", fee_bps=200,
                            neg_risk=False, yield_bearing=True, up_token="u", down_token="d",
                            up_index_set=1, down_index_set=2, up_is_first=True,
                            start_price=3_000.0, resolved_outcome=None, fetched_ms=t0,
                        ),
                        line=3_000.0, line_is_oracle=True,
                    )
                    bot.market_id_to_key["m-eth-rej"] = "ETH-15M"
                    bot._on_ws_book("m-eth-rej", ((0.60, 100.0),), ((0.62, 100.0),), t0 + 25)
                    self.assertNotIn("ETH-15M", bot._reject_wait_book_until_ms)
                    self.assertIn("ETH-15M", bot._force_entry_keys)

                    # 5) End-to-end `_cancel_single_live_oid` returning removed -> 0ms cooldown,
                    #    immediate risk release (no 3.5s lock!), AND immediate cancel-replace wakeup!
                    bot._cooldown_until_ms.clear()
                    bot._force_entry_keys.clear()
                    bot.express_event.clear()
                    spec = ALL_SPECS["BTC-15M"]
                    now_ms = bot.now_ms()
                    st_ms, en_ms = spec.current_window(now_ms)
                    slug = spec.slug_of(st_ms)
                    bot.ledger.upsert_market(slug, "m-cd", "BTC-15M", "BTC", "15m", st_ms, en_ms, 50_000.0, True, now_ms)
                    oh = "0x" + "8" * 64
                    bot.ledger.record_order_prepared(
                        order_hash=oh, salt=808, mode="live", strategy=STRATEGY_ID,
                        slug=slug, market_id="m-cd", spec_key="BTC-15M", asset="BTC", tf="15m",
                        start_ms=st_ms, side="up", price=0.60, shares=2.5, notional_u=1.50,
                        created_ms=now_ms - 500, expiry_ms=en_ms + 60_000, model_p_at_place=0.68,
                        edge_at_place_c=8.0, placed_bid=0.60, placed_ask=0.62, ctx_place_json="{}",
                    )
                    bot.ledger.update_order(oh, order_id="oid-drift-1", status="open", now_ms=now_ms - 450)
                    bot._refresh_active_keys()

                    async def _mock_rm(ids: list[str]) -> dict[str, list[str]]:
                        return {"removed": list(ids), "noop": []}

                    bot.api.remove_orders = _mock_rm  # type: ignore[method-assign]
                    ord_r = bot.ledger.get_order(oh)
                    assert ord_r is not None
                    t_before = bot.now_ms()
                    ok = await bot._cancel_single_live_oid(ord_r, "drift", "买单落后买一", t_before)
                    self.assertTrue(ok)
                    self.assertEqual(bot._cooldown_until_ms.get("BTC-15M", 0), 0)
                    # Clean removed cancel immediately frees risk cap (NOT stuck for 3.5s!) and wakes express_loop!
                    self.assertAlmostEqual(bot.ledger.market_risk_usd(slug, "live", now_ms=bot.now_ms()), 0.0, places=4)
                    self.assertNotIn("BTC-15M", bot._active_order_keys)
                    self.assertIn("BTC-15M", bot._force_entry_keys)
                    self.assertTrue(bot.express_event.is_set())

                    # 6) End-to-end noop cancel -> reserves risk & locks until reconciled, unlocks immediately on final 0-fill!
                    oh_np = "0x" + "9" * 64
                    bot.ledger.record_order_prepared(
                        order_hash=oh_np, salt=809, mode="live", strategy=STRATEGY_ID,
                        slug=slug, market_id="m-cd", spec_key="BTC-15M", asset="BTC", tf="15m",
                        start_ms=st_ms, side="up", price=0.60, shares=2.5, notional_u=1.50,
                        created_ms=now_ms - 200, expiry_ms=en_ms + 60_000, model_p_at_place=0.68,
                        edge_at_place_c=8.0, placed_bid=0.60, placed_ask=0.62, ctx_place_json="{}",
                    )
                    bot.ledger.update_order(oh_np, order_id="oid-noop-1", status="open", now_ms=now_ms - 150)

                    async def _mock_rm_noop(ids: list[str]) -> dict[str, list[str]]:
                        return {"removed": [], "noop": list(ids)}

                    async def _mock_get_cancelled(_oh: str, **_kw: Any) -> dict[str, Any]:
                        return {"id": "oid-noop-1", "status": "CANCELLED", "amountFilled": "0", "amount": str(int(2.5e18))}

                    bot.api.remove_orders = _mock_rm_noop  # type: ignore[method-assign]
                    bot.api.get_order_by_hash = _mock_get_cancelled  # type: ignore[method-assign]
                    bot._force_entry_keys.clear()
                    ord_np = bot.ledger.get_order(oh_np)
                    assert ord_np is not None
                    ok_np = await bot._cancel_single_live_oid(ord_np, "spot_shield", "noop测试", bot.now_ms())
                    self.assertTrue(ok_np)
                    # Confirmed final 0-fill -> blind lock & risk reserve cleared immediately & requote woken!
                    self.assertEqual(bot._cooldown_until_ms.get("BTC-15M", 0), 0)
                    self.assertAlmostEqual(bot.ledger.market_risk_usd(slug, "live", now_ms=bot.now_ms()), 0.0, places=4)
                    self.assertIn("BTC-15M", bot._force_entry_keys)
                finally:
                    bot.close()

        asyncio.run(_run_cd())

    def test_spot_shield_decoupled_from_perp_obi_flicker_triggers_on_true_spot_drop(self) -> None:
        from strategy_v5e import compute_v5e_p_spot_up, compute_v5e_p_up

        with tempfile.TemporaryDirectory() as td:
            cfg = _make_cfg(Path(td), {"MARKETS": "BTC-15M"})
            now_ms = 1_700_000_300_000
            # Zero-drift Stage-2 pricing: perp_obi_5=+0.95 NEVER inflates p_xex above p_spot!
            ctx_place = _make_ctx(
                now_ms=now_ms, spot_mid=50_110.0, up_bid=0.65, up_ask=0.67,
                sigma_har=1.10, deribit_iv=1.15, xex_lead_bps=0.2,
                perp_obi_5=0.95, perp_ofi_5s=0.40, spot_ofi_5s=0.30, mom_3s_bps=0.5,
            )
            p_xex_place = compute_v5e_p_up(ctx_place, now_ms)
            p_spot_place = compute_v5e_p_spot_up(ctx_place, now_ms)
            assert p_xex_place is not None and p_spot_place is not None
            self.assertAlmostEqual(p_xex_place, p_spot_place, places=12)

            intent, note = evaluate_v5e_entry(
                cfg, ctx_place, now_ms,
                market_fill_count=0, market_risk_usd=0.0, slot_risk_usd=0.0,
                unsettled_risk_usd=0.0, cum_realized_pnl=0.0, p_up=p_xex_place,
            )
            self.assertIsNotNone(intent, note)
            assert intent is not None
            place_ctx_obj = json.loads(intent.ctx_json)
            self.assertIn("p_spot", place_ctx_obj)
            self.assertIn("spot_mid", place_ctx_obj)
            self.assertAlmostEqual(float(place_ctx_obj["p_spot"]), p_spot_place, places=4)
            self.assertAlmostEqual(float(place_ctx_obj["spot_mid"]), 50_110.0, places=4)

            order_row = {
                "slug": ctx_place.slug,
                "side": intent.side,
                "price": intent.price,
                "shares": intent.shares,
                "created_ms": now_ms,
                "model_p_at_place": intent.model_p_side,
                "ctx_place_json": intent.ctx_json,
            }

            # 1) perp_obi_5 flickers down from +0.95 -> -0.45 while spot_mid is FLAT!
            #    With zero-drift pricing, fair value stays identical and spot_shield MUST NOT fire!
            ctx_flicker = _make_ctx(
                now_ms=now_ms + 800, spot_mid=50_110.0, up_bid=0.60, up_ask=0.62,
                sigma_har=1.10, deribit_iv=1.15, xex_lead_bps=0.2,
                perp_obi_5=-0.45, perp_ofi_5s=0.0, spot_ofi_5s=0.0, mom_3s_bps=0.5,
            )
            p_xex_flicker = compute_v5e_p_up(ctx_flicker, now_ms + 800)
            assert p_xex_flicker is not None
            self.assertIsNone(evaluate_v5e_cancel(order_row, ctx_flicker, now_ms + 800, p_xex_flicker, is_book_event=False))

            # 2) True spot_mid drop >= 1.2bp (even with mom_3s_bps=+40bp!) -> spot_shield MUST fire immediately!
            ctx_spot_drop = _make_ctx(
                now_ms=now_ms + 1_200, spot_mid=50_095.0, up_bid=0.60, up_ask=0.62,
                sigma_har=1.10, deribit_iv=1.15, xex_lead_bps=0.2,
                perp_obi_5=0.95, perp_ofi_5s=0.40, spot_ofi_5s=0.30, mom_3s_bps=40.0,
            )
            p_xex_drop = compute_v5e_p_up(ctx_spot_drop, now_ms + 1_200)
            sig = evaluate_v5e_cancel(order_row, ctx_spot_drop, now_ms + 1_200, p_xex_drop, is_book_event=False)
            self.assertIsNotNone(sig)
            assert sig is not None
            self.assertEqual(sig.source, "spot_shield")

    def test_fast_entry_bypass_triggers_coalesce_and_xex_lag_monitors(self) -> None:
        from feeds import SpotTick

        async def _run() -> None:
            with tempfile.TemporaryDirectory() as td:
                cfg = _make_cfg(Path(td), {"MODE": "paper", "MARKETS": "BTC-15M"})
                bot = V5ELiveBot(cfg)
                try:
                    spec = ALL_SPECS["BTC-15M"]
                    t0 = 1_700_000_300_000
                    st_ms, en_ms = spec.current_window(t0)
                    slug = spec.slug_of(st_ms)
                    ws = WindowState(
                        spec=spec, start_ms=st_ms, end_ms=en_ms, slug=slug,
                        meta=MarketMeta(
                            market_id="m-fast", slug=slug, condition_id="0xcond", question="BTC 15m",
                            status="REGISTERED", trading_status="OPEN", fee_bps=200,
                            neg_risk=False, yield_bearing=True, up_token="u", down_token="d",
                            up_index_set=1, down_index_set=2, up_is_first=True,
                            start_price=50_000.0, resolved_outcome=None, fetched_ms=t0,
                        ),
                        line=50_000.0, line_is_oracle=True,
                    )
                    bot.windows["BTC-15M"] = ws
                    bot.market_id_to_key["m-fast"] = "BTC-15M"

                    # 1) Initial book snapshot -> BBO changed from None -> triggers fast entry!
                    bot._on_ws_book("m-fast", ((0.60, 100.0),), ((0.61, 100.0),), t0)
                    self.assertIn("BTC-15M", bot._force_entry_keys)
                    self.assertTrue(bot.express_event.is_set())
                    bot._force_entry_keys.clear()
                    bot.express_event.clear()

                    # 2) Size-only book update at same 0.60/0.61 prices -> MUST NOT trigger fast entry!
                    bot._on_ws_book("m-fast", ((0.60, 250.0),), ((0.61, 80.0),), t0 + 50)
                    self.assertNotIn("BTC-15M", bot._force_entry_keys)

                    # 3) Ask widens 0.61 -> 0.62 (2c spread opens!) -> triggers fast entry immediately!
                    bot._on_ws_book("m-fast", ((0.60, 250.0),), ((0.62, 80.0),), t0 + 60)
                    self.assertIn("BTC-15M", bot._force_entry_keys)
                    bot._force_entry_keys.clear()

                    # 4) 0ms zero-coalesce HFT mode: another BBO price change 5ms later triggers IMMEDIATELY!
                    self.assertEqual(bot.FAST_ENTRY_COALESCE_MS, 0)
                    bot._on_ws_book("m-fast", ((0.60, 250.0),), ((0.63, 80.0),), t0 + 65)
                    self.assertIn("BTC-15M", bot._force_entry_keys)
                    bot._force_entry_keys.clear()
                    # And another BBO change 20ms later also triggers immediately!
                    bot._on_ws_book("m-fast", ((0.60, 250.0),), ((0.62, 80.0),), t0 + 85)
                    self.assertIn("BTC-15M", bot._force_entry_keys)
                    bot._force_entry_keys.clear()

                    # 5) Spot jump >= 1.5bp triggers fast entry; < 1.5bp does NOT!
                    bot._last_entry_spot_mid["BTCUSDT"] = 50_000.0
                    bot._on_spot_tick("BTCUSDT", 50_005.0, t0 + 120)  # +1.0bp < 1.5bp
                    self.assertNotIn("BTC-15M", bot._force_entry_keys)
                    bot._on_spot_tick("BTCUSDT", 50_009.0, t0 + 130)  # +1.8bp >= 1.5bp
                    self.assertIn("BTC-15M", bot._force_entry_keys)
                    self.assertAlmostEqual(bot._last_entry_spot_mid["BTCUSDT"], 50_009.0)
                    bot._force_entry_keys.clear()

                    # 6) Perp lead is EDGE + >=0.5bp STEP triggered (NOT 50Hz level-triggered!):
                    bot.spot.ticks["BTCUSDT"] = SpotTick("BTCUSDT", 50_000.0, 50_000.0, 50_000.0, t0 + 200)
                    bot.perp._basis_ema["BTCUSDT"] = (0.0, t0 + 200)
                    bot.perp.ticks["BTCUSDT"] = SpotTick("BTCUSDT", 50_004.0, 50_004.0, 50_004.0, t0 + 200)  # +0.8bp < 1.5bp
                    bot._on_perp_tick("BTCUSDT", 50_004.0, t0 + 200)
                    self.assertNotIn("BTC-15M", bot._force_entry_keys)
                    # Crosses >= 1.5bp (+2.0bp) -> triggers once immediately!
                    bot.perp.ticks["BTCUSDT"] = SpotTick("BTCUSDT", 50_010.0, 50_010.0, 50_010.0, t0 + 225)  # +2.0bp
                    bot._on_perp_tick("BTCUSDT", 50_010.0, t0 + 225)
                    self.assertIn("BTC-15M", bot._force_entry_keys)
                    bot._force_entry_keys.clear()
                    # Stays elevated (+2.2bp, delta +0.2bp < 0.5bp) even >20ms later -> MUST NOT spin/re-trigger!
                    bot.perp.ticks["BTCUSDT"] = SpotTick("BTCUSDT", 50_011.0, 50_011.0, 50_011.0, t0 + 260)  # +2.2bp
                    bot._on_perp_tick("BTCUSDT", 50_011.0, t0 + 260)
                    self.assertNotIn("BTC-15M", bot._force_entry_keys)
                    # Surges further by >= 0.5bp (+2.6bp vs +2.0bp = +0.6bp) -> triggers again!
                    bot.perp.ticks["BTCUSDT"] = SpotTick("BTCUSDT", 50_013.0, 50_013.0, 50_013.0, t0 + 290)  # +2.6bp
                    bot._on_perp_tick("BTCUSDT", 50_013.0, t0 + 290)
                    self.assertIn("BTC-15M", bot._force_entry_keys)
                    bot._force_entry_keys.clear()
                    # Cools back below 1.5bp (+1.0bp) -> clears latch so next crossing >= 1.5bp triggers fresh!
                    bot.perp.ticks["BTCUSDT"] = SpotTick("BTCUSDT", 50_005.0, 50_005.0, 50_005.0, t0 + 320)  # +1.0bp
                    bot._on_perp_tick("BTCUSDT", 50_005.0, t0 + 320)
                    self.assertNotIn("BTCUSDT", bot._last_fast_perp_lead)
                    bot.perp.ticks["BTCUSDT"] = SpotTick("BTCUSDT", 50_010.0, 50_010.0, 50_010.0, t0 + 350)  # +2.0bp again
                    bot._on_perp_tick("BTCUSDT", 50_010.0, t0 + 350)
                    self.assertIn("BTC-15M", bot._force_entry_keys)
                    bot._force_entry_keys.clear()

                    # 7) Depth-only tick MUST NOT trigger fast entry (stays damped by 180ms throttle)
                    bot._on_depth_tick("BTCUSDT", None, t0 + 380)
                    self.assertNotIn("BTC-15M", bot._force_entry_keys)

                    # 8) Active order / cooldown / paused suppress fast entry
                    bot._active_order_keys.add("BTC-15M")
                    self.assertFalse(bot._try_force_entry("BTC-15M", t0 + 420))
                    bot._active_order_keys.discard("BTC-15M")
                    bot._cooldown_until_ms["BTC-15M"] = t0 + 600
                    self.assertFalse(bot._try_force_entry("BTC-15M", t0 + 500))
                    bot._cooldown_until_ms.clear()
                    bot.paused = True
                    self.assertFalse(bot._try_force_entry("BTC-15M", t0 + 620))
                    bot.paused = False
                    self.assertTrue(bot._try_force_entry("BTC-15M", t0 + 640))

                    # 9) OKX & Bybit _EventLagMonitor: initial snapshots exempt, `ts` preferred over `cts`, stale delta syncs L1!
                    self.assertEqual(bot.xex.bybit_lag_mon.drop_ms, 1_500)
                    self.assertEqual(bot.xex.okx_lag_mon.drop_ms, 1_500)

                    # Bybit test:
                    l1_state: dict[str, list[float]] = {}
                    bot.xex.bybit_lag_mon.reset()
                    bot.xex.bybit_msgs = 0
                    # (a) Initial snapshot with old `cts` (-4000ms) -> type="snapshot" MUST bypass lag drop & NOT poison monitor!
                    bot.xex._apply_bybit_l1_msg(
                        {"topic": "orderbook.1.BTCUSDT", "type": "snapshot", "ts": 2_000_000, "cts": 1_996_000,
                         "data": {"b": [["84000", "2"]], "a": [["84001", "2"]]}},
                        l1_state, 2_000_050,
                    )
                    self.assertEqual(bot.xex.bybit_msgs, 1)
                    # (b) Fresh delta uses server push `ts` (even if `cts` lags) to set clean baseline:
                    bot.xex._apply_bybit_l1_msg(
                        {"topic": "orderbook.1.BTCUSDT", "type": "delta", "ts": 2_000_100, "cts": 1_997_000,
                         "data": {"b": [["84000", "3"]], "a": []}},
                        l1_state, 2_000_150,
                    )
                    self.assertEqual(bot.xex.bybit_msgs, 2)
                    # (c) Stale ask-only delta (+2000ms lag on `ts`): ask moves 84001 -> 84050; callback suppressed, local L1 updated!
                    bot.xex._apply_bybit_l1_msg(
                        {"topic": "orderbook.1.BTCUSDT", "type": "delta", "ts": 2_000_200, "cts": 2_000_200,
                         "data": {"b": [], "a": [["84050", "5"]]}},
                        l1_state, 2_002_250,
                    )
                    self.assertEqual(bot.xex.bybit_msgs, 2)  # stale frame suppressed
                    self.assertEqual(l1_state["BTCUSDT"][2], 84050.0)  # local ask MUST be synced!
                    # (d) Fresh bid-only delta: bid moves 84000 -> 84049 (a omitted); book stays valid 84049 <= 84050!
                    bot.xex._apply_bybit_l1_msg(
                        {"topic": "orderbook.1.BTCUSDT", "type": "delta", "ts": 2_002_300, "cts": 2_002_300,
                         "data": {"b": [["84049", "4"]], "a": []}},
                        l1_state, 2_002_350,
                    )
                    self.assertEqual(bot.xex.bybit_msgs, 3)
                    self.assertEqual(l1_state["BTCUSDT"][0], 84049.0)
                    self.assertEqual(l1_state["BTCUSDT"][2], 84050.0)

                    # OKX test: initial cached frame per symbol with old `ts` (-4000ms) MUST be accepted; subsequent stale dropped!
                    bot.xex.okx_lag_mon.reset()
                    bot.xex.okx_msgs = 0
                    seen_okx: set[str] = set()
                    inst_map = {"BTC-USDT-SWAP": "BTCUSDT", "BNB-USDT-SWAP": "BNBUSDT"}
                    # Fresh BTC initial + second tick establishes 50ms offset
                    bot.xex._apply_okx_bbo_msg(
                        {"arg": {"instId": "BTC-USDT-SWAP"}, "data": [{"ts": "3000000", "bids": [["84000", "2"]], "asks": [["84001", "2"]]}]},
                        inst_map, seen_okx, 3_000_050,
                    )
                    bot.xex._apply_okx_bbo_msg(
                        {"arg": {"instId": "BTC-USDT-SWAP"}, "data": [{"ts": "3000100", "bids": [["84000", "3"]], "asks": [["84001", "2"]]}]},
                        inst_map, seen_okx, 3_000_150,
                    )
                    self.assertEqual(bot.xex.okx_msgs, 2)
                    # Quiet BNB initial cached frame with ts 4s old -> MUST NOT be falsely dropped as stale!
                    bot.xex._apply_okx_bbo_msg(
                        {"arg": {"instId": "BNB-USDT-SWAP"}, "data": [{"ts": "2996200", "bids": [["600", "5"]], "asks": [["600.1", "5"]]}]},
                        inst_map, seen_okx, 3_000_200,
                    )
                    self.assertEqual(bot.xex.okx_msgs, 3)
                    # Subsequent truly stale BNB frame (+2000ms lag) -> MUST be dropped!
                    bot.xex._apply_okx_bbo_msg(
                        {"arg": {"instId": "BNB-USDT-SWAP"}, "data": [{"ts": "3000200", "bids": [["600", "6"]], "asks": [["600.1", "5"]]}]},
                        inst_map, seen_okx, 3_002_250,
                    )
                    self.assertEqual(bot.xex.okx_msgs, 3)
                finally:
                    bot.close()

        asyncio.run(_run())

    def test_hot_pool_sizing_and_keepalive_warmup(self) -> None:
        import time
        import predict_client as pc
        from predict_client import PredictApi

        async def _run() -> None:
            api = PredictApi("https://api.predict.fun/v1", api_key="k")
            self.assertEqual(api.CANCEL_WORKERS, 6)
            self.assertEqual(api.WRITE_WORKERS, 6)
            self.assertEqual(api.READ_PARALLEL, 8)
            self.assertEqual(api.WARM_IDLE_S, 15.0)

            calls: list[tuple[str, Any]] = []
            orig_http = pc._http_sync

            def _fake_http(
                url: str,
                payload: Any,
                timeout: float,
                headers: dict[str, str],
                allow_stale_retry: bool = False,
                get_session: Any = None,
                reset_session: Any = None,
                allow_timeout_retry: bool = False,
                connect_timeout: float | None = None,
                before_send: Any = None,
            ) -> str:
                if get_session is not None:
                    get_session()
                calls.append((url, connect_timeout))
                return '{"success":true}'

            pc._http_sync = _fake_http
            try:
                # 0) include_cancel=False warms ONLY _write_pool (6 workers) and leaves _cancel_pool untouched!
                w0 = await api.warm_hot_pools("/markets/123", include_cancel=False)
                self.assertEqual(w0, api.WRITE_WORKERS)
                self.assertEqual(len(calls), 6)

                # 1) include_cancel=True warms remaining 6 cold _cancel_pool workers (6 write workers already warm!)
                w1 = await api.warm_hot_pools("/markets/123", include_cancel=True)
                self.assertEqual(w1, api.CANCEL_WORKERS)
                n_after_first = len(calls)
                self.assertEqual(n_after_first, 12)
                self.assertTrue(all(u.endswith("/markets/123") and ct == 0.5 for u, ct in calls))

                # 2) Immediately warm again -> all 12 workers are already <15s warm -> 0 extra HTTP!
                w2 = await api.warm_hot_pools("/markets/123")
                self.assertEqual(w2, 0)
                self.assertEqual(len(calls), n_after_first)

                # 3) Under normal 429 cooldown -> warm-up skipped completely!
                api.blocked_until = time.monotonic() + 20.0
                w3 = await api.warm_hot_pools("/markets/123", min_idle_s=0.0)
                self.assertEqual(w3, 0)
                self.assertEqual(len(calls), n_after_first)

                # 4) Bot-level guard: idle warms all 6+6; active order leaves >=4 free in BOTH pools (budget=2); busy=0!
                with tempfile.TemporaryDirectory() as td:
                    cfg = _make_cfg(Path(td), {"MARKETS": "BTC-15M"})
                    bot = V5ELiveBot(cfg)
                    bot.mode = "live"
                    try:
                        t0 = 1_700_000_500_000
                        spec = ALL_SPECS["BTC-15M"]
                        st_ms, en_ms = spec.current_window(t0)
                        slug = spec.slug_of(st_ms)
                        meta = MarketMeta(
                            market_id="m-btc", slug=slug, condition_id="0x1", question="q",
                            status="OPEN", trading_status="OPEN", fee_bps=200, neg_risk=False,
                            yield_bearing=False, up_token="1", down_token="2",
                            up_index_set=1, down_index_set=2, up_is_first=True,
                            start_price=60_000.0, resolved_outcome=None, fetched_ms=t0,
                        )
                        bot.windows["BTC-15M"] = WindowState(spec=spec, start_ms=st_ms, end_ms=en_ms, slug=slug, meta=meta)
                        warm_seen: list[tuple[str, float | None, bool, int | None, int | None]] = []

                        async def _spy_warm(
                            probe_path: str,
                            *,
                            min_idle_s: float | None = None,
                            include_cancel: bool = True,
                            cancel_budget: int | None = None,
                            write_budget: int | None = None,
                        ) -> int:
                            warm_seen.append((probe_path, min_idle_s, include_cancel, cancel_budget, write_budget))
                            return 0

                        bot.api.warm_hot_pools = _spy_warm  # type: ignore[method-assign]
                        # (a) Pre-open quiet (elapsed=3s < 4.5s), 0 active orders -> min_idle=10.0, cancel=6, write=6
                        bot.now_ms = lambda: st_ms + 3_000  # type: ignore[method-assign]
                        bot._last_pool_warm_mono = 0.0
                        await bot._maintain_live_infra()
                        self.assertEqual(warm_seen[-1], ("/markets/m-btc", 10.0, True, 6, 6))

                        # (b) Trading active (elapsed=6s >= 4.5s) + resting order -> cancel=2 (>=4 free!), write=2 (>=4 free!)
                        bot.now_ms = lambda: st_ms + 6_000  # type: ignore[method-assign]
                        bot._active_order_keys.add("BTC-15M")
                        bot._last_pool_warm_mono = 0.0
                        await bot._maintain_live_infra()
                        self.assertEqual(warm_seen[-1], ("/markets/m-btc", bot.api.WARM_IDLE_S, True, 2, 2))

                        # (c) Cancel actively in flight -> include_cancel=False, cancel_budget=0; write still 2!
                        bot._cancelling_oids.add("oid-busy")
                        bot._last_pool_warm_mono = 0.0
                        await bot._maintain_live_infra()
                        self.assertEqual(warm_seen[-1], ("/markets/m-btc", bot.api.WARM_IDLE_S, False, 0, 2))

                        # (d) Submit actively in flight -> write_budget=0!
                        dummy_task = asyncio.create_task(asyncio.sleep(0))
                        bot._inflight_submits.add(dummy_task)
                        bot._last_pool_warm_mono = 0.0
                        await bot._maintain_live_infra()
                        self.assertEqual(warm_seen[-1], ("/markets/m-btc", bot.api.WARM_IDLE_S, False, 0, 0))
                        bot._inflight_submits.discard(dummy_task)
                        await dummy_task
                    finally:
                        bot.close()
            finally:
                pc._http_sync = orig_http
                api.close()

        asyncio.run(_run())

    def test_cancel_auth_nonblocking_and_429_immune(self) -> None:
        import base64
        import time
        from predict_client import ApiError, PredictApi

        def _make_jwt(exp_ts: int) -> str:
            hdr = base64.urlsafe_b64encode(b'{"alg":"HS256"}').rstrip(b"=").decode()
            pld = base64.urlsafe_b64encode(f'{{"exp":{exp_ts}}}'.encode()).rstrip(b"=").decode()
            return f"{hdr}.{pld}.sig"

        class _FakeWallet:
            maker = "0x" + "a" * 40

            def sign_text(self, message: str) -> str:
                return "0x" + "b" * 130

        async def _run() -> None:
            api = PredictApi("https://api.predict.fun/v1", api_key="k", wallet=_FakeWallet())  # type: ignore[arg-type]
            seen: list[tuple[str, bool]] = []
            auth_timeouts: list[tuple[str, float, float | None]] = []
            fresh_jwt = _make_jwt(int(time.time()) + 3600)

            async def _fake_call(
                method: str,
                path: str,
                payload: dict[str, Any] | None = None,
                timeout: float = 12.0,
                priority: bool = False,
                include_auth: bool = True,
                before_send: Any = None,
                connect_timeout: float | None = None,
                bypass_cooldown: bool = False,
            ) -> Any:
                use_cancel_lane = (path == "/orders/remove") or bypass_cooldown
                if api.cooldown_left(is_cancel=use_cancel_lane) > 0:
                    raise ApiError("Predict 限流冷却中", status=429, retry_after=20.0)
                seen.append((path, bypass_cooldown))
                if path in ("/auth/message", "/auth"):
                    auth_timeouts.append((path, timeout, connect_timeout))
                if path == "/auth/message":
                    return {"data": {"message": "hello"}}
                if path == "/auth":
                    return {"data": {"token": fresh_jwt}}
                if path == "/orders/remove":
                    ids = (payload or {}).get("data", {}).get("ids", [])
                    return {"success": True, "data": {"removed": ids, "noop": []}}
                return {"success": True, "data": {}}

            api.call = _fake_call  # type: ignore[method-assign]
            try:
                # Case A: JWT has 180s left (inside 300s soft window, > 30s hard margin) AND normal 429 active!
                # Urgent cancel MUST proceed immediately without calling /auth/message or tripping 429!
                api.jwt = _make_jwt(int(time.time()) + 180)
                api.jwt_exp = int(time.time()) + 180
                api.blocked_until = time.monotonic() + 20.0
                res_a = await api.remove_orders(["ord-1"])
                self.assertEqual(res_a["removed"], ["ord-1"])
                self.assertEqual(seen, [("/orders/remove", False)])

                # Case B: Same 180s TTL, NO 429 -> cancel flies out immediately AND background refresh updates JWT!
                seen.clear()
                api.blocked_until = 0.0
                res_b = await api.remove_orders(["ord-2"])
                self.assertEqual(res_b["removed"], ["ord-2"])
                self.assertEqual(seen[0], ("/orders/remove", False))
                if api._bg_auth_task is not None:
                    await api._bg_auth_task
                self.assertEqual(api.jwt, fresh_jwt)
                self.assertIn(("/auth/message", False), seen)
                self.assertIn(("/auth", False), seen)

                # Case C: Emergency (< 10s left) even during 20s normal 429 -> cancel auth uses bypass_cooldown=True!
                seen.clear()
                api.jwt = _make_jwt(int(time.time()) + 10)
                api.jwt_exp = int(time.time()) + 10
                api.blocked_until = time.monotonic() + 20.0
                res_c = await api.remove_orders(["ord-3"])
                self.assertEqual(res_c["removed"], ["ord-3"])
                self.assertEqual(
                    seen,
                    [("/auth/message", True), ("/auth", True), ("/orders/remove", False)],
                )
                self.assertTrue(auth_timeouts)
                self.assertTrue(all(to == 4.0 and ct == 1.5 for _, to, ct in auth_timeouts))

                # Case D: Normal (non-cancel) authed call with 180s TTL during 20s 429 still respects 429!
                seen.clear()
                api.jwt = _make_jwt(int(time.time()) + 180)
                api.jwt_exp = int(time.time()) + 180
                api.blocked_until = time.monotonic() + 20.0
                with self.assertRaises(ApiError) as ctx_err:
                    await api.authed("GET", "/orders/open")
                self.assertEqual(ctx_err.exception.status, 429)
                self.assertEqual(seen, [])
            finally:
                api.close()

        asyncio.run(_run())

    def test_cancel_timeout_retry_create_timeout_and_worker_before_send(self) -> None:
        import time
        import predict_client as pc
        from predict_client import ApiError, OrderNotSent, PredictApi

        class _FakeResp:
            def __init__(self, text: str, status_code: int = 200):
                self.text = text
                self.status_code = status_code
                self.headers: dict[str, str] = {}

        class _FakeSess:
            def __init__(self, outcomes: list[Any]):
                self.outcomes = outcomes
                self.calls: list[tuple[str, str, Any]] = []

            def request(self, method: str, url: str, **kwargs: Any) -> Any:
                self.calls.append((method, url, kwargs.get("timeout")))
                item = self.outcomes.pop(0)
                if isinstance(item, Exception):
                    raise item
                return item

            def close(self) -> None:
                pass

        # 1) remove_orders: (0.35, 0.45) timeout + 1x automatic retry after session reset on ReadTimeout!
        async def _run() -> None:
            api = PredictApi("https://api.predict.fun/v1", api_key="k")
            api.jwt = "valid.jwt.tok"
            api.jwt_exp = int(time.time()) + 3600
            try:
                outcomes_rm: list[Any] = [
                    TimeoutError("HTTPSConnectionPool: Read timed out. (read timeout=0.45)"),
                    _FakeResp('{"success":true,"data":{"removed":["oid-9"],"noop":[]}}'),
                ]
                sess_rm = _FakeSess(outcomes_rm)
                resets_rm = 0

                def _get_rm() -> Any:
                    return sess_rm

                def _rst_rm() -> Any:
                    nonlocal resets_rm
                    resets_rm += 1
                    return sess_rm

                api._get_session = _get_rm  # type: ignore[method-assign]
                api._reset_session = _rst_rm  # type: ignore[method-assign]
                ans = await api.remove_orders(["oid-9"])
                self.assertEqual(ans["removed"], ["oid-9"])
                self.assertEqual(resets_rm, 1)
                self.assertEqual(len(sess_rm.calls), 2)
                self.assertEqual(sess_rm.calls[0][2], (0.35, 0.45))
                self.assertEqual(sess_rm.calls[1][2], (0.35, 0.45))

                # 2) create_order: (0.40, 1.0) timeout and MUST NOT retry on TimeoutError!
                outcomes_cr: list[Any] = [
                    TimeoutError("HTTPSConnectionPool: Read timed out. (read timeout=1.0)"),
                    _FakeResp('{"success":true,"data":{"orderId":"should-not-run"}}'),
                ]
                sess_cr = _FakeSess(outcomes_cr)
                resets_cr = 0
                api._get_session = lambda: sess_cr  # type: ignore[method-assign]

                def _rst_cr() -> Any:
                    nonlocal resets_cr
                    resets_cr += 1
                    return sess_cr

                api._reset_session = _rst_cr  # type: ignore[method-assign]
                with self.assertRaises(ApiError):
                    await api.create_order({"data": {}})
                self.assertEqual(len(sess_cr.calls), 1)
                self.assertEqual(sess_cr.calls[0][2], (0.40, 1.0))
                self.assertEqual(resets_cr, 1)

                # 3) Worker-thread before_send recheck: passes in _do() (call 1), aborts in _http_sync (call 2) -> 0 bytes sent!
                sess_bs = _FakeSess([_FakeResp('{"success":true,"data":{"orderId":"bad"}}')])
                resets_bs = 0
                api._get_session = lambda: sess_bs  # type: ignore[method-assign]

                def _rst_bs() -> Any:
                    nonlocal resets_bs
                    resets_bs += 1
                    return sess_bs

                api._reset_session = _rst_bs  # type: ignore[method-assign]
                checks = 0

                def _flaky_before_send() -> str:
                    nonlocal checks
                    checks += 1
                    return "" if checks == 1 else "工作线程发包前已暂停"

                with self.assertRaises(OrderNotSent) as ctx_ns:
                    await api.create_order({"data": {}}, before_send=_flaky_before_send)
                self.assertIn("工作线程发包前已暂停", str(ctx_ns.exception))
                self.assertEqual(checks, 2)
                self.assertEqual(len(sess_bs.calls), 0)
                self.assertEqual(resets_bs, 0)
            finally:
                api.close()

        asyncio.run(_run())

    def test_quiet_tail_wal_checkpoint_and_autocheckpoint_cap(self) -> None:
        async def _run() -> None:
            with tempfile.TemporaryDirectory() as td:
                cfg = _make_cfg(Path(td), {"MARKETS": "BTC-15M"})
                bot = V5ELiveBot(cfg)
                bot.mode = "paper"
                try:
                    # 1) Safety-net wal_autocheckpoint raised to 10000
                    row = bot.ledger.conn.execute("PRAGMA wal_autocheckpoint").fetchone()
                    assert row is not None
                    self.assertEqual(int(row[0]), 10000)

                    # 2) checkpoint_wal() skips inside active batch and succeeds outside batch
                    t0 = 1_700_000_500_000
                    spec = ALL_SPECS["BTC-15M"]
                    st_ms, en_ms = spec.current_window(t0)
                    slug = spec.slug_of(st_ms)
                    bot.ledger.upsert_market(slug, "m-btc", "BTC-15M", "BTC", "15m", st_ms, en_ms, 60_000.0, True, t0)
                    with bot.ledger.batch():
                        self.assertIsNone(bot.ledger.checkpoint_wal(min_wal_bytes=0))
                    cp = bot.ledger.checkpoint_wal(min_wal_bytes=0)
                    self.assertIsNotNone(cp)
                    assert cp is not None
                    self.assertEqual(len(cp), 3)

                    # 3) _maintain_live_infra() checkpoints ONLY in quiet tail (<295s left) with 0 active orders
                    cp_calls = 0
                    orig_cp = bot.ledger.checkpoint_wal

                    def _spy_cp(*, min_wal_bytes: int = 262_144) -> tuple[int, int, int] | None:
                        nonlocal cp_calls
                        cp_calls += 1
                        return orig_cp(min_wal_bytes=0)

                    bot.ledger.checkpoint_wal = _spy_cp  # type: ignore[method-assign]
                    ws = WindowState(spec=spec, start_ms=st_ms, end_ms=en_ms, slug=slug)
                    bot.windows["BTC-15M"] = ws

                    # (a) Active trading period (600s left) -> MUST NOT checkpoint
                    bot.now_ms = lambda: en_ms - 600_000  # type: ignore[method-assign]
                    await bot._maintain_live_infra()
                    self.assertEqual(cp_calls, 0)

                    # (b) Quiet tail (60s left < 115s) BUT active order open -> MUST NOT checkpoint
                    oh = "0x" + "9" * 64
                    bot.ledger.record_order_prepared(
                        order_hash=oh, salt=909, mode="paper", strategy=STRATEGY_ID,
                        slug=slug, market_id="m-btc", spec_key="BTC-15M", asset="BTC", tf="15m",
                        start_ms=st_ms, side="up", price=0.60, shares=2.5, notional_u=1.50,
                        created_ms=en_ms - 400_000, expiry_ms=en_ms + 60_000, model_p_at_place=0.68,
                        edge_at_place_c=8.0, placed_bid=0.60, placed_ask=0.62, ctx_place_json="{}",
                    )
                    bot.now_ms = lambda: en_ms - 60_000  # type: ignore[method-assign]
                    await bot._maintain_live_infra()
                    self.assertEqual(cp_calls, 0)

                    # (c) Quiet tail (60s left) AND 0 active orders -> MUST checkpoint once!
                    bot.ledger.update_order(oh, status="cancelled", cancelled_ms=en_ms - 70_000, now_ms=en_ms - 70_000)
                    await bot._maintain_live_infra()
                    self.assertEqual(cp_calls, 1)

                    # (d) Immediate repeat within 60s -> throttled (no repeated fsync)
                    await bot._maintain_live_infra()
                    self.assertEqual(cp_calls, 1)
                finally:
                    bot.close()

        asyncio.run(_run())

    def test_stage2_multiscale_vol_24h_and_jump_floor(self) -> None:
        from pricing_v5e import compute_multiscale_vol, compute_sigma_har

        now_ms = 1_700_000_000_000
        # Build 250 calm 1m candles (~0.35 ann vol) + 100 calm 15m candles (24h anchor ~0.35)
        c1: list[list[float | int]] = []
        px = 50_000.0
        for i in range(250):
            t_open = now_ms - (250 - i) * 60_000
            step = 0.0005 if (i % 2 == 0) else -0.0005
            px *= math.exp(step)
            c1.append([t_open, px, px, px, px, 10.0, t_open + 59_999])
        c15: list[list[float | int]] = []
        px15 = 50_000.0
        for i in range(100):
            t_open = now_ms - (100 - i) * 900_000
            step = 0.0020 if (i % 2 == 0) else -0.0020
            px15 *= math.exp(step)
            c15.append([t_open, px15, px15, px15, px15, 100.0, t_open + 899_999])

        vm_calm = compute_multiscale_vol(c1, now_ms=now_ms, candles_15m=c15)
        self.assertIsNotNone(vm_calm)
        assert vm_calm is not None
        self.assertGreater(vm_calm.sigma_24h, 0.30)
        har_calm = compute_sigma_har(vm_calm)
        assert har_calm is not None
        # In calm regime, 0.65 * sigma_5m does NOT inflate har_calm
        self.assertGreater(har_calm, 0.65 * vm_calm.sigma_5m)

        # Now inject a sudden 5m volatility spike (5x bigger moves in last 5 bars) -> Jump Floor MUST lift sigma_har!
        c1_spike = [list(row) for row in c1]
        px_s = float(c1_spike[-6][4])
        for j in range(-5, 0):
            px_s *= math.exp(0.0040 if (j % 2 == 0) else -0.0040)
            c1_spike[j][4] = px_s
        vm_spike = compute_multiscale_vol(c1_spike, now_ms=now_ms, candles_15m=c15)
        assert vm_spike is not None
        har_spike = compute_sigma_har(vm_spike)
        assert har_spike is not None
        self.assertAlmostEqual(har_spike, 0.65 * vm_spike.sigma_5m, places=6)
        self.assertGreater(har_spike, har_calm * 2.0)

    def test_stage2_entry_max_edge_and_book_obi_guards(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            cfg = _make_cfg(Path(td), {"MARKETS": "BTC-15M", "REQUIRE_TOP_IMPROVE": "true"})
            now_ms = 1_700_000_300_000
            ctx = _make_ctx(now_ms=now_ms, spot_mid=50_050.0, up_bid=0.60, up_ask=0.62)

            # 1) Model-vs-BookMid hard-disagree guard (>5.0c) MUST be rejected
            it_hi, note_hi = evaluate_v5e_entry(
                cfg, ctx, now_ms,
                market_fill_count=0, market_risk_usd=0.0, slot_risk_usd=0.0,
                unsettled_risk_usd=0.0, cum_realized_pnl=0.0, p_up=0.72,  # Model-Mid = 11c > 5.0c
            )
            self.assertIsNone(it_hi)
            self.assertIn("模型超盘口中价", note_hi)

            # 2) Adverse Predict.fun top-3 book OBI (<-0.15) MUST be rejected
            bk_adv = OrderBook("m1", ((0.60, 20.0), (0.59, 10.0)), ((0.62, 120.0), (0.63, 80.0)), now_ms, "ws")
            st_adv = L1PullState()
            st_adv.update(bk_adv, now_ms)
            ctx_adv = _make_ctx(now_ms=now_ms, spot_mid=50_050.0, up_bid=0.60, up_ask=0.62, l1_state=st_adv)
            ctx_adv = MarketContext(**{**ctx_adv.__dict__, "book": bk_adv})
            it_obi, note_obi = evaluate_v5e_entry(
                cfg, ctx_adv, now_ms,
                market_fill_count=0, market_risk_usd=0.0, slot_risk_usd=0.0,
                unsettled_risk_usd=0.0, cum_realized_pnl=0.0, p_up=0.635,  # Mod-Mid=2.5c <= 3.5c
            )
            self.assertIsNone(it_obi)
            self.assertIn("本盘口卖压逆向", note_obi)

    def test_stage2_book_shield_l1_pull_and_perp_fast_channel(self) -> None:
        now_ms = 1_700_000_300_000
        # 1) Solo tiny order (peak=4 shares < 20) pulled by 50% -> MUST NOT self-trigger book_shield
        st_solo = L1PullState()
        st_solo.update(OrderBook("m1", ((0.61, 4.0),), ((0.62, 50.0),), now_ms - 300, "ws"), now_ms - 300)
        bk_solo = OrderBook("m1", ((0.61, 2.0),), ((0.62, 50.0),), now_ms, "ws")
        st_solo.update(bk_solo, now_ms)
        ctx_solo = _make_ctx(now_ms=now_ms, spot_mid=50_050.0, up_bid=0.61, up_ask=0.62, xex_lead_bps=0.2, l1_state=st_solo)
        ctx_solo = MarketContext(**{**ctx_solo.__dict__, "book": bk_solo})
        order_base = {
            "slug": ctx_solo.slug, "side": "up", "price": 0.61, "shares": 2.5,
            "created_ms": now_ms - 2_000, "model_p_at_place": 0.66,
            "ctx_place_json": json.dumps({"p_spot": 0.66, "spot_mid": 50_050.0}),
        }
        self.assertIsNone(evaluate_v5e_cancel(order_base, ctx_solo, now_ms, 0.66, is_book_event=True))

        # 2a) Moderate retail trade (peak=100, pull=40% < 70%) or small book (peak=30 < 50, pull=80%) -> MUST NOT false-cancel!
        st_mod = L1PullState()
        st_mod.update(OrderBook("m1", ((0.61, 100.0),), ((0.62, 50.0),), now_ms - 300, "ws"), now_ms - 300)
        bk_mod = OrderBook("m1", ((0.61, 60.0),), ((0.62, 50.0),), now_ms, "ws")
        st_mod.update(bk_mod, now_ms)
        ctx_mod = MarketContext(**{**ctx_solo.__dict__, "book": bk_mod, "l1_state": st_mod})
        self.assertIsNone(evaluate_v5e_cancel(order_base, ctx_mod, now_ms, 0.66, is_book_event=True))

        st_sm = L1PullState()
        st_sm.update(OrderBook("m1", ((0.61, 30.0),), ((0.62, 50.0),), now_ms - 300, "ws"), now_ms - 300)
        bk_sm = OrderBook("m1", ((0.61, 5.0),), ((0.62, 50.0),), now_ms, "ws")
        st_sm.update(bk_sm, now_ms)
        ctx_sm = MarketContext(**{**ctx_solo.__dict__, "book": bk_sm, "l1_state": st_sm})
        self.assertIsNone(evaluate_v5e_cancel(order_base, ctx_sm, now_ms, 0.66, is_book_event=True))

        # 2b) True companion whale collapse (peak=100 >= 50, pull=75% >= 70%) at our level (0.61) -> MUST fire book_shield immediately!
        st_wh = L1PullState()
        st_wh.update(OrderBook("m1", ((0.61, 100.0),), ((0.62, 50.0),), now_ms - 300, "ws"), now_ms - 300)
        bk_wh = OrderBook("m1", ((0.61, 25.0),), ((0.62, 50.0),), now_ms, "ws")
        st_wh.update(bk_wh, now_ms)
        ctx_wh = MarketContext(**{**ctx_solo.__dict__, "book": bk_wh, "l1_state": st_wh})
        sig_wh = evaluate_v5e_cancel(order_base, ctx_wh, now_ms, 0.66, is_book_event=True)
        self.assertIsNotNone(sig_wh)
        assert sig_wh is not None
        self.assertEqual(sig_wh.source, "book_shield")

        # 3) Whale pull happens STRICTLY ABOVE our price (0.62 > 0.61) -> still cushioned, MUST NOT false-fire book_shield
        st_hi = L1PullState()
        st_hi.update(OrderBook("m1", ((0.62, 100.0),), ((0.63, 50.0),), now_ms - 300, "ws"), now_ms - 300)
        bk_hi = OrderBook("m1", ((0.62, 15.0),), ((0.63, 50.0),), now_ms, "ws")
        st_hi.update(bk_hi, now_ms)
        ctx_hi = MarketContext(**{**ctx_solo.__dict__, "book": bk_hi, "l1_state": st_hi})
        # Use p_up=0.63 (below 62+1.8c chase_top threshold) so this assertion isolates book_shield!
        self.assertIsNone(evaluate_v5e_cancel(order_base, ctx_hi, now_ms, 0.63, is_book_event=False))

        # 4) perp_shield anti-ping-pong hysteresis: tiny -0.6bp flicker does NOT false-cancel, true -1.6bp shock fires!
        ctx_pf_noise = _make_ctx(
            now_ms=now_ms, spot_mid=50_050.0, up_bid=0.61, up_ask=0.62,
            perp_obi_5=-0.65, perp_lead_bps=-0.6, perp_ofi_5s=+0.15,
        )
        self.assertIsNone(evaluate_v5e_cancel(order_base, ctx_pf_noise, now_ms, 0.66, is_book_event=False))
        ctx_pf_shock = _make_ctx(
            now_ms=now_ms, spot_mid=50_050.0, up_bid=0.61, up_ask=0.62,
            perp_obi_5=-0.70, perp_lead_bps=-1.6, perp_ofi_5s=+0.15,
        )
        sig_pf = evaluate_v5e_cancel(order_base, ctx_pf_shock, now_ms, 0.66, is_book_event=False)
        self.assertIsNotNone(sig_pf)
        assert sig_pf is not None
        self.assertEqual(sig_pf.source, "perp_shield")

    def test_stage2_legacy_db_migration_and_markout_120s_backfill(self) -> None:
        from console import _read_history_ro

        with tempfile.TemporaryDirectory() as td:
            data_dir = Path(td)
            db_path = data_dir / "ledger.sqlite3"
            # Initialize full real schema, then remove `markout_120s_c` to simulate an authentic pre-Stage-2 DB
            lg0 = Ledger(data_dir)
            lg0.close()
            con = sqlite3.connect(str(db_path))
            con.execute("ALTER TABLE fills DROP COLUMN markout_120s_c")
            con.commit()
            con.close()

            # Read-only console helper MUST safely read legacy DB before migration
            hist_pre = _read_history_ro(db_path, "live", data_dir / "bot.log")
            self.assertEqual(hist_pre["fills"], [])

            # Re-opening Ledger MUST auto-migrate `markout_120s_c` without error
            lg = Ledger(data_dir)
            try:
                cols = {str(r[1]) for r in lg.conn.execute("PRAGMA table_info(fills)").fetchall()}
                self.assertIn("markout_120s_c", cols)
                fid = lg.record_fill(
                    order_hash="0x" + "f" * 64, order_id="oid-120", mode="live", strategy=STRATEGY_ID,
                    slug="btc-updown-15m-1700000100", spec_key="BTC-15M", asset="BTC", tf="15m",
                    side="up", fill_ms=1_700_000_200_000, shares=2.5, price=0.61,
                    source="predict_api:FILLED", place_rtt_ms=25, fill_book_mid=0.615, ctx_json="{}",
                )
                lg.update_markout(fid, 5, 1.0)
                lg.update_markout(fid, 30, 1.5)
                lg.update_markout(fid, 120, 2.2)
                row = lg.conn.execute("SELECT markout_5s_c, markout_30s_c, markout_120s_c FROM fills WHERE fill_id=?", (fid,)).fetchone()
                self.assertEqual((row["markout_5s_c"], row["markout_30s_c"], row["markout_120s_c"]), (1.0, 1.5, 2.2))
            finally:
                lg.close()

    def test_console_dynamic_markets_card_and_toggle_cancels_disabled_orders(self) -> None:
        async def _run() -> None:
            with tempfile.TemporaryDirectory() as td:
                cfg = _make_cfg(Path(td), {"MODE": "paper", "MARKETS": "BTC-15M,ETH-15M", "REQUIRE_TOP_IMPROVE": "true"})
                bot = V5ELiveBot(cfg)
                try:
                    now_ms = 1_700_000_500_000
                    st_ms, en_ms = ALL_SPECS["BTC-15M"].current_window(now_ms)
                    for key in ("BTC-15M", "ETH-15M"):
                        sp = ALL_SPECS[key]
                        sl = sp.slug_of(st_ms)
                        ws = WindowState(spec=sp, start_ms=st_ms, end_ms=en_ms, slug=sl)
                        ws.meta = MarketMeta(
                            market_id=f"mid-{key}", slug=sl, condition_id="0x" + "1" * 64, question=key,
                            status="OPEN", trading_status="OPEN", fee_bps=200, neg_risk=False,
                            yield_bearing=False, up_token="1", down_token="2", up_index_set=1,
                            down_index_set=2, up_is_first=True, start_price=100.0, resolved_outcome=None,
                            fetched_ms=now_ms,
                        )
                        bot.windows[key] = ws
                        bot.ledger.upsert_market(sl, f"mid-{key}", key, sp.asset, "15m", st_ms, en_ms, 100.0, True, now_ms)
                        bot.ledger.record_order_prepared(
                            order_hash="0x" + key[0].lower() * 64, salt=1, mode="paper", strategy=STRATEGY_ID,
                            slug=sl, market_id=f"mid-{key}", spec_key=key, asset=sp.asset, tf="15m",
                            start_ms=st_ms, side="up", price=0.61, shares=2.5, notional_u=1.525,
                            created_ms=now_ms - 1_000, expiry_ms=en_ms + 60_000, model_p_at_place=0.65,
                            edge_at_place_c=4.0, placed_bid=0.60, placed_ask=0.62, ctx_place_json="{}",
                        )
                        bot.ledger.update_order("0x" + key[0].lower() * 64, status="open", now_ms=now_ms - 900)
                    bot.refresh_console_snapshot()
                    snap0 = bot.get_console_snapshot()
                    self.assertEqual(snap0["available_markets"], ["BTC-15M", "ETH-15M", "BNB-15M"])
                    self.assertEqual(snap0["active_markets"], ["BTC-15M", "ETH-15M"])
                    self.assertTrue(snap0["require_top_improve"])

                    # 1) Reject 5m market and empty market list fail-closed
                    r_bad = await bot.console_action({"action": "set_markets", "markets": ["BTC-5M"]})
                    self.assertFalse(r_bad["ok"])
                    r_empty = await bot.console_action({"action": "set_markets", "markets": []})
                    self.assertFalse(r_empty["ok"])

                    # 2) Dynamically disable ETH-15M & toggle require_top_improve=False
                    r_ok = await bot.console_action({"action": "set_markets", "markets": ["BTC-15M"], "require_top_improve": False})
                    self.assertTrue(r_ok["ok"], r_ok)
                    self.assertEqual(bot.cfg.markets, ("BTC-15M",))
                    self.assertEqual([s.key for s in bot.specs], ["BTC-15M"])
                    self.assertFalse(bot.cfg.require_top_improve)
                    self.assertNotIn("ETH-15M", bot.windows)
                    # ETH-15M active order MUST be auto-cancelled, while BTC-15M active order stays open!
                    eth_ord = bot.ledger.get_order("0x" + "e" * 64)
                    btc_ord = bot.ledger.get_order("0x" + "b" * 64)
                    assert eth_ord is not None and btc_ord is not None
                    self.assertEqual(eth_ord["status"], "cancelled")
                    self.assertEqual(eth_ord["cancel_source"], "ops")
                    self.assertEqual(btc_ord["status"], "open")
                    snap1 = bot.get_console_snapshot()
                    self.assertEqual(snap1["active_markets"], ["BTC-15M"])
                    self.assertFalse(snap1["require_top_improve"])

                    # 3) HTML page includes the new dynamic market card container
                    srv = WebConsoleServer(bot, None)
                    st, _, html_b = srv.dispatch("GET", "/", {}, b"")
                    self.assertEqual(st, 200)
                    html_txt = html_b.decode("utf-8")
                    self.assertIn('id="mktCards"', html_txt)
                    self.assertIn('id="btnToggleImprove"', html_txt)
                    self.assertIn('id="lossCards"', html_txt)
                    self.assertIn('id="customLossInput"', html_txt)
                    self.assertIn('id="btnApplyLoss"', html_txt)
                    self.assertIn('id="btnResetEnvLoss"', html_txt)
                finally:
                    bot.close()

        asyncio.run(_run())

    def test_console_dynamic_loss_limit_card_bounds_and_stop_loss_guard(self) -> None:
        async def _run() -> None:
            with tempfile.TemporaryDirectory() as td:
                cfg = _make_cfg(Path(td), {"MODE": "paper", "MAX_TOTAL_LOSS_USD": "50"})
                bot = V5ELiveBot(cfg)
                try:
                    bot.refresh_console_snapshot()
                    snap0 = bot.get_console_snapshot()
                    self.assertAlmostEqual(snap0["risk"]["max_total_loss_usd"], 50.0)
                    self.assertAlmostEqual(snap0["risk"]["env_max_total_loss_usd"], 50.0)

                    # 1) Invalid inputs fail closed (out of range, bool, NaN/inf, non-numeric, missing)
                    for bad_payload in (
                        {"action": "set_max_loss"},
                        {"action": "set_max_loss", "max_total_loss_usd": True},
                        {"action": "set_max_loss", "max_total_loss_usd": 4.99},
                        {"action": "set_max_loss", "max_total_loss_usd": 10000.01},
                        {"action": "set_max_loss", "max_total_loss_usd": "abc"},
                        {"action": "set_max_loss", "max_total_loss_usd": float("nan")},
                        {"action": "set_max_loss", "max_total_loss_usd": float("inf")},
                    ):
                        res_bad = await bot.console_action(bad_payload)
                        self.assertFalse(res_bad["ok"], f"should reject {bad_payload}")
                    self.assertAlmostEqual(bot.cfg.max_total_loss_usd, 50.0)

                    # 2) Valid preset & custom decimal updates take effect immediately and update snapshot
                    r_preset = await bot.console_action({"action": "set_max_loss", "max_total_loss_usd": 200})
                    self.assertTrue(r_preset["ok"], r_preset)
                    self.assertAlmostEqual(bot.cfg.max_total_loss_usd, 200.0)
                    self.assertAlmostEqual(bot.get_console_snapshot()["risk"]["max_total_loss_usd"], 200.0)
                    self.assertAlmostEqual(bot.get_console_snapshot()["risk"]["env_max_total_loss_usd"], 50.0)

                    r_custom = await bot.console_action({"action": "set_max_loss", "max_total_loss_usd": "75.5"})
                    self.assertTrue(r_custom["ok"], r_custom)
                    self.assertAlmostEqual(bot.cfg.max_total_loss_usd, 75.5)

                    # 3) Lowering below or equal to already-realized loss is rejected safely (never self-bricks!)
                    now_ms = 1_700_000_500_000
                    st_ms, en_ms = ALL_SPECS["BTC-15M"].current_window(now_ms)
                    slug = ALL_SPECS["BTC-15M"].slug_of(st_ms)
                    bot.ledger.upsert_market(slug, "m1", "BTC-15M", "BTC", "15m", st_ms, en_ms, 50_000.0, True, now_ms)
                    oh = "0x" + "77" * 32
                    bot.ledger.record_order_prepared(
                        order_hash=oh, salt=1, mode="paper", strategy=STRATEGY_ID,
                        slug=slug, market_id="m1", spec_key="BTC-15M", asset="BTC", tf="15m",
                        start_ms=st_ms, side="up", price=0.60, shares=50.0, notional_u=30.0,
                        created_ms=now_ms - 5000, expiry_ms=en_ms + 60_000, model_p_at_place=0.63,
                        edge_at_place_c=3.0, placed_bid=0.60, placed_ask=0.62, ctx_place_json="{}",
                    )
                    bot.ledger.record_fill(
                        order_hash=oh, order_id="p-1", mode="paper", strategy=STRATEGY_ID,
                        slug=slug, spec_key="BTC-15M", asset="BTC", tf="15m", side="up",
                        fill_ms=now_ms - 4000, shares=50.0, price=0.60, source="paper",
                        place_rtt_ms=0, fill_book_mid=0.60, ctx_json="{}",
                    )
                    bot.ledger.settle_market(slug, "down", 49_900.0, official=True, now_ms=now_ms)  # realized PnL = -$30.00
                    self.assertAlmostEqual(bot.ledger.cumulative_realized_pnl("paper"), -30.0, places=2)

                    r_too_low = await bot.console_action({"action": "set_max_loss", "max_total_loss_usd": 30.0})
                    self.assertFalse(r_too_low["ok"])
                    self.assertFalse(bot.stop_loss_tripped)
                    self.assertAlmostEqual(bot.cfg.max_total_loss_usd, 75.5)

                    r_ok_above = await bot.console_action({"action": "set_max_loss", "max_total_loss_usd": 35.0})
                    self.assertTrue(r_ok_above["ok"], r_ok_above)
                    self.assertAlmostEqual(bot.cfg.max_total_loss_usd, 35.0)

                    # 4) Once hard stop-loss is tripped, console CANNOT raise limit to bypass lock!
                    bot.stop_loss_tripped = True
                    r_locked = await bot.console_action({"action": "set_max_loss", "max_total_loss_usd": 500.0})
                    self.assertFalse(r_locked["ok"])
                    self.assertAlmostEqual(bot.cfg.max_total_loss_usd, 35.0)
                finally:
                    bot.close()

        asyncio.run(_run())

    def test_hedged_cancel_race_reconcile_and_fast_retry_backoff(self) -> None:
        import threading
        import time
        from predict_client import ApiError, PredictApi

        class _FakeResp:
            def __init__(self, text: str, status_code: int = 200):
                self.text = text
                self.status_code = status_code
                self.headers: dict[str, str] = {}

        async def _run() -> None:
            api = PredictApi("https://api.predict.fun/v1", api_key="k")
            api.jwt = "valid.jwt.tok"
            api.jwt_exp = int(time.time()) + 3600
            api.CANCEL_HEDGE_DELAY_S = 0.04
            try:
                # (a) Primary fast (< hedge delay): only 1 request fired, hedge never spawned!
                fast_n = 0

                class _FastSess:
                    def request(self, *_a: Any, **_kw: Any) -> Any:
                        nonlocal fast_n
                        fast_n += 1
                        return _FakeResp('{"success":true,"data":{"removed":["oid-fast"],"noop":[]}}')

                api._get_session = lambda: _FastSess()  # type: ignore[method-assign]
                api._reset_session = lambda: _FastSess()  # type: ignore[method-assign]
                r_fast = await api.remove_orders(["oid-fast"])
                self.assertEqual(r_fast["removed"], ["oid-fast"])
                self.assertEqual(fast_n, 1)

                # (b) Primary stalls & later times out, hedge wins fast -> returns in ~55ms,
                #     AND losing primary resets dead socket without sending a wasted 3rd request!
                lock = threading.Lock()
                started: list[int] = []
                resets = 0
                primary_done = threading.Event()

                class _StallThenWinSess:
                    def request(self, *_a: Any, **_kw: Any) -> Any:
                        with lock:
                            idx = len(started)
                            started.append(idx)
                        if idx == 0:
                            time.sleep(0.22)
                            primary_done.set()
                            raise TimeoutError("Read timed out")
                        time.sleep(0.01)
                        return _FakeResp('{"success":true,"data":{"removed":["oid-stall"],"noop":[]}}')

                def _rst_stall() -> Any:
                    nonlocal resets
                    with lock:
                        resets += 1
                    return _StallThenWinSess()

                api._get_session = lambda: _StallThenWinSess()  # type: ignore[method-assign]
                api._reset_session = _rst_stall  # type: ignore[method-assign]
                t0 = time.perf_counter()
                r_stall = await api.remove_orders(["oid-stall"])
                dt = time.perf_counter() - t0
                self.assertEqual(r_stall["removed"], ["oid-stall"])
                self.assertLess(dt, 0.16)  # Hedge rescued well before primary's 220ms stall!
                self.assertTrue(primary_done.wait(timeout=1.0))
                await asyncio.sleep(0.03)
                # Primary reset its dead socket, and before_send aborted retry -> strictly 2 requests total!
                self.assertEqual(resets, 1)
                self.assertEqual(len(started), 2)

                # (c) Primary genuinely slow (70ms), hedge slower (200ms) -> primary NOT killed, wins cleanly!
                slow_lock = threading.Lock()
                slow_seq = 0
                hedge_finished = threading.Event()

                class _SlowPrimaryWinsSess:
                    def request(self, *_a: Any, **_kw: Any) -> Any:
                        nonlocal slow_seq
                        with slow_lock:
                            my = slow_seq
                            slow_seq += 1
                        if my == 0:
                            time.sleep(0.07)
                            return _FakeResp('{"success":true,"data":{"removed":["oid-primary"],"noop":[]}}')
                        time.sleep(0.18)
                        hedge_finished.set()
                        return _FakeResp('{"success":true,"data":{"removed":[],"noop":["oid-primary"]}}')

                api._get_session = lambda: _SlowPrimaryWinsSess()  # type: ignore[method-assign]
                api._reset_session = lambda: _SlowPrimaryWinsSess()  # type: ignore[method-assign]
                r_slow = await api.remove_orders(["oid-primary"])
                self.assertEqual(r_slow["removed"], ["oid-primary"])
                self.assertEqual(r_slow["noop"], [])
                self.assertTrue(hedge_finished.wait(timeout=1.0))

                # (d) Definite 400 error on primary -> raises immediately WITHOUT launching hedge!
                err_calls = 0

                class _Err400Sess:
                    def request(self, *_a: Any, **_kw: Any) -> Any:
                        nonlocal err_calls
                        err_calls += 1
                        return _FakeResp('{"success":false,"message":"bad request"}', status_code=400)

                api._get_session = lambda: _Err400Sess()  # type: ignore[method-assign]
                api._reset_session = lambda: _Err400Sess()  # type: ignore[method-assign]
                with self.assertRaises(ApiError) as ctx_400:
                    await api.remove_orders(["oid-400"])
                self.assertEqual(ctx_400.exception.status, 400)
                self.assertEqual(err_calls, 1)

                # (e) Fast transient HTTP 502 on primary -> immediately launches 2nd lane and succeeds!
                flaky_n = 0

                class _Flaky502Sess:
                    def request(self, *_a: Any, **_kw: Any) -> Any:
                        nonlocal flaky_n
                        flaky_n += 1
                        if flaky_n == 1:
                            return _FakeResp("bad gateway", status_code=502)
                        return _FakeResp('{"success":true,"data":{"removed":["oid-502"],"noop":[]}}')

                api._get_session = lambda: _Flaky502Sess()  # type: ignore[method-assign]
                api._reset_session = lambda: _Flaky502Sess()  # type: ignore[method-assign]
                r_502 = await api.remove_orders(["oid-502"])
                self.assertEqual(r_502["removed"], ["oid-502"])
                self.assertEqual(flaky_n, 2)
            finally:
                api.close()

            # (f) Bot-level: 25ms fast retry (first 3 fails) -> 150ms backoff (4th+ fail), cleared on success!
            #     AND create_order timeout immediately reconciles via 0.45s get_order_by_hash even when unarmed!
            with tempfile.TemporaryDirectory() as td:
                cfg = _make_cfg(Path(td), {"MARKETS": "BTC-15M"})
                bot = V5ELiveBot(cfg)
                bot.mode = "live"
                bot.api.jwt = "valid.jwt.tok"
                try:
                    t_now = 1_700_000_500_000
                    bot.now_ms = lambda: t_now  # type: ignore[method-assign]
                    spec = ALL_SPECS["BTC-15M"]
                    st_ms, en_ms = spec.current_window(t_now)
                    slug = spec.slug_of(st_ms)
                    ws = WindowState(spec=spec, start_ms=st_ms, end_ms=en_ms, slug=slug)
                    ws.meta = MarketMeta(
                        market_id="m-btc", slug=slug, condition_id="0x1", question="q",
                        status="OPEN", trading_status="OPEN", fee_bps=200, neg_risk=False,
                        yield_bearing=False, up_token="1", down_token="2", up_index_set=1,
                        down_index_set=2, up_is_first=True, start_price=60_000.0,
                        resolved_outcome=None, fetched_ms=t_now,
                    )
                    bot.windows["BTC-15M"] = ws
                    bot.ledger.upsert_market(slug, "m-btc", "BTC-15M", "BTC", "15m", st_ms, en_ms, 60_000.0, True, t_now)

                    # Fast retry backoff schedule: 25ms x3, then 150ms!
                    oh_r = "0x" + "7" * 64
                    bot.ledger.record_order_prepared(
                        order_hash=oh_r, salt=77, mode="live", strategy=STRATEGY_ID, slug=slug,
                        market_id="m-btc", spec_key="BTC-15M", asset="BTC", tf="15m", start_ms=st_ms,
                        side="up", price=0.60, shares=2.5, notional_u=1.50, created_ms=t_now,
                        expiry_ms=en_ms + 60_000, model_p_at_place=0.65, edge_at_place_c=5.0,
                        placed_bid=0.60, placed_ask=0.62, ctx_place_json="{}",
                    )
                    bot.ledger.update_order(oh_r, order_id="oid-retry", status="cancelling", cancel_sent_ms=t_now, now_ms=t_now)
                    self.assertEqual(bot._schedule_cancel_retry(oh_r, "BTC-15M"), 25)
                    self.assertEqual(bot._schedule_cancel_retry(oh_r, "BTC-15M"), 25)
                    self.assertEqual(bot._schedule_cancel_retry(oh_r, "BTC-15M"), 25)
                    self.assertEqual(bot._schedule_cancel_retry(oh_r, "BTC-15M"), 150)

                    # Before 150ms backoff expires -> step_keys does NOT fire retry; at +150ms -> fires!
                    retry_seen: list[list[str]] = []

                    async def _spy_retry(ids: list[str]) -> dict[str, list[str]]:
                        retry_seen.append(list(ids))
                        return {"removed": list(ids), "noop": []}

                    bot.api.remove_orders = _spy_retry  # type: ignore[method-assign]
                    t_now += 100
                    await bot.step_keys(["BTC-15M"], allow_place=False, wait_submits=True)
                    self.assertEqual(retry_seen, [])
                    t_now += 55
                    await bot.step_keys(["BTC-15M"], allow_place=False, wait_submits=True)
                    self.assertEqual(retry_seen, [["oid-retry"]])
                    self.assertNotIn(oh_r, bot._cancel_fail_counts)

                    # Unarmed create_order timeout -> immediate 0.45s get_order_by_hash promotes unknown -> open!
                    oh_to = "0x" + "8" * 64
                    bot.ledger.record_order_prepared(
                        order_hash=oh_to, salt=78, mode="live", strategy=STRATEGY_ID, slug=slug,
                        market_id="m-btc", spec_key="BTC-15M", asset="BTC", tf="15m", start_ms=st_ms,
                        side="up", price=0.60, shares=2.5, notional_u=1.50, created_ms=t_now,
                        expiry_ms=en_ms + 60_000, model_p_at_place=0.65, edge_at_place_c=5.0,
                        placed_bid=0.60, placed_ask=0.62, ctx_place_json="{}",
                    )
                    reconcile_kw: list[dict[str, Any]] = []

                    async def _to_create(_body: dict, **_kw: Any) -> dict[str, str]:
                        raise ApiError("网络错误: Read timed out", status=0)

                    async def _fast_get(_oh: str, **kw: Any) -> dict[str, Any]:
                        reconcile_kw.append(dict(kw))
                        return {"id": "oid-recovered", "hash": oh_to, "status": "OPEN", "amount": "2500000000000000000", "amountFilled": "0"}

                    bot.api.create_order = _to_create  # type: ignore[method-assign]
                    bot.api.get_order_by_hash = _fast_get  # type: ignore[method-assign]
                    intent_stub = type("I", (), {"side": "up", "edge_c": 5.0})()
                    meta_stub = {"price": 0.60, "shares": 2.5, "notional_usd": 1.50}
                    await bot._submit_live_order((oh_to, {}, meta_stub, intent_stub, ws, t_now))  # type: ignore[arg-type]
                    self.assertEqual(reconcile_kw, [{"priority": True, "timeout": 0.45, "connect_timeout": 0.35}])
                    row_rec = bot.ledger.get_order(oh_to)
                    assert row_rec is not None
                    self.assertEqual(row_rec["status"], "open")
                    self.assertEqual(row_rec["order_id"], "oid-recovered")
                finally:
                    bot.close()

        asyncio.run(_run())

    def test_model_led_quoting_chase_top_wallet_ws_and_bid2_toggle(self) -> None:
        from feeds import PredictOrderbookWS

        async def _run() -> None:
            with tempfile.TemporaryDirectory() as td:
                cfg_def = _make_cfg(Path(td), {"MARKETS": "BTC-15M"})
                cfg_b2 = _make_cfg(Path(td), {"MARKETS": "BTC-15M", "ALLOW_BID2_PREPOSITION": "true"})
                self.assertFalse(cfg_def.allow_bid2_preposition)
                self.assertTrue(cfg_b2.allow_bid2_preposition)
                now_ms = 1_700_000_300_000

                # 1) Model-led pricing (margin=1.5c):
                #    (a) 1c book 60/61c, p_up=0.630 (Mod-Mid=+2.5c<=5.0c) -> live proactively probes 61c!
                ctx_1c = _make_ctx(now_ms=now_ms, spot_mid=50_050.0, up_bid=0.60, up_ask=0.61, xex_lead_bps=0.2)
                it_probe, n_probe = evaluate_v5e_entry(
                    cfg_def, ctx_1c, now_ms,
                    market_fill_count=0, market_risk_usd=0.0, slot_risk_usd=0.0,
                    unsettled_risk_usd=0.0, cum_realized_pnl=0.0, p_up=0.630,
                    allow_cross_ask_probe=True,
                )
                self.assertIsNotNone(it_probe, n_probe)
                assert it_probe is not None
                self.assertAlmostEqual(it_probe.price, 0.61)

                #    (b) Wide book 60/66c (mid=63c), p_up=0.660 (Mod-Mid=+3.0c<=3.5c, edge=5.0c) -> PASSES at 61c (Bid1+1c)!
                ctx_wide = _make_ctx(now_ms=now_ms, spot_mid=50_050.0, up_bid=0.60, up_ask=0.66, xex_lead_bps=0.2)
                it_w, n_w = evaluate_v5e_entry(
                    cfg_def, ctx_wide, now_ms,
                    market_fill_count=0, market_risk_usd=0.0, slot_risk_usd=0.0,
                    unsettled_risk_usd=0.0, cum_realized_pnl=0.0, p_up=0.660,
                )
                self.assertIsNotNone(it_w, n_w)
                assert it_w is not None
                self.assertAlmostEqual(it_w.price, 0.61)
                self.assertAlmostEqual(it_w.edge_c, 5.0, places=4)

                #    (c) Hard-disagree 69/70c (mid=69.5c), p_up=0.750 (Mod-Mid=+5.5c > 5.0c) -> BLOCKED!
                ctx_hard = _make_ctx(now_ms=now_ms, spot_mid=50_050.0, up_bid=0.69, up_ask=0.70, xex_lead_bps=0.2)
                it_h, n_h = evaluate_v5e_entry(
                    cfg_def, ctx_hard, now_ms,
                    market_fill_count=0, market_risk_usd=0.0, slot_risk_usd=0.0,
                    unsettled_risk_usd=0.0, cum_realized_pnl=0.0, p_up=0.750,
                )
                self.assertIsNone(it_h)
                self.assertIn("模型超盘口中价", n_h)

                # 2) Bid2 pre-position toggle (default False vs True): 61/62c, p_up=0.613 -> px_model=60c (Bid1-1c, margin=0.8c)
                ctx_b2 = _make_ctx(now_ms=now_ms, spot_mid=50_050.0, up_bid=0.61, up_ask=0.62, xex_lead_bps=0.2)
                it_b2_off, _ = evaluate_v5e_entry(
                    cfg_def, ctx_b2, now_ms,
                    market_fill_count=0, market_risk_usd=0.0, slot_risk_usd=0.0,
                    unsettled_risk_usd=0.0, cum_realized_pnl=0.0, p_up=0.613,
                )
                self.assertIsNone(it_b2_off)
                it_b2_on, n_b2_on = evaluate_v5e_entry(
                    cfg_b2, ctx_b2, now_ms,
                    market_fill_count=0, market_risk_usd=0.0, slot_risk_usd=0.0,
                    unsettled_risk_usd=0.0, cum_realized_pnl=0.0, p_up=0.613,
                )
                self.assertIsNotNone(it_b2_on, n_b2_on)
                assert it_b2_on is not None
                self.assertAlmostEqual(it_b2_on.price, 0.60)
                # Never hangs Bid1-2c (59c on 61/62c) even when allow_bid2=True!
                it_b3, _ = evaluate_v5e_entry(
                    cfg_b2, ctx_b2, now_ms,
                    market_fill_count=0, market_risk_usd=0.0, slot_risk_usd=0.0,
                    unsettled_risk_usd=0.0, cum_realized_pnl=0.0, p_up=0.602,
                )
                self.assertIsNone(it_b3)

                # 3) Active Chase-Top + Anti-Self-Outbidding:
                ord_queue_back = {
                    "slug": ctx_1c.slug, "side": "up", "price": 0.60, "placed_bid": 0.60, "shares": 2.5,
                    "created_ms": now_ms - 1_000, "model_p_at_place": 0.62,
                    "ctx_place_json": json.dumps({"p_spot": 0.62, "spot_mid": 50_050.0}),
                }
                # (a) Static 60/61c with neutral spot -> MUST NOT cancel 60c (preserve queue!)
                self.assertIsNone(evaluate_v5e_cancel(ord_queue_back, ctx_1c, now_ms, 0.630, is_book_event=False))
                # (b) Book Ask1 opens to 62c (60/62c) & p_up=0.622 (1.2c >= 1.1c hyst) -> fires chase_top!
                ctx_open = _make_ctx(now_ms=now_ms, spot_mid=50_050.0, up_bid=0.60, up_ask=0.62, xex_lead_bps=0.2)
                sig_open = evaluate_v5e_cancel(ord_queue_back, ctx_open, now_ms, 0.622, is_book_event=True)
                self.assertIsNotNone(sig_open)
                assert sig_open is not None
                self.assertEqual(sig_open.source, "chase_top")
                # (c) Hysteresis deadband (p_up=0.619 -> 0.9c < 1.1c) -> NO ping-pong cancel!
                self.assertIsNone(evaluate_v5e_cancel(ord_queue_back, ctx_open, now_ms, 0.619, is_book_event=True))
                # (d) Static 60/61c BUT fresh external jump mom3=+2.0bp -> fires chase_top rush!
                ctx_rush = _make_ctx(now_ms=now_ms, spot_mid=50_050.0, up_bid=0.60, up_ask=0.61, mom_3s_bps=2.0, xex_lead_bps=0.2)
                sig_rush = evaluate_v5e_cancel(ord_queue_back, ctx_rush, now_ms, 0.630, is_book_event=False)
                self.assertIsNotNone(sig_rush)
                assert sig_rush is not None
                self.assertEqual(sig_rush.source, "chase_top")
                # (e) Already Queue #1 at BBO (placed_bid=0.60, px=0.61, sb=0.61, sa=0.65) -> NEVER self-outbids!
                ord_top = {
                    "slug": ctx_1c.slug, "side": "up", "price": 0.61, "placed_bid": 0.60, "shares": 2.5,
                    "created_ms": now_ms - 1_000, "model_p_at_place": 0.63,
                    "ctx_place_json": json.dumps({"p_spot": 0.63, "spot_mid": 50_050.0}),
                }
                ctx_top = _make_ctx(now_ms=now_ms, spot_mid=50_050.0, up_bid=0.61, up_ask=0.65, xex_lead_bps=0.2)
                self.assertIsNone(evaluate_v5e_cancel(ord_top, ctx_top, now_ms, 0.660, is_book_event=True))
                # Once competitor outbids to sb=0.62 -> MUST chase up!
                ctx_outbid = _make_ctx(now_ms=now_ms, spot_mid=50_050.0, up_bid=0.62, up_ask=0.65, xex_lead_bps=0.2)
                sig_ob = evaluate_v5e_cancel(ord_top, ctx_outbid, now_ms, 0.660, is_book_event=True)
                self.assertIsNotNone(sig_ob)
                assert sig_ob is not None
                self.assertEqual(sig_ob.source, "chase_top")

                # 4) Predict Wallet WS (`predictWalletEvents/{jwt}`) + millisecond rejectedPostOnly wall & instant fallback!
                ws_events: list[dict[str, Any]] = []
                pws = PredictOrderbookWS("wss://ws.predict.fun/ws", "k", lambda *_a: None, on_wallet_event=lambda d, _t: ws_events.append(d))
                pws.set_wallet_jwt("jwt-1")
                self.assertEqual(pws.wallet_jwt, "jwt-1")
                pws._subscribed_wallet_jwt = "jwt-1"
                pws._pending_req[99] = ("subscribe_wallet", "jwt-1")
                pws.handle_response({"type": "R", "requestId": 99, "success": False, "error": {"code": "invalid_credentials"}})
                self.assertEqual(pws._subscribed_wallet_jwt, "")
                self.assertGreater(pws._wallet_refused_until, 0.0)

                bot = V5ELiveBot(cfg_def)
                bot.mode = "live"
                try:
                    t0 = now_ms
                    bot.now_ms = lambda: t0  # type: ignore[method-assign]
                    spec = ALL_SPECS["BTC-15M"]
                    st_ms, en_ms = spec.current_window(t0)
                    slug = spec.slug_of(st_ms)
                    ws_st = WindowState(spec=spec, start_ms=st_ms, end_ms=en_ms, slug=slug)
                    ws_st.meta = MarketMeta(
                        market_id="m-w", slug=slug, condition_id="0x1", question="q",
                        status="OPEN", trading_status="OPEN", fee_bps=200, neg_risk=False,
                        yield_bearing=False, up_token="1", down_token="2", up_index_set=1,
                        down_index_set=2, up_is_first=True, start_price=50_000.0,
                        resolved_outcome=None, fetched_ms=t0,
                    )
                    ws_st.book = OrderBook("m-w", ((0.60, 100.0),), ((0.61, 100.0),), t0, "ws")
                    bot.windows["BTC-15M"] = ws_st
                    bot.market_id_to_key["m-w"] = "BTC-15M"
                    bot.ledger.upsert_market(slug, "m-w", "BTC-15M", "BTC", "15m", st_ms, en_ms, 50_000.0, True, t0)

                    # Live order at 61c gets async WS `orderNotAccepted / rejectedPostOnly`:
                    oh_po = "0x" + "9" * 64
                    bot.ledger.record_order_prepared(
                        order_hash=oh_po, salt=91, mode="live", strategy=STRATEGY_ID, slug=slug,
                        market_id="m-w", spec_key="BTC-15M", asset="BTC", tf="15m", start_ms=st_ms,
                        side="up", price=0.61, shares=2.5, notional_u=1.525, created_ms=t0,
                        expiry_ms=en_ms + 60_000, model_p_at_place=0.63, edge_at_place_c=2.0,
                        placed_bid=0.60, placed_ask=0.61, ctx_place_json="{}",
                    )
                    bot.ledger.update_order(oh_po, order_id="oid-po", status="open", now_ms=t0)
                    bot._refresh_active_keys()
                    bot._on_wallet_event(
                        {"type": "orderNotAccepted", "orderHash": oh_po, "orderId": "oid-po", "reason": "rejectedPostOnly"},
                        t0 + 15,
                    )
                    r_po = bot.ledger.get_order(oh_po)
                    assert r_po is not None
                    self.assertEqual(r_po["status"], "rejected")
                    self.assertEqual(r_po["cancel_source"], "post_only_reject")
                    # Instant 0ms fallback: NOT locked by _reject_wait_book_until_ms, wall at 61c recorded, requote woken!
                    self.assertNotIn("BTC-15M", bot._reject_wait_book_until_ms)
                    self.assertIn("BTC-15M", bot._force_entry_keys)
                    walls_now = bot._active_post_only_walls("BTC-15M", t0 + 20)
                    self.assertAlmostEqual(walls_now["up"], 0.61)

                    # Next entry with wall=0.61 steps cleanly down 1 tick to 60c (zero spin-loop on 61c)!
                    it_fb, n_fb = evaluate_v5e_entry(
                        cfg_def, ctx_1c, t0 + 20,
                        market_fill_count=0, market_risk_usd=0.0, slot_risk_usd=0.0,
                        unsettled_risk_usd=0.0, cum_realized_pnl=0.0, p_up=0.630,
                        post_only_walls=walls_now, allow_cross_ask_probe=True,
                    )
                    self.assertIsNotNone(it_fb, n_fb)
                    assert it_fb is not None
                    self.assertAlmostEqual(it_fb.price, 0.60)
                    # While wall=0.61 active, chase_top on 60c will NOT cancel 60c to hit 61c again!
                    self.assertIsNone(
                        evaluate_v5e_cancel(ord_queue_back, ctx_rush, now_ms, 0.630, is_book_event=False, post_only_wall_px=0.61)
                    )
                    # Predict WS book push with Ask1=62c clears the 61c wall immediately at 0ms!
                    bot._on_ws_book("m-w", ((0.60, 100.0),), ((0.62, 100.0),), t0 + 30)
                    self.assertEqual(bot._active_post_only_walls("BTC-15M", t0 + 30), {})

                    # Console dynamic toggle of allow_bid2_preposition works live!
                    res_b2 = await bot.console_action({"action": "set_markets", "allow_bid2_preposition": True})
                    self.assertTrue(res_b2["ok"])
                    self.assertTrue(bot.cfg.allow_bid2_preposition)
                    self.assertTrue(bot.get_console_snapshot()["allow_bid2_preposition"])

                    # 5) Wallet WS fallback matching: 64-hex orderHash WITHOUT "0x" prefix + orderId-only fallback!
                    oh_no0x = "0x" + "c" * 64
                    bot.ledger.record_order_prepared(
                        order_hash=oh_no0x, salt=92, mode="live", strategy=STRATEGY_ID, slug=slug,
                        market_id="m-w", spec_key="BTC-15M", asset="BTC", tf="15m", start_ms=st_ms,
                        side="up", price=0.61, shares=2.5, notional_u=1.525, created_ms=t0 + 40,
                        expiry_ms=en_ms + 60_000, model_p_at_place=0.63, edge_at_place_c=2.0,
                        placed_bid=0.60, placed_ask=0.61, ctx_place_json="{}",
                    )
                    bot.ledger.update_order(oh_no0x, order_id="oid-no0x", status="open", now_ms=t0 + 40)
                    bot._on_wallet_event(
                        {"type": "orderNotAccepted", "orderHash": "c" * 64, "orderId": "oid-no0x", "reason": "rejectedPostOnly"},
                        t0 + 45,
                    )
                    r_no0x = bot.ledger.get_order(oh_no0x)
                    assert r_no0x is not None
                    self.assertEqual(r_no0x["status"], "rejected")

                    oh_idonly = "0x" + "d" * 64
                    bot.ledger.record_order_prepared(
                        order_hash=oh_idonly, salt=93, mode="live", strategy=STRATEGY_ID, slug=slug,
                        market_id="m-w", spec_key="BTC-15M", asset="BTC", tf="15m", start_ms=st_ms,
                        side="up", price=0.61, shares=2.5, notional_u=1.525, created_ms=t0 + 50,
                        expiry_ms=en_ms + 60_000, model_p_at_place=0.63, edge_at_place_c=2.0,
                        placed_bid=0.60, placed_ask=0.61, ctx_place_json="{}",
                    )
                    bot.ledger.update_order(oh_idonly, order_id="oid-idonly", status="open", now_ms=t0 + 50)
                    bot._on_wallet_event(
                        {"type": "orderNotAccepted", "orderId": "oid-idonly", "reason": "rejectedPostOnly"},
                        t0 + 55,
                    )
                    r_ido = bot.ledger.get_order(oh_idonly)
                    assert r_ido is not None
                    self.assertEqual(r_ido["status"], "rejected")

                    # 6) Express-first live cancel: remove_orders MUST start BEFORE SQLite `cancelling` persist & Phase 3!
                    oh_exp = "0x" + "e" * 64
                    bot.ledger.record_order_prepared(
                        order_hash=oh_exp, salt=94, mode="live", strategy=STRATEGY_ID, slug=slug,
                        market_id="m-w", spec_key="BTC-15M", asset="BTC", tf="15m", start_ms=st_ms,
                        side="up", price=0.60, shares=2.5, notional_u=1.50, created_ms=t0 - 20_000,
                        expiry_ms=en_ms + 60_000, model_p_at_place=0.63, edge_at_place_c=3.0,
                        placed_bid=0.60, placed_ask=0.62, ctx_place_json="{}",
                    )
                    bot.ledger.update_order(oh_exp, order_id="oid-exp", status="open", now_ms=t0 - 19_000)
                    events_order: list[str] = []
                    orig_persist = bot._persist_claimed_live_cancels

                    def _spy_persist(updates: Any, ts: int) -> None:
                        events_order.append("persist_db")
                        orig_persist(updates, ts)

                    async def _spy_remove_fast(ids: list[str]) -> dict[str, list[str]]:
                        events_order.append("remove_http")
                        return {"removed": list(ids), "noop": []}

                    bot._persist_claimed_live_cancels = _spy_persist  # type: ignore[method-assign]
                    bot.api.remove_orders = _spy_remove_fast  # type: ignore[method-assign]
                    await bot.step_keys(["BTC-15M"], allow_place=False, wait_submits=True)
                    self.assertEqual(events_order, ["remove_http", "persist_db"])
                    # Even though remove_orders finished BEFORE persist_db, terminal status MUST NOT revert to `cancelling`!
                    r_exp = bot.ledger.get_order(oh_exp)
                    assert r_exp is not None
                    self.assertEqual(r_exp["status"], "cancelled_pending_check")
                finally:
                    bot.close()

        asyncio.run(_run())


class TestRemoveByHashDoubleInsurance(unittest.TestCase):
    def test_remove_orders_by_hash_uses_express_cancel_lane_and_hedging(self) -> None:
        async def _run() -> None:
            import time
            import predict_client as pc

            api = pc.PredictApi("https://api.predict.fun/v1", api_key="k")
            api.jwt = "fake.jwt.token"
            api.jwt_exp = int(time.time()) + 3600
            # Normal trading cooldown active — remove-by-hash MUST bypass it via Express cancel lane!
            api.blocked_until = time.monotonic() + 30.0
            api.CANCEL_HEDGE_DELAY_S = 0.04
            try:
                seen_calls: list[tuple[str, Any, float, Any]] = []
                orig_http = pc._http_sync

                # 1) Direct success: verify URL, official {"data": {"hashes": [...]}} body, and cancel timeouts
                def _ok_http(
                    url: str, payload: Any, timeout: float, headers: dict,
                    allow_stale_retry: bool, get_sess: Any, reset_sess: Any,
                    allow_timeout_retry: bool = False, connect_timeout: Any = None, before_send: Any = None,
                ) -> str:
                    seen_calls.append((url, payload, timeout, connect_timeout))
                    return json.dumps({"success": True, "removed": ["0x" + "1" * 64], "noop": []})

                pc._http_sync = _ok_http
                try:
                    ans = await api.remove_orders_by_hash(["0x" + "1" * 64])
                finally:
                    pc._http_sync = orig_http
                self.assertEqual(ans["removed"], ["0x" + "1" * 64])
                self.assertEqual(len(seen_calls), 1)
                self.assertTrue(seen_calls[0][0].endswith("/orders/remove-by-hash"))
                self.assertEqual(seen_calls[0][1], {"data": {"hashes": ["0x" + "1" * 64]}})
                self.assertAlmostEqual(seen_calls[0][2], api.CANCEL_READ_TIMEOUT_S, places=3)
                self.assertAlmostEqual(seen_calls[0][3], api.CANCEL_CONNECT_TIMEOUT_S, places=3)

                # 2) HTTP 400 (not-yet-persisted hash): MUST NOT hedge (exactly 1 attempt, no cooldown set!)
                attempts_400 = 0

                def _http_400(*_a: Any, **_kw: Any) -> str:
                    nonlocal attempts_400
                    attempts_400 += 1
                    raise ApiError("HTTP 400: hash not found", status=400)

                pc._http_sync = _http_400
                try:
                    with self.assertRaises(ApiError) as cm:
                        await api.remove_orders_by_hash(["0x" + "2" * 64])
                    self.assertEqual(cm.exception.status, 400)
                finally:
                    pc._http_sync = orig_http
                self.assertEqual(attempts_400, 1)
                self.assertEqual(api.cooldown_left(is_cancel=True), 0.0)

                # 3) Slow primary (>40ms) -> 2nd warm lane races and wins FIRST_COMPLETED!
                race_n = 0

                def _http_race(*_a: Any, **_kw: Any) -> str:
                    nonlocal race_n
                    race_n += 1
                    cur = race_n
                    if cur == 1:
                        time.sleep(0.18)
                        return json.dumps({"success": True, "removed": ["primary"], "noop": []})
                    return json.dumps({"success": True, "removed": ["hedge"], "noop": []})

                pc._http_sync = _http_race
                try:
                    ans_r = await api.remove_orders_by_hash(["0x" + "3" * 64])
                finally:
                    pc._http_sync = orig_http
                self.assertEqual(ans_r["removed"], ["hedge"])
                self.assertGreaterEqual(race_n, 2)
            finally:
                api.close()

        asyncio.run(_run())

    def test_inflight_cancel_double_insurance_shot1_wins_and_shot2_rescues(self) -> None:
        async def _run() -> None:
            with tempfile.TemporaryDirectory() as td:
                cfg = _make_cfg(Path(td), {"MARKETS": "BTC-15M"})
                bot = V5ELiveBot(cfg)
                bot.mode = "live"
                try:
                    now_ms = bot.now_ms()
                    spec = ALL_SPECS["BTC-15M"]
                    st_ms, en_ms = spec.current_window(now_ms)
                    slug = spec.slug_of(st_ms)
                    ws = WindowState(spec=spec, start_ms=st_ms, end_ms=en_ms, slug=slug)
                    bot.windows["BTC-15M"] = ws
                    bot.ledger.upsert_market(slug, "m1", "BTC-15M", "BTC", "15m", st_ms, en_ms, 50_000.0, True, now_ms)

                    from strategy_v5e import EntryIntent

                    intent = EntryIntent(
                        "BTC-15M", slug, "BTC", "15m", "up", 1, 0.60, 2.5, 1.50,
                        0.63, 3.0, 0.60, 0.61, 0.0, 1.0, "{}",
                    )
                    meta = {"price": 0.60, "shares": 2.5, "notional_usd": 1.50, "salt": 301, "expiration": en_ms // 1000 + 60}

                    # === Case A: Shot 1 (remove-by-hash) WINS while POST /orders is still awaiting ===
                    oh1 = "0x" + "a1" * 32
                    bot.ledger.record_order_prepared(
                        order_hash=oh1, salt=301, mode="live", strategy=STRATEGY_ID,
                        slug=slug, market_id="m1", spec_key="BTC-15M", asset="BTC", tf="15m",
                        start_ms=st_ms, side="up", price=0.60, shares=2.5, notional_u=1.50,
                        created_ms=now_ms, expiry_ms=en_ms + 60_000, model_p_at_place=0.63,
                        edge_at_place_c=3.0, placed_bid=0.60, placed_ask=0.61, ctx_place_json="{}",
                    )
                    in_create1 = asyncio.Event()
                    release_create1 = asyncio.Event()
                    hash_calls1: list[list[str]] = []
                    oid_calls1: list[list[str]] = []

                    async def _create1(_body: dict, **_kw: Any) -> dict[str, str]:
                        in_create1.set()
                        await release_create1.wait()
                        return {"order_id": "oid-shot1-win", "hash": oh1, "code": "OK"}

                    async def _rm_hash1(hashes: list[str]) -> dict[str, list[str]]:
                        hash_calls1.append(list(hashes))
                        return {"removed": list(hashes), "noop": []}

                    async def _rm_oid1(ids: list[str]) -> dict[str, list[str]]:
                        oid_calls1.append(list(ids))
                        return {"removed": list(ids), "noop": []}

                    bot.api.create_order = _create1  # type: ignore[method-assign]
                    bot.api.remove_orders_by_hash = _rm_hash1  # type: ignore[method-assign]
                    bot.api.remove_orders = _rm_oid1  # type: ignore[method-assign]

                    sub_task1 = asyncio.create_task(bot._submit_live_order((oh1, {"data": {}}, meta, intent, ws, now_ms)))
                    await asyncio.wait_for(in_create1.wait(), timeout=1.0)
                    ord1 = bot.ledger.get_order(oh1)
                    assert ord1 is not None
                    # Shield triggers cancel WHILE POST /orders is still awaiting!
                    await bot._cancel_live_orders_batch([(ord1, "spot_shield", "币安急跳", "{}")], now_ms + 20)
                    self.assertEqual(hash_calls1, [[oh1]])
                    r1_mid = bot.ledger.get_order(oh1)
                    assert r1_mid is not None
                    self.assertEqual(r1_mid["status"], "cancelled_pending_check")
                    self.assertEqual(r1_mid["inflight_cancel"], 1)
                    self.assertNotIn(oh1, bot._cancel_on_submit)

                    # Now POST /orders finally returns 201: MUST store order_id, keep cancelled_pending_check, skip Shot 2!
                    release_create1.set()
                    await asyncio.wait_for(sub_task1, timeout=1.0)
                    r1_end = bot.ledger.get_order(oh1)
                    assert r1_end is not None
                    self.assertEqual(r1_end["order_id"], "oid-shot1-win")
                    self.assertEqual(r1_end["status"], "cancelled_pending_check")
                    self.assertEqual(oid_calls1, [])
                    self.assertNotIn(oh1, bot._hash_cancelled_hashes)

                    # === Case B: Shot 1 arrives ahead of POST /orders (HTTP 400) -> Shot 2 rescues! ===
                    oh2 = "0x" + "b2" * 32
                    bot.ledger.record_order_prepared(
                        order_hash=oh2, salt=302, mode="live", strategy=STRATEGY_ID,
                        slug=slug, market_id="m1", spec_key="BTC-15M", asset="BTC", tf="15m",
                        start_ms=st_ms, side="up", price=0.60, shares=2.5, notional_u=1.50,
                        created_ms=now_ms + 100, expiry_ms=en_ms + 60_000, model_p_at_place=0.63,
                        edge_at_place_c=3.0, placed_bid=0.60, placed_ask=0.61, ctx_place_json="{}",
                    )
                    in_create2 = asyncio.Event()
                    release_create2 = asyncio.Event()
                    hash_calls2: list[list[str]] = []
                    oid_calls2: list[list[str]] = []

                    async def _create2(_body: dict, **_kw: Any) -> dict[str, str]:
                        in_create2.set()
                        await release_create2.wait()
                        return {"order_id": "oid-shot2-rescue", "hash": oh2, "code": "OK"}

                    async def _rm_hash2_400(hashes: list[str]) -> dict[str, list[str]]:
                        hash_calls2.append(list(hashes))
                        raise ApiError("HTTP 400: order does not exist yet", status=400)

                    async def _rm_oid2(ids: list[str]) -> dict[str, list[str]]:
                        oid_calls2.append(list(ids))
                        return {"removed": list(ids), "noop": []}

                    bot.api.create_order = _create2  # type: ignore[method-assign]
                    bot.api.remove_orders_by_hash = _rm_hash2_400  # type: ignore[method-assign]
                    bot.api.remove_orders = _rm_oid2  # type: ignore[method-assign]

                    sub_task2 = asyncio.create_task(bot._submit_live_order((oh2, {"data": {}}, meta, intent, ws, now_ms + 100)))
                    await asyncio.wait_for(in_create2.wait(), timeout=1.0)
                    ord2 = bot.ledger.get_order(oh2)
                    assert ord2 is not None
                    await bot._cancel_live_orders_batch([(ord2, "xex_shield", "OKX急跳", "{}")], now_ms + 120)
                    self.assertEqual(hash_calls2, [[oh2]])
                    # Shot 1 got HTTP 400 -> `_cancel_on_submit[oh2]` MUST stay armed!
                    self.assertIn(oh2, bot._cancel_on_submit)
                    r2_mid = bot.ledger.get_order(oh2)
                    assert r2_mid is not None
                    self.assertEqual(r2_mid["status"], "cancelling")

                    # Now POST /orders returns oid -> Shot 2 MUST immediately fire remove_orders([oid])!
                    release_create2.set()
                    await asyncio.wait_for(sub_task2, timeout=1.0)
                    self.assertEqual(oid_calls2, [["oid-shot2-rescue"]])
                    r2_end = bot.ledger.get_order(oh2)
                    assert r2_end is not None
                    self.assertEqual(r2_end["status"], "cancelled_pending_check")
                    self.assertEqual(r2_end["inflight_cancel"], 1)
                finally:
                    bot.close()

        asyncio.run(_run())

    def test_timeout_and_unknown_orders_kill_in_one_rtt_by_hash(self) -> None:
        async def _run() -> None:
            with tempfile.TemporaryDirectory() as td:
                cfg = _make_cfg(Path(td), {"MARKETS": "BTC-15M"})
                bot = V5ELiveBot(cfg)
                bot.mode = "live"
                try:
                    now_ms = bot.now_ms()
                    spec = ALL_SPECS["BTC-15M"]
                    st_ms, en_ms = spec.current_window(now_ms)
                    slug = spec.slug_of(st_ms)
                    ws = WindowState(spec=spec, start_ms=st_ms, end_ms=en_ms, slug=slug)
                    bot.windows["BTC-15M"] = ws
                    bot.ledger.upsert_market(slug, "m1", "BTC-15M", "BTC", "15m", st_ms, en_ms, 50_000.0, True, now_ms)

                    from strategy_v5e import EntryIntent

                    intent = EntryIntent(
                        "BTC-15M", slug, "BTC", "15m", "up", 1, 0.60, 2.5, 1.50,
                        0.63, 3.0, 0.60, 0.61, 0.0, 1.0, "{}",
                    )
                    meta = {"price": 0.60, "shares": 2.5, "notional_usd": 1.50, "salt": 401, "expiration": en_ms // 1000 + 60}

                    # Case A: create_order times out while armed -> remove_orders_by_hash kills in 1 RTT without get_order_by_hash!
                    oh_to = "0x" + "c3" * 32
                    bot.ledger.record_order_prepared(
                        order_hash=oh_to, salt=401, mode="live", strategy=STRATEGY_ID,
                        slug=slug, market_id="m1", spec_key="BTC-15M", asset="BTC", tf="15m",
                        start_ms=st_ms, side="up", price=0.60, shares=2.5, notional_u=1.50,
                        created_ms=now_ms, expiry_ms=en_ms + 60_000, model_p_at_place=0.63,
                        edge_at_place_c=3.0, placed_bid=0.60, placed_ask=0.61, ctx_place_json="{}",
                    )
                    hash_calls: list[list[str]] = []
                    get_calls: list[str] = []

                    async def _timeout_create(_body: dict, **_kw: Any) -> dict[str, str]:
                        bot._cancel_on_submit[oh_to] = ("spot_shield", "超时急撤")
                        raise ApiError("网络错误: read timeout", status=0)

                    async def _rm_hash_ok(hashes: list[str]) -> dict[str, list[str]]:
                        hash_calls.append(list(hashes))
                        return {"removed": list(hashes), "noop": []}

                    async def _get_should_not_run(oh: str, **_kw: Any) -> dict | None:
                        get_calls.append(oh)
                        return None

                    bot.api.create_order = _timeout_create  # type: ignore[method-assign]
                    bot.api.remove_orders_by_hash = _rm_hash_ok  # type: ignore[method-assign]
                    bot.api.get_order_by_hash = _get_should_not_run  # type: ignore[method-assign]
                    await bot._submit_live_order((oh_to, {"data": {}}, meta, intent, ws, now_ms))
                    self.assertEqual(hash_calls, [[oh_to]])
                    self.assertEqual(get_calls, [])
                    r_to = bot.ledger.get_order(oh_to)
                    assert r_to is not None
                    self.assertEqual(r_to["status"], "cancelled_pending_check")

                    # Case B: Existing `unknown` order without oid -> _cancel_live_orders_batch kills via hash in 1 RTT!
                    oh_unk = "0x" + "d4" * 32
                    bot.ledger.record_order_prepared(
                        order_hash=oh_unk, salt=402, mode="live", strategy=STRATEGY_ID,
                        slug=slug, market_id="m1", spec_key="BTC-15M", asset="BTC", tf="15m",
                        start_ms=st_ms, side="up", price=0.60, shares=2.5, notional_u=1.50,
                        created_ms=now_ms + 50, expiry_ms=en_ms + 60_000, model_p_at_place=0.63,
                        edge_at_place_c=3.0, placed_bid=0.60, placed_ask=0.61, ctx_place_json="{}",
                    )
                    bot.ledger.update_order(oh_unk, status="unknown", now_ms=now_ms + 60)
                    ord_unk = bot.ledger.get_order(oh_unk)
                    assert ord_unk is not None
                    await bot._cancel_live_orders_batch([(ord_unk, "book_shield", "抽梯快撤", "{}")], now_ms + 80)
                    self.assertEqual(hash_calls, [[oh_to], [oh_unk]])
                    self.assertEqual(get_calls, [])
                    r_unk = bot.ledger.get_order(oh_unk)
                    assert r_unk is not None
                    self.assertEqual(r_unk["status"], "cancelled_pending_check")
                finally:
                    bot.close()

        asyncio.run(_run())


class TestForensicHardening123(unittest.TestCase):
    """Tests for Items 1 (shield-only 500ms same-side cooldown), 2 (dual_ext_shield), and 3 (zero-overhead telemetry)."""

    def test_item1_shield_only_500ms_same_side_cooldown_and_zero_delay_opposite_or_chase(self) -> None:
        from strategy_v5e import SHIELD_CANCEL_SOURCES, SHIELD_SAME_SIDE_COOLDOWN_MS

        with tempfile.TemporaryDirectory() as td:
            cfg = _make_cfg(Path(td), {"MARKETS": "BTC-15M"})
            bot = V5ELiveBot(cfg)
            try:
                t0 = 1_700_000_300_000
                # 1) All 5 defensive shields lock ONLY (spec_key, side) for 500ms and leave market-wide cooldown at 0!
                for idx, src in enumerate(sorted(SHIELD_CANCEL_SOURCES)):
                    bot._side_shield_cooldown_until_ms.clear()
                    bot._cooldown_until_ms.clear()
                    t_c = t0 + idx * 1000
                    bot._apply_cancel_cooldown("BTC-15M", t_c, t_c + 40, source=src, side="up")
                    self.assertEqual(bot._cooldown_until_ms.get("BTC-15M", 0), 0, f"{src} must not market-lock")
                    self.assertEqual(
                        bot._side_shield_cooldown_until_ms.get(("BTC-15M", "up")),
                        t_c + 40 + SHIELD_SAME_SIDE_COOLDOWN_MS,
                    )
                    self.assertEqual(bot._active_shield_blocked_sides("BTC-15M", t_c + 40), {"up"})
                    self.assertEqual(bot._active_shield_blocked_sides("BTC-15M", t_c + 40 + 499), {"up"})
                    self.assertNotIn("down", bot._active_shield_blocked_sides("BTC-15M", t_c + 40))
                    # Exactly at +500ms -> unlocked and evicted
                    self.assertEqual(bot._active_shield_blocked_sides("BTC-15M", t_c + 40 + 500), set())

                # 2) Non-shield cancels (`chase_top`, `drift`, `ttl`, `edge_decay`, `post_only_reject`) stay 0ms both sides!
                bot._side_shield_cooldown_until_ms.clear()
                for src in ("chase_top", "drift", "ttl", "edge_decay", "post_only_reject"):
                    bot._apply_cancel_cooldown("BTC-15M", t0, t0 + 30, source=src, side="up")
                    self.assertEqual(bot._active_shield_blocked_sides("BTC-15M", t0 + 30), set(), f"{src} must be 0ms")
                self.assertEqual(bot._last_cancel_info["BTC-15M"][0], "post_only_reject")

                # 3) evaluate_v5e_entry blocks ONLY blocked_sides and allows opposite side immediately + embeds place_extra!
                # UP has healthy model edge (~3.0c, within 5.0c model-vs-mid guard); blocking "up" rejects entry.
                ctx_up = _make_ctx(now_ms=t0, spot_mid=50_050.0, up_bid=0.63, up_ask=0.65)
                intent_ok, note_ok = evaluate_v5e_entry(
                    cfg, ctx_up, t0,
                    market_fill_count=0, market_risk_usd=0.0, slot_risk_usd=0.0,
                    unsettled_risk_usd=0.0, cum_realized_pnl=0.0,
                    place_extra={"prev_cancel_src": "chase_top", "prev_cancel_gap_ms": 120, "prev_cancel_side": "up"},
                )
                self.assertIsNotNone(intent_ok, f"expected valid UP entry, got note={note_ok}")
                assert intent_ok is not None
                self.assertEqual(intent_ok.side, "up")
                snap_ok = json.loads(intent_ok.ctx_json)
                self.assertEqual(snap_ok.get("prev_cancel_src"), "chase_top")
                self.assertEqual(snap_ok.get("prev_cancel_gap_ms"), 120)
                self.assertEqual(snap_ok.get("prev_cancel_side"), "up")

                intent_blk, note_blk = evaluate_v5e_entry(
                    cfg, ctx_up, t0,
                    market_fill_count=0, market_risk_usd=0.0, slot_risk_usd=0.0,
                    unsettled_risk_usd=0.0, cum_realized_pnl=0.0,
                    blocked_sides={"up"},
                )
                self.assertIsNone(intent_blk)
                self.assertIn("防御盾同向冷静期", note_blk)

                # Blocking "down" does NOT delay "up" entry (opposite side = 0ms)!
                intent_opp, _ = evaluate_v5e_entry(
                    cfg, ctx_up, t0,
                    market_fill_count=0, market_risk_usd=0.0, slot_risk_usd=0.0,
                    unsettled_risk_usd=0.0, cum_realized_pnl=0.0,
                    blocked_sides={"down"},
                )
                self.assertIsNotNone(intent_opp)
                assert intent_opp is not None
                self.assertEqual(intent_opp.side, "up")
            finally:
                bot.close()

    def test_item2_dual_ext_shield_new_drop_vs_static_entry_anti_pingpong(self) -> None:
        from strategy_v5e import build_feature_snapshot_json

        t0 = 1_700_000_300_000
        # Place UP order when perp_lead=+0.10, xex=+0.10 (quiet neutral external feeds)
        ctx_place = _make_ctx(
            now_ms=t0, spot_mid=50_080.0, perp_lead_bps=0.10, xex_lead_bps=0.10,
            mom_3s_bps=0.0, perp_obi_5=0.0, perp_ofi_5s=0.0, up_bid=0.60, up_ask=0.62,
        )
        p_up0 = compute_v5e_p_up(ctx_place, t0)
        assert p_up0 is not None
        snap_place = build_feature_snapshot_json(ctx_place, t0, p_up0, 1, 0.61)
        order_up = {
            "slug": ctx_place.slug,
            "side": "up", "price": 0.61, "created_ms": t0, "model_p_at_place": p_up0,
            "placed_bid": 0.60, "placed_ask": 0.62, "ctx_place_json": snap_place,
        }

        # 1) Both perp & xex drop NEWLY to -0.55bp (dPerp=-0.65bp, dXex=-0.65bp) while spot is still flat -> fires dual_ext_shield!
        ctx_drop = _make_ctx(
            now_ms=t0 + 400, spot_mid=50_080.0, perp_lead_bps=-0.55, xex_lead_bps=-0.55,
            mom_3s_bps=0.0, perp_obi_5=0.0, perp_ofi_5s=0.0, up_bid=0.60, up_ask=0.62,
        )
        sig_drop = evaluate_v5e_cancel(order_up, ctx_drop, t0 + 400, compute_v5e_p_up(ctx_drop, t0 + 400), is_book_event=False)
        self.assertIsNotNone(sig_drop)
        assert sig_drop is not None
        self.assertEqual(sig_drop.source, "dual_ext_shield")
        self.assertTrue(sig_drop.shock)

        # 2) Single-venue drop only (perp=-0.80, xex=+0.20) -> does NOT trigger dual_ext_shield
        ctx_single = _make_ctx(
            now_ms=t0 + 400, spot_mid=50_080.0, perp_lead_bps=-0.80, xex_lead_bps=0.20,
            mom_3s_bps=0.0, perp_obi_5=0.0, perp_ofi_5s=0.0, up_bid=0.60, up_ask=0.62,
        )
        self.assertIsNone(evaluate_v5e_cancel(order_up, ctx_single, t0 + 400, compute_v5e_p_up(ctx_single, t0 + 400), is_book_event=False))

        # 3) Anti-ping-pong: order placed while BOTH were ALREADY -0.60bp -> staying at -0.60 or -0.75 must NOT cancel!
        ctx_stat_place = _make_ctx(
            now_ms=t0, spot_mid=50_080.0, perp_lead_bps=-0.60, xex_lead_bps=-0.60,
            mom_3s_bps=0.0, perp_obi_5=0.0, perp_ofi_5s=0.0, up_bid=0.60, up_ask=0.62,
        )
        p_up_stat = compute_v5e_p_up(ctx_stat_place, t0)
        assert p_up_stat is not None
        order_stat = {
            "slug": ctx_stat_place.slug,
            "side": "up", "price": 0.61, "created_ms": t0, "model_p_at_place": p_up_stat,
            "placed_bid": 0.60, "placed_ask": 0.62,
            "ctx_place_json": build_feature_snapshot_json(ctx_stat_place, t0, p_up_stat, 1, 0.61),
        }
        ctx_stat_same = _make_ctx(
            now_ms=t0 + 300, spot_mid=50_080.0, perp_lead_bps=-0.60, xex_lead_bps=-0.60,
            mom_3s_bps=0.0, perp_obi_5=0.0, perp_ofi_5s=0.0, up_bid=0.60, up_ask=0.62,
        )
        self.assertIsNone(evaluate_v5e_cancel(order_stat, ctx_stat_same, t0 + 300, compute_v5e_p_up(ctx_stat_same, t0 + 300), is_book_event=False))

        ctx_stat_tiny = _make_ctx(
            now_ms=t0 + 350, spot_mid=50_080.0, perp_lead_bps=-0.75, xex_lead_bps=-0.75,
            mom_3s_bps=0.0, perp_obi_5=0.0, perp_ofi_5s=0.0, up_bid=0.60, up_ask=0.62,
        )
        self.assertIsNone(evaluate_v5e_cancel(order_stat, ctx_stat_tiny, t0 + 350, compute_v5e_p_up(ctx_stat_tiny, t0 + 350), is_book_event=False))

        # Genuine further drop of -0.35bp from -0.60 -> -0.95 triggers dual_ext_shield!
        ctx_stat_more = _make_ctx(
            now_ms=t0 + 400, spot_mid=50_080.0, perp_lead_bps=-0.95, xex_lead_bps=-0.95,
            mom_3s_bps=0.0, perp_obi_5=0.0, perp_ofi_5s=0.0, up_bid=0.60, up_ask=0.62,
        )
        sig_more = evaluate_v5e_cancel(order_stat, ctx_stat_more, t0 + 400, compute_v5e_p_up(ctx_stat_more, t0 + 400), is_book_event=False)
        self.assertIsNotNone(sig_more)
        assert sig_more is not None
        self.assertEqual(sig_more.source, "dual_ext_shield")

        # 4) Symmetry check on DOWN side (adverse move = perp & xex jumping UP to +0.55bp)
        ctx_dn_place = _make_ctx(
            now_ms=t0, spot_mid=49_920.0, perp_lead_bps=-0.10, xex_lead_bps=-0.10,
            mom_3s_bps=0.0, perp_obi_5=0.0, perp_ofi_5s=0.0, up_bid=0.38, up_ask=0.40,
        )
        p_up_dn = compute_v5e_p_up(ctx_dn_place, t0)
        assert p_up_dn is not None
        order_dn = {
            "slug": ctx_dn_place.slug,
            "side": "down", "price": 0.61, "created_ms": t0, "model_p_at_place": 1.0 - p_up_dn,
            "placed_bid": 0.60, "placed_ask": 0.62,
            "ctx_place_json": build_feature_snapshot_json(ctx_dn_place, t0, p_up_dn, -1, 0.61),
        }
        ctx_dn_adv = _make_ctx(
            now_ms=t0 + 400, spot_mid=49_920.0, perp_lead_bps=0.55, xex_lead_bps=0.55,
            mom_3s_bps=0.0, perp_obi_5=0.0, perp_ofi_5s=0.0, up_bid=0.38, up_ask=0.40,
        )
        sig_dn = evaluate_v5e_cancel(order_dn, ctx_dn_adv, t0 + 400, compute_v5e_p_up(ctx_dn_adv, t0 + 400), is_book_event=False)
        self.assertIsNotNone(sig_dn)
        assert sig_dn is not None
        self.assertEqual(sig_dn.source, "dual_ext_shield")

    def test_item3_legacy_db_migration_ws_match_capture_and_match_ms_markout(self) -> None:
        from feeds import SpotTick

        with tempfile.TemporaryDirectory() as td:
            data_dir = Path(td) / "data"
            data_dir.mkdir(parents=True, exist_ok=True)
            db_path = data_dir / "v5e_ledger.db"
            # Build a legacy SQLite DB missing all 10 new telemetry columns
            con = sqlite3.connect(str(db_path))
            con.executescript("""
                CREATE TABLE orders (
                    order_hash TEXT PRIMARY KEY, order_id TEXT, salt TEXT, mode TEXT, strategy TEXT,
                    slug TEXT, market_id TEXT, spec_key TEXT, asset TEXT, tf TEXT, start_ms INTEGER,
                    side TEXT, price REAL, shares REAL, notional_u REAL, created_ms INTEGER,
                    place_rtt_ms INTEGER, active_ms INTEGER, cancel_sent_ms INTEGER, cancel_rtt_ms INTEGER,
                    cancelled_ms INTEGER, cancel_source TEXT, cancel_reason TEXT, inflight_cancel INTEGER DEFAULT 0,
                    expiry_ms INTEGER, status TEXT, filled_shares REAL DEFAULT 0, avg_fill_price REAL,
                    model_p_at_place REAL, edge_at_place_c REAL, placed_bid REAL, placed_ask REAL,
                    ctx_place_json TEXT, ctx_cancel_json TEXT, error TEXT, updated_ms INTEGER, final_checked_ms INTEGER
                );
                CREATE TABLE fills (
                    fill_id INTEGER PRIMARY KEY AUTOINCREMENT, order_hash TEXT, order_id TEXT, mode TEXT,
                    strategy TEXT, slug TEXT, spec_key TEXT, asset TEXT, tf TEXT, side TEXT, fill_ms INTEGER,
                    shares REAL, price REAL, notional_u REAL, fee_u REAL DEFAULT 0, source TEXT,
                    place_rtt_ms INTEGER, fill_book_mid REAL, slip_at_fill_c REAL, is_hard_fill INTEGER DEFAULT 0,
                    markout_5s_c REAL, markout_30s_c REAL, outcome TEXT, realized_pnl_u REAL, ctx_json TEXT
                );
            """)
            con.commit()
            con.close()

            cfg = _make_cfg(Path(td), {"MARKETS": "BTC-15M"})
            bot = V5ELiveBot(cfg)
            bot.mode = "live"
            try:
                # 1) Verify schema migration added every new column cleanly
                ord_cols = {r[1] for r in bot.ledger.conn.execute("PRAGMA table_info(orders)").fetchall()}
                fill_cols = {r[1] for r in bot.ledger.conn.execute("PRAGMA table_info(fills)").fetchall()}
                self.assertTrue({"cancel_http_sent_ms", "cancel_ack_type", "ws_match_recv_ms", "exchange_match_ms"}.issubset(ord_cols))
                self.assertTrue(
                    {"markout_120s_c", "markout_5s_spot_mid", "markout_5s_book_mid", "ctx_fill_json", "match_ms", "ws_match_recv_ms", "exchange_match_ms"}.issubset(fill_cols)
                )

                t_place = 1_700_000_300_000
                spec = ALL_SPECS["BTC-15M"]
                st_ms, en_ms = spec.current_window(t_place)
                slug = spec.slug_of(st_ms)
                ws = WindowState(spec=spec, start_ms=st_ms, end_ms=en_ms, slug=slug, line=50_000.0)
                ws.book = OrderBook("m1", ((0.60, 120.0),), ((0.62, 120.0),), fetched_ms=t_place + 480, source="ws")
                ws.l1_state.update(ws.book, t_place + 480)
                bot.windows["BTC-15M"] = ws
                bot.ledger.upsert_market(slug, "m1", "BTC-15M", "BTC", "15m", st_ms, en_ms, 50_000.0, True, t_place)

                # Seed live feeds with realistic timestamps for feed-age telemetry
                t_match = t_place + 500
                bot.spot.ticks["BTCUSDT"] = SpotTick("BTCUSDT", 50_079.5, 50_080.5, 50_080.0, t_match - 12, 1.0, 1.0, t_match - 18)
                bot.perp.ticks["BTCUSDT"] = SpotTick("BTCUSDT", 50_080.0, 50_081.0, 50_080.5, t_match - 9, 1.0, 1.0, t_match - 15)
                bot.xex._ext_px[("okx", "BTCUSDT")] = (50_079.0, t_match - 25)

                oh = "0x" + "f1" * 32
                bot.ledger.record_order_prepared(
                    order_hash=oh, salt=501, mode="live", strategy=STRATEGY_ID,
                    slug=slug, market_id="m1", spec_key="BTC-15M", asset="BTC", tf="15m",
                    start_ms=st_ms, side="up", price=0.60, shares=2.5, notional_u=1.50,
                    created_ms=t_place, expiry_ms=en_ms + 60_000, model_p_at_place=0.64,
                    edge_at_place_c=4.0, placed_bid=0.60, placed_ask=0.62, ctx_place_json="{}",
                )
                bot.ledger.update_order(oh, order_id="oid-m1", status="open", now_ms=t_place + 20)

                # Stub _schedule_ws_reconcile so _on_wallet_event doesn't need an active event loop here
                reconcile_calls: list[str] = []
                bot._schedule_ws_reconcile = lambda row, ts: reconcile_calls.append(str(row["order_hash"]))  # type: ignore[method-assign]

                # 2) Wallet WS match event captures telemetry purely in memory (0 SQLite writes!)
                exch_ts = t_match - 35
                bot._on_wallet_event(
                    {"type": "orderTransactionSubmitted", "orderHash": oh, "orderId": "oid-m1", "timestamp": exch_ts},
                    t_match,
                )
                self.assertEqual(reconcile_calls, [oh])
                self.assertIn(oh, bot._match_telemetry)
                ord_before_rec = bot.ledger.get_order(oh)
                assert ord_before_rec is not None
                self.assertIsNone(ord_before_rec.get("ws_match_recv_ms"))  # Zero SQLite write in WS callback!

                # 3) Reconcile arrives 1800ms LATER -> persists match_ms=t_match + ctx_fill_json in existing batch
                t_reconcile = t_match + 1_800
                bot._apply_live_order_row(
                    ord_before_rec,
                    {"status": "FILLED", "amountFilled": str(int(2.5 * 10**18)), "id": "oid-m1"},
                    t_reconcile,
                )
                self.assertNotIn(oh, bot._match_telemetry)
                ord_after = bot.ledger.get_order(oh)
                assert ord_after is not None
                self.assertEqual(ord_after["ws_match_recv_ms"], t_match)
                self.assertEqual(ord_after["exchange_match_ms"], exch_ts)

                fill_row = dict(bot.ledger.conn.execute("SELECT * FROM fills WHERE order_hash = ?", (oh,)).fetchone())
                self.assertEqual(fill_row["fill_ms"], t_reconcile)
                self.assertEqual(fill_row["match_ms"], t_match)
                self.assertEqual(fill_row["ws_match_recv_ms"], t_match)
                self.assertEqual(fill_row["exchange_match_ms"], exch_ts)
                ctx_f = json.loads(fill_row["ctx_fill_json"])
                self.assertAlmostEqual(ctx_f["spot_mid"], 50_080.0, places=2)
                self.assertEqual(ctx_f["spot_age_ms"], 12)
                self.assertEqual(ctx_f["spot_exch_ms"], t_match - 18)
                self.assertEqual(ctx_f["perp_age_ms"], 9)
                self.assertEqual(ctx_f["xex_age_ms"], 25)
                self.assertEqual(ctx_f["book_age_ms"], 20)

                # 4) Markout anchors to match_ms (t_match + 5100 is >=5s from match_ms even though only 3.3s from fill_ms!)
                t_mo5 = t_match + 5_100
                ws.book = OrderBook("m1", ((0.64, 100.0),), ((0.66, 100.0),), fetched_ms=t_mo5, source="ws")
                bot.spot.ticks["BTCUSDT"] = SpotTick("BTCUSDT", 50_119.5, 50_120.5, 50_120.0, t_mo5 - 5, 1.0, 1.0, t_mo5 - 10)
                bot.now_ms = lambda: t_mo5  # type: ignore[method-assign]
                bot.backfill_markouts()

                fill_mo = dict(bot.ledger.conn.execute("SELECT * FROM fills WHERE order_hash = ?", (oh,)).fetchone())
                self.assertAlmostEqual(float(fill_mo["markout_5s_c"]), 5.0, places=2)  # 0.65 - 0.60 = +5.0c
                self.assertAlmostEqual(float(fill_mo["markout_5s_spot_mid"]), 50_120.0, places=2)
                self.assertAlmostEqual(float(fill_mo["markout_5s_book_mid"]), 0.65, places=4)
            finally:
                bot.close()

    def test_item3_cancel_http_telemetry_preserved_even_on_terminal_filled_race(self) -> None:
        async def _run() -> None:
            with tempfile.TemporaryDirectory() as td:
                cfg = _make_cfg(Path(td), {"MARKETS": "BTC-15M"})
                bot = V5ELiveBot(cfg)
                bot.mode = "live"
                try:
                    now_ms = bot.now_ms()
                    spec = ALL_SPECS["BTC-15M"]
                    st_ms, en_ms = spec.current_window(now_ms)
                    slug = spec.slug_of(st_ms)
                    bot.ledger.upsert_market(slug, "m1", "BTC-15M", "BTC", "15m", st_ms, en_ms, 50_000.0, True, now_ms)

                    # Case A: Bucket-B race — order hits terminal `filled` while remove_orders() is in flight!
                    oh_race = "0x" + "a7" * 32
                    bot.ledger.record_order_prepared(
                        order_hash=oh_race, salt=601, mode="live", strategy=STRATEGY_ID,
                        slug=slug, market_id="m1", spec_key="BTC-15M", asset="BTC", tf="15m",
                        start_ms=st_ms, side="up", price=0.60, shares=2.5, notional_u=1.50,
                        created_ms=now_ms - 500, expiry_ms=en_ms + 60_000, model_p_at_place=0.63,
                        edge_at_place_c=3.0, placed_bid=0.60, placed_ask=0.62, ctx_place_json="{}",
                    )
                    bot.ledger.update_order(oh_race, order_id="oid-race-b", status="open", now_ms=now_ms - 450)

                    async def _racing_rm(_ids: list[str]) -> dict[str, list[str]]:
                        bot.ledger.update_order(oh_race, status="filled", filled_shares=2.5, final_checked_ms=now_ms, now_ms=now_ms)
                        return {"removed": [], "noop": ["oid-race-b"]}

                    bot.api.remove_orders = _racing_rm  # type: ignore[method-assign]
                    ord_a = bot.ledger.get_order(oh_race)
                    assert ord_a is not None
                    await bot._cancel_single_live_oid(ord_a, "dual_ext_shield", "竞态测试", now_ms, ctx_cancel_json='{"spot_mid":50050}')
                    row_a = bot.ledger.get_order(oh_race)
                    assert row_a is not None
                    self.assertEqual(row_a["status"], "filled")  # NEVER downgraded!
                    self.assertIsNotNone(row_a["cancel_http_sent_ms"])
                    self.assertEqual(row_a["cancel_ack_type"], "noop")
                    self.assertEqual(row_a["cancel_source"], "dual_ext_shield")
                    self.assertEqual(row_a["ctx_cancel_json"], '{"spot_mid":50050}')

                    # Case B: Normal confirmed cancel records cancel_ack_type="removed" + cancel_http_sent_ms
                    oh_ok = "0x" + "b8" * 32
                    bot.ledger.record_order_prepared(
                        order_hash=oh_ok, salt=602, mode="live", strategy=STRATEGY_ID,
                        slug=slug, market_id="m1", spec_key="BTC-15M", asset="BTC", tf="15m",
                        start_ms=st_ms, side="down", price=0.60, shares=2.5, notional_u=1.50,
                        created_ms=now_ms - 500, expiry_ms=en_ms + 60_000, model_p_at_place=0.63,
                        edge_at_place_c=3.0, placed_bid=0.60, placed_ask=0.62, ctx_place_json="{}",
                    )
                    bot.ledger.update_order(oh_ok, order_id="oid-ok-rm", status="open", now_ms=now_ms - 450)

                    async def _ok_rm(ids: list[str]) -> dict[str, list[str]]:
                        return {"removed": list(ids), "noop": []}

                    bot.api.remove_orders = _ok_rm  # type: ignore[method-assign]
                    ord_b = bot.ledger.get_order(oh_ok)
                    assert ord_b is not None
                    await bot._cancel_single_live_oid(ord_b, "spot_shield", "正常快撤", now_ms)
                    row_b = bot.ledger.get_order(oh_ok)
                    assert row_b is not None
                    self.assertEqual(row_b["status"], "cancelled_pending_check")
                    self.assertIsNotNone(row_b["cancel_http_sent_ms"])
                    self.assertIsNotNone(row_b["cancel_sent_ms"])
                    self.assertEqual(row_b["cancel_ack_type"], "removed")
                    self.assertEqual(row_b["cancel_source"], "spot_shield")

                    # Case C: Nested details.timestamp ISO string parsing + multi-order batch cancel preserves ctx_cancel_json!
                    iso_ts = bot._parse_event_ts_ms({"type": "orderTransactionSubmitted", "details": {"timestamp": "2026-12-10T07:00:00.250Z"}})
                    self.assertIsNotNone(iso_ts)
                    self.assertEqual(iso_ts % 1000, 250)
                    self.assertIsNone(bot._parse_event_ts_ms({"timestamp": True}))

                    oh_b1 = "0x" + "c1" * 32
                    oh_b2 = "0x" + "c2" * 32
                    for oh_x, salt_x, oid_x in ((oh_b1, 603, "oid-batch-1"), (oh_b2, 604, "oid-batch-2")):
                        bot.ledger.record_order_prepared(
                            order_hash=oh_x, salt=salt_x, mode="live", strategy=STRATEGY_ID,
                            slug=slug, market_id="m1", spec_key="BTC-15M", asset="BTC", tf="15m",
                            start_ms=st_ms, side="up", price=0.60, shares=2.5, notional_u=1.50,
                            created_ms=now_ms - 500, expiry_ms=en_ms + 60_000, model_p_at_place=0.63,
                            edge_at_place_c=3.0, placed_bid=0.60, placed_ask=0.62, ctx_place_json="{}",
                        )
                        bot.ledger.update_order(oh_x, order_id=oid_x, status="open", now_ms=now_ms - 450)
                    o_b1 = bot.ledger.get_order(oh_b1)
                    o_b2 = bot.ledger.get_order(oh_b2)
                    assert o_b1 is not None and o_b2 is not None
                    await bot._execute_live_cancels_http(
                        [
                            (o_b1, "spot_shield", "批撤1", '{"spot_mid":50011}'),
                            (o_b2, "dual_ext_shield", "批撤2", '{"spot_mid":50022}'),
                        ],
                        [],
                        now_ms,
                    )
                    rb1 = bot.ledger.get_order(oh_b1)
                    rb2 = bot.ledger.get_order(oh_b2)
                    assert rb1 is not None and rb2 is not None
                    self.assertEqual(rb1["ctx_cancel_json"], '{"spot_mid":50011}')
                    self.assertEqual(rb2["ctx_cancel_json"], '{"spot_mid":50022}')
                    self.assertEqual(rb1["cancel_ack_type"], "removed")
                    self.assertEqual(rb2["cancel_ack_type"], "removed")
                finally:
                    bot.close()

        asyncio.run(_run())

    def test_item1_retry_cancel_preserves_original_shield_source_and_cooldown(self) -> None:
        async def _run() -> None:
            with tempfile.TemporaryDirectory() as td:
                cfg = _make_cfg(Path(td), {"MARKETS": "BTC-15M"})
                bot = V5ELiveBot(cfg)
                bot.mode = "live"
                try:
                    now_ms = bot.now_ms()
                    spec = ALL_SPECS["BTC-15M"]
                    st_ms, en_ms = spec.current_window(now_ms)
                    slug = spec.slug_of(st_ms)
                    ws = WindowState(spec=spec, start_ms=st_ms, end_ms=en_ms, slug=slug, line=50_000.0)
                    bot.windows["BTC-15M"] = ws
                    bot.ledger.upsert_market(slug, "m1", "BTC-15M", "BTC", "15m", st_ms, en_ms, 50_000.0, True, now_ms)

                    oh = "0x" + "d9" * 32
                    bot.ledger.record_order_prepared(
                        order_hash=oh, salt=701, mode="live", strategy=STRATEGY_ID,
                        slug=slug, market_id="m1", spec_key="BTC-15M", asset="BTC", tf="15m",
                        start_ms=st_ms, side="up", price=0.60, shares=2.5, notional_u=1.50,
                        created_ms=now_ms - 800, expiry_ms=en_ms + 60_000, model_p_at_place=0.63,
                        edge_at_place_c=3.0, placed_bid=0.60, placed_ask=0.62, ctx_place_json="{}",
                    )
                    # Simulate a `spot_shield` cancel that previously failed and is now retrying after 50ms
                    bot.ledger.update_order(
                        oh, order_id="oid-retry-sh", status="cancelling",
                        cancel_sent_ms=now_ms - 50, cancel_source="spot_shield",
                        cancel_reason="币安急跳快撤", ctx_cancel_json='{"spot_mid":49990}',
                        now_ms=now_ms - 50,
                    )
                    bot._side_shield_cooldown_until_ms.clear()

                    async def _ok_rm(ids: list[str]) -> dict[str, list[str]]:
                        return {"removed": list(ids), "noop": []}

                    bot.api.remove_orders = _ok_rm  # type: ignore[method-assign]
                    await bot.step_keys(["BTC-15M"], allow_place=False, wait_submits=True)
                    after = bot.ledger.get_order(oh)
                    assert after is not None
                    self.assertEqual(after["status"], "cancelled_pending_check")
                    # Original shield source & ctx_cancel_json MUST survive retry, AND 500ms same-side cooldown MUST apply!
                    self.assertEqual(after["cancel_source"], "spot_shield")
                    self.assertEqual(after["ctx_cancel_json"], '{"spot_mid":49990}')
                    self.assertIn("up", bot._active_shield_blocked_sides("BTC-15M", bot.now_ms()))
                    self.assertNotIn("down", bot._active_shield_blocked_sides("BTC-15M", bot.now_ms()))
                finally:
                    bot.close()

        asyncio.run(_run())


class TestHotPathExpressOrder(unittest.TestCase):
    """Verify Express-First cancel/place wire dispatch beats SQLite commit, 0 SQLite SELECT in cancel claim, and EIP-712 ABI layout."""

    def test_cancel_http_enters_cancel_pool_before_sqlite_commit_and_phase3(self) -> None:
        import time
        import predict_client as pc

        async def _run() -> None:
            with tempfile.TemporaryDirectory() as td:
                cfg = _make_cfg(Path(td), {"MARKETS": "BTC-15M"})
                bot = V5ELiveBot(cfg)
                bot.mode = "live"
                bot.api.jwt = "warm.jwt.tok"
                bot.api.jwt_exp = int(time.time()) + 3600
                try:
                    st_ms = 1_700_000_100_000
                    en_ms = st_ms + 900_000
                    now_ms = st_ms + 200_000
                    bot.now_ms = lambda: now_ms  # type: ignore[method-assign]
                    spec = ALL_SPECS["BTC-15M"]
                    slug = spec.slug_of(st_ms)
                    ws = WindowState(spec=spec, start_ms=st_ms, end_ms=en_ms, slug=slug, line=50_000.0)
                    ws.book = OrderBook("m1", ((0.60, 100.0),), ((0.62, 100.0),), fetched_ms=now_ms, source="ws")
                    ws.l1_state.update(ws.book, now_ms)
                    bot.windows["BTC-15M"] = ws
                    bot.ledger.upsert_market(slug, "m1", "BTC-15M", "BTC", "15m", st_ms, en_ms, 50_000.0, True, now_ms)

                    oh = "0x" + "e1" * 32
                    bot.ledger.record_order_prepared(
                        order_hash=oh, salt=801, mode="live", strategy=STRATEGY_ID,
                        slug=slug, market_id="m1", spec_key="BTC-15M", asset="BTC", tf="15m",
                        start_ms=st_ms, side="up", price=0.60, shares=2.5, notional_u=1.50,
                        created_ms=now_ms - 20_000, expiry_ms=en_ms + 60_000, model_p_at_place=0.63,
                        edge_at_place_c=3.0, placed_bid=0.60, placed_ask=0.62, ctx_place_json="{}",
                    )
                    bot.ledger.update_order(oh, order_id="oid-exp-1", status="open", now_ms=now_ms - 19_900)

                    timeline: list[str] = []
                    get_order_calls_before_http = 0
                    http_dispatched = False

                    orig_get_order = bot.ledger.get_order
                    def _spy_get_order(h: str) -> dict[str, Any] | None:
                        nonlocal get_order_calls_before_http
                        if not http_dispatched:
                            get_order_calls_before_http += 1
                        return orig_get_order(h)

                    orig_persist = bot._persist_claimed_live_cancels
                    def _spy_persist(updates: Any, ts: int) -> None:
                        timeline.append("SQLITE_PERSIST")
                        return orig_persist(updates, ts)

                    orig_p3 = bot._prepare_phase3_entries_locked
                    def _spy_p3(*args: Any, **kwargs: Any) -> Any:
                        timeline.append("PHASE3")
                        return orig_p3(*args, **kwargs)

                    loop = asyncio.get_running_loop()
                    orig_run_in_exec = loop.run_in_executor
                    def _spy_run_in_exec(executor: Any, func: Any, *args: Any) -> Any:
                        nonlocal http_dispatched
                        if func is pc._http_sync:
                            http_dispatched = True
                            timeline.append("CANCEL_HTTP_SUBMITTED")
                        return orig_run_in_exec(executor, func, *args)

                    orig_http_sync = pc._http_sync
                    def _fake_http(url: str, payload: Any, *args: Any, **kwargs: Any) -> str:
                        time.sleep(0.015)
                        return '{"success":true,"removed":["oid-exp-1"],"noop":[]}'

                    bot.ledger.get_order = _spy_get_order  # type: ignore[method-assign]
                    bot._persist_claimed_live_cancels = _spy_persist  # type: ignore[method-assign]
                    bot._prepare_phase3_entries_locked = _spy_p3  # type: ignore[method-assign]
                    loop.run_in_executor = _spy_run_in_exec  # type: ignore[method-assign]
                    pc._http_sync = _fake_http
                    try:
                        await bot.step_keys(["BTC-15M"], allow_place=True, wait_submits=True)
                    finally:
                        pc._http_sync = orig_http_sync
                        loop.run_in_executor = orig_run_in_exec  # type: ignore[method-assign]

                    # 1) ZERO SQLite SELECTs happened before cancel HTTP entered `_cancel_pool`!
                    self.assertEqual(get_order_calls_before_http, 0)
                    # 2) Cancel HTTP entered `_cancel_pool` STRICTLY BEFORE SQLite commit & deferred Phase 3!
                    self.assertIn("CANCEL_HTTP_SUBMITTED", timeline)
                    self.assertIn("SQLITE_PERSIST", timeline)
                    self.assertLess(timeline.index("CANCEL_HTTP_SUBMITTED"), timeline.index("SQLITE_PERSIST"))
                    if "PHASE3" in timeline:
                        self.assertLess(timeline.index("CANCEL_HTTP_SUBMITTED"), timeline.index("PHASE3"))
                finally:
                    bot.close()

        asyncio.run(_run())

    def test_hash_cancel_enters_cancel_pool_before_sqlite_with_zero_selects(self) -> None:
        import time
        import predict_client as pc

        async def _run() -> None:
            with tempfile.TemporaryDirectory() as td:
                cfg = _make_cfg(Path(td), {"MARKETS": "BTC-15M"})
                bot = V5ELiveBot(cfg)
                bot.mode = "live"
                bot.api.jwt = "warm.jwt.tok"
                bot.api.jwt_exp = int(time.time()) + 3600
                try:
                    st_ms = 1_700_000_100_000
                    en_ms = st_ms + 900_000
                    now_ms = st_ms + 200_000
                    bot.now_ms = lambda: now_ms  # type: ignore[method-assign]
                    spec = ALL_SPECS["BTC-15M"]
                    slug = spec.slug_of(st_ms)
                    ws = WindowState(spec=spec, start_ms=st_ms, end_ms=en_ms, slug=slug, line=50_000.0)
                    ws.book = OrderBook("m1", ((0.60, 100.0),), ((0.62, 100.0),), fetched_ms=now_ms, source="ws")
                    ws.l1_state.update(ws.book, now_ms)
                    bot.windows["BTC-15M"] = ws
                    bot.ledger.upsert_market(slug, "m1", "BTC-15M", "BTC", "15m", st_ms, en_ms, 50_000.0, True, now_ms)

                    oh = "0x" + "e2" * 32
                    bot.ledger.record_order_prepared(
                        order_hash=oh, salt=802, mode="live", strategy=STRATEGY_ID,
                        slug=slug, market_id="m1", spec_key="BTC-15M", asset="BTC", tf="15m",
                        start_ms=st_ms, side="up", price=0.60, shares=2.5, notional_u=1.50,
                        created_ms=now_ms - 20_000, expiry_ms=en_ms + 60_000, model_p_at_place=0.63,
                        edge_at_place_c=3.0, placed_bid=0.60, placed_ask=0.62, ctx_place_json="{}",
                    )
                    bot._inflight_submit_hashes.add(oh)

                    timeline: list[str] = []
                    get_order_calls_before_http = 0
                    http_dispatched = False

                    orig_get_order = bot.ledger.get_order
                    def _spy_get_order(h: str) -> dict[str, Any] | None:
                        nonlocal get_order_calls_before_http
                        if not http_dispatched:
                            get_order_calls_before_http += 1
                        return orig_get_order(h)

                    orig_persist = bot._persist_claimed_live_cancels
                    def _spy_persist(updates: Any, ts: int) -> None:
                        timeline.append("SQLITE_PERSIST")
                        return orig_persist(updates, ts)

                    loop = asyncio.get_running_loop()
                    orig_run_in_exec = loop.run_in_executor
                    def _spy_run_in_exec(executor: Any, func: Any, *args: Any) -> Any:
                        nonlocal http_dispatched
                        if func is pc._http_sync:
                            http_dispatched = True
                            timeline.append("HASH_CANCEL_HTTP_SUBMITTED")
                        return orig_run_in_exec(executor, func, *args)

                    orig_http_sync = pc._http_sync
                    def _fake_http(url: str, payload: Any, *args: Any, **kwargs: Any) -> str:
                        time.sleep(0.015)
                        return f'{{"success":true,"removed":["{oh}"],"noop":[]}}'

                    bot.ledger.get_order = _spy_get_order  # type: ignore[method-assign]
                    bot._persist_claimed_live_cancels = _spy_persist  # type: ignore[method-assign]
                    loop.run_in_executor = _spy_run_in_exec  # type: ignore[method-assign]
                    pc._http_sync = _fake_http
                    try:
                        await bot.step_keys(["BTC-15M"], allow_place=False, wait_submits=True)
                    finally:
                        pc._http_sync = orig_http_sync
                        loop.run_in_executor = orig_run_in_exec  # type: ignore[method-assign]

                    self.assertEqual(get_order_calls_before_http, 0)
                    self.assertIn("HASH_CANCEL_HTTP_SUBMITTED", timeline)
                    self.assertIn("SQLITE_PERSIST", timeline)
                    self.assertLess(timeline.index("HASH_CANCEL_HTTP_SUBMITTED"), timeline.index("SQLITE_PERSIST"))
                finally:
                    bot.close()

        asyncio.run(_run())

    def test_place_http_enters_write_pool_before_sqlite_insert_and_instant_update_is_race_safe(self) -> None:
        import time
        import predict_client as pc
        from strategy_v5e import EntryIntent

        async def _run() -> None:
            with tempfile.TemporaryDirectory() as td:
                cfg = _make_cfg(Path(td), {"MARKETS": "BTC-15M"})
                bot = V5ELiveBot(cfg)
                bot.mode = "live"
                bot.api.jwt = "warm.jwt.tok"
                bot.api.jwt_exp = int(time.time()) + 3600
                try:
                    st_ms = 1_700_000_100_000
                    en_ms = st_ms + 900_000
                    now_ms = st_ms + 200_000
                    bot.now_ms = lambda: now_ms  # type: ignore[method-assign]
                    spec = ALL_SPECS["BTC-15M"]
                    slug = spec.slug_of(st_ms)
                    ws = WindowState(spec=spec, start_ms=st_ms, end_ms=en_ms, slug=slug, line=50_000.0)
                    ws.meta = MarketMeta(
                        market_id="m1", slug=slug, condition_id="0x" + "1" * 64, question="BTC",
                        status="OPEN", trading_status="OPEN", fee_bps=200, neg_risk=False,
                        yield_bearing=False, up_token="1", down_token="2", up_index_set=1,
                        down_index_set=2, up_is_first=True, start_price=50_000.0, resolved_outcome=None,
                        fetched_ms=now_ms,
                    )
                    ws.book = OrderBook("m1", ((0.63, 100.0),), ((0.65, 100.0),), fetched_ms=now_ms, source="ws")
                    ws.l1_state.update(ws.book, now_ms)
                    bot.windows["BTC-15M"] = ws
                    bot.ledger.upsert_market(slug, "m1", "BTC-15M", "BTC", "15m", st_ms, en_ms, 50_000.0, True, now_ms)

                    # Part A: Deferred insert + instant update_order race safety (e.g. instant WS rejectedPostOnly)
                    oh_race = "0x" + "f4" * 32
                    bot.ledger.record_order_prepared(
                        order_hash=oh_race, salt=901, mode="live", strategy=STRATEGY_ID,
                        slug=slug, market_id="m1", spec_key="BTC-15M", asset="BTC", tf="15m",
                        start_ms=st_ms, side="up", price=0.64, shares=2.5, notional_u=1.60,
                        created_ms=now_ms, expiry_ms=en_ms + 60_000, model_p_at_place=0.67,
                        edge_at_place_c=3.0, placed_bid=0.63, placed_ask=0.65, ctx_place_json="{}",
                        defer_db=True,
                    )
                    # Visible in RAM get_order() & active_orders() BEFORE SQLite INSERT!
                    self.assertIsNotNone(bot.ledger.get_order(oh_race))
                    self.assertEqual(len(bot.ledger.active_orders("live")), 1)
                    raw_cnt = bot.ledger.conn.execute("SELECT COUNT(*) FROM orders WHERE order_hash = ?", (oh_race,)).fetchone()[0]
                    self.assertEqual(raw_cnt, 0)
                    # Instant update_order auto-inserts row first so UPDATE lands cleanly!
                    bot.ledger.update_order(oh_race, status="rejected", cancel_source="post_only_reject", now_ms=now_ms + 5)
                    row_race = bot.ledger.get_order(oh_race)
                    assert row_race is not None
                    self.assertEqual(row_race["status"], "rejected")
                    self.assertEqual(bot.ledger.terminal_status_fast(oh_race), "rejected")
                    self.assertEqual(bot.ledger.flush_pending_order_inserts([oh_race]), 0)

                    # Part B: Live place dispatch order: POST /orders enters `_write_pool` BEFORE flush_pending_order_inserts!
                    oh_p = "0x" + "f5" * 32
                    intent = EntryIntent(
                        "BTC-15M", slug, "BTC", "15m", "up", 1, 0.64, 2.5, 1.60,
                        0.67, 3.0, 0.63, 0.65, 0.0, 1.0, "{}",
                    )
                    meta = {"price": 0.64, "shares": 2.5, "notional_usd": 1.60, "salt": 902, "expiration": en_ms // 1000 + 60}

                    def _fake_prep(_ws: Any, _it: Any, ts: int) -> Any:
                        bot.ledger.record_order_prepared(
                            order_hash=oh_p, salt=902, mode="live", strategy=STRATEGY_ID,
                            slug=slug, market_id="m1", spec_key="BTC-15M", asset="BTC", tf="15m",
                            start_ms=st_ms, side="up", price=0.64, shares=2.5, notional_u=1.60,
                            created_ms=ts, expiry_ms=en_ms + 60_000, model_p_at_place=0.67,
                            edge_at_place_c=3.0, placed_bid=0.63, placed_ask=0.65, ctx_place_json="{}",
                            defer_db=True,
                        )
                        return oh_p, {"data": {"order": {"hash": oh_p}}}, meta, intent, ws, ts

                    ctx_up = _make_ctx(slug=slug, start_ms=st_ms, end_ms=en_ms, now_ms=now_ms, spot_mid=50_050.0, up_bid=0.63, up_ask=0.65)
                    bot._build_market_context = lambda _w, _t, _r: ctx_up  # type: ignore[method-assign]
                    bot._prepare_live_order = _fake_prep  # type: ignore[method-assign]

                    timeline: list[str] = []
                    orig_flush = bot.ledger.flush_pending_order_inserts
                    def _spy_flush(hashes: Any = None) -> int:
                        timeline.append("SQLITE_PLACE_FLUSH")
                        return orig_flush(hashes)

                    loop = asyncio.get_running_loop()
                    orig_run_in_exec = loop.run_in_executor
                    def _spy_run_in_exec(executor: Any, func: Any, *args: Any) -> Any:
                        if func is pc._http_sync:
                            timeline.append("PLACE_HTTP_SUBMITTED")
                        return orig_run_in_exec(executor, func, *args)

                    orig_http_sync = pc._http_sync
                    def _fake_place_http(url: str, payload: Any, *args: Any, **kwargs: Any) -> str:
                        time.sleep(0.015)
                        return f'{{"success":true,"data":{{"orderId":"oid-place-1","orderHash":"{oh_p}","code":"OK"}}}}'

                    bot.ledger.flush_pending_order_inserts = _spy_flush  # type: ignore[method-assign]
                    loop.run_in_executor = _spy_run_in_exec  # type: ignore[method-assign]
                    pc._http_sync = _fake_place_http
                    try:
                        await bot.step_keys(["BTC-15M"], allow_place=True, wait_submits=True)
                    finally:
                        pc._http_sync = orig_http_sync
                        loop.run_in_executor = orig_run_in_exec  # type: ignore[method-assign]

                    self.assertIn("PLACE_HTTP_SUBMITTED", timeline)
                    self.assertIn("SQLITE_PLACE_FLUSH", timeline)
                    self.assertLess(timeline.index("PLACE_HTTP_SUBMITTED"), timeline.index("SQLITE_PLACE_FLUSH"))
                    row_p = bot.ledger.get_order(oh_p)
                    assert row_p is not None
                    self.assertEqual(row_p["status"], "open")
                    self.assertEqual(row_p["order_id"], "oid-place-1")
                finally:
                    bot.close()

        asyncio.run(_run())

    def test_eip712_fast_abi_word_encoder_exact_layout(self) -> None:
        from predict_client import ZERO_ADDRESS, _eip712_addr, _eip712_u256, _encode_order_struct_payload

        th = bytes(range(32))
        maker = "0x1111111111111111111111111111111111111111"
        order = {
            "salt": "42",
            "maker": maker,
            "signer": "0X2222222222222222222222222222222222222222",
            "taker": ZERO_ADDRESS,
            "tokenId": str(10**30 + 7),
            "makerAmount": str(1_600_000_000_000_000_000),
            "takerAmount": str(2_500_000_000_000_000_000),
            "expiration": "1800000000",
            "nonce": "0",
            "feeRateBps": "200",
            "side": 0,
            "signatureType": 0,
        }
        buf = _encode_order_struct_payload(th, order)
        # 1 typehash + 12 static 32-byte words = 416 bytes exact
        self.assertEqual(len(buf), 13 * 32)
        self.assertEqual(buf[:32], th)
        self.assertEqual(int.from_bytes(buf[32:64], "big"), 42)
        self.assertEqual(buf[64:76], b"\x00" * 12)
        self.assertEqual(buf[76:96], bytes.fromhex("11" * 20))
        self.assertEqual(buf[108:128], bytes.fromhex("22" * 20))
        self.assertEqual(buf[128:160], b"\x00" * 32)
        self.assertEqual(int.from_bytes(buf[160:192], "big"), 10**30 + 7)
        self.assertEqual(int.from_bytes(buf[320:352], "big"), 200)
        self.assertEqual(int.from_bytes(buf[352:384], "big"), 0)
        self.assertEqual(int.from_bytes(buf[384:416], "big"), 0)
        with self.assertRaises(ValueError):
            _eip712_u256(-1)
        with self.assertRaises(ValueError):
            _eip712_addr("0x1234")

        # Verify _eth_deps() preserves 6-tuple contract expected by chain_ops.py
        import ast
        tree = ast.parse((ROOT / "predict_client.py").read_text(encoding="utf-8"))
        fn = next(n for n in tree.body if isinstance(n, ast.FunctionDef) and n.name == "_eth_deps")
        tuples = [n for n in ast.walk(fn) if isinstance(n, ast.Assign) and isinstance(n.value, ast.Tuple)]
        self.assertTrue(tuples)
        self.assertEqual(len(tuples[-1].value.elts), 6)


class TestParallelPlaceCancelAndQueueTop(unittest.TestCase):
    def test_strict_three_lane_pool_isolation(self) -> None:
        """POST /orders -> _write_pool ONLY; priority GET reconcile -> _read_pool ONLY; cancel -> _cancel_pool ONLY."""
        import threading
        import time
        import predict_client as pc
        from predict_client import PredictApi

        async def _run() -> None:
            api = PredictApi("https://api.predict.fun/v1", api_key="k")
            api.jwt = "jwt-ok"
            api.jwt_exp = int(time.time()) + 3600
            seen_threads: dict[str, list[str]] = {"place": [], "reconcile": [], "cancel": []}
            place_barrier = threading.Barrier(2, timeout=2.0)
            orig_http = pc._http_sync

            def _fake_http(url: str, payload: Any, *_args: Any, **_kw: Any) -> str:
                tname = threading.current_thread().name
                if url.endswith("/orders") and payload is not None:
                    seen_threads["place"].append(tname)
                    # Proves 2 concurrent POST /orders truly execute in parallel on separate _write_pool threads!
                    place_barrier.wait()
                    return '{"success":true,"data":{"orderId":"oid-p","hash":"0x1"}}'
                if "/orders/remove" in url:
                    seen_threads["cancel"].append(tname)
                    return '{"success":true,"data":{"removed":["oid-1"],"noop":[]}}'
                if "/orders/0x" in url:
                    seen_threads["reconcile"].append(tname)
                    return '{"success":true,"data":{"id":"oid-1","status":"OPEN"}}'
                return '{"success":true,"data":{}}'

            pc._http_sync = _fake_http
            try:
                await asyncio.gather(
                    api.create_order({"data": {"x": 1}}),
                    api.create_order({"data": {"x": 2}}),
                    api.get_order_by_hash("0x" + "a" * 64, priority=True, timeout=0.5),
                    api.remove_orders(["oid-1"]),
                    api.remove_orders_by_hash(["0x" + "b" * 64]),
                )
            finally:
                pc._http_sync = orig_http
                api.close()

            self.assertEqual(len(seen_threads["place"]), 2)
            self.assertTrue(all(n.startswith("v5e-write") for n in seen_threads["place"]), seen_threads)
            self.assertEqual(len(seen_threads["reconcile"]), 1)
            self.assertTrue(seen_threads["reconcile"][0].startswith("v5e-read"), seen_threads)
            self.assertEqual(len(seen_threads["cancel"]), 2)
            self.assertTrue(all(n.startswith("v5e-cancel") for n in seen_threads["cancel"]), seen_threads)

        asyncio.run(_run())

    def test_plus1c_pull_relaxation_and_book_shield_separation(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            cfg = _make_cfg(Path(td), {"MARKETS": "BTC-15M"})
            now_ms = 1_700_000_300_000

            # 1) Entry L1 pull relaxation: at 50% pull (>25%, <=65%):
            #    - +1c queue-top entry (p_up=0.630 -> 61c > bid 60c) PASSES!
            #    - at_bid entry (p_up=0.618 -> 60c == bid 60c) STILL BLOCKED (>25%)!
            st50 = L1PullState()
            st50.update(OrderBook("m1", ((0.60, 200.0),), ((0.62, 100.0),), now_ms - 300, "ws"), now_ms - 300)
            ctx50 = _make_ctx(now_ms=now_ms, up_bid=0.60, up_ask=0.62, up_bid_sz=100.0, l1_state=st50, xex_lead_bps=0.2)
            st50.update(ctx50.book, now_ms)  # type: ignore[arg-type]

            it_p1, note_p1 = evaluate_v5e_entry(
                cfg, ctx50, now_ms, market_fill_count=0, market_risk_usd=0.0, slot_risk_usd=0.0,
                unsettled_risk_usd=0.0, cum_realized_pnl=0.0, p_up=0.630,
            )
            self.assertIsNotNone(it_p1, note_p1)
            assert it_p1 is not None
            self.assertAlmostEqual(it_p1.price, 0.61)

            it_ab, note_ab = evaluate_v5e_entry(
                cfg, ctx50, now_ms, market_fill_count=0, market_risk_usd=0.0, slot_risk_usd=0.0,
                unsettled_risk_usd=0.0, cum_realized_pnl=0.0, p_up=0.612,
            )
            self.assertIsNone(it_ab)
            self.assertIn("买一抽梯", note_ab)

            # At 70% pull (>65%), even +1c entry is blocked!
            st70 = L1PullState()
            st70.update(OrderBook("m1", ((0.60, 200.0),), ((0.62, 60.0),), now_ms - 300, "ws"), now_ms - 300)
            ctx70 = _make_ctx(now_ms=now_ms, up_bid=0.60, up_ask=0.62, up_bid_sz=60.0, up_ask_sz=60.0, l1_state=st70, xex_lead_bps=0.2)
            st70.update(ctx70.book, now_ms)  # type: ignore[arg-type]
            it_p1_hi, note_p1_hi = evaluate_v5e_entry(
                cfg, ctx70, now_ms, market_fill_count=0, market_risk_usd=0.0, slot_risk_usd=0.0,
                unsettled_risk_usd=0.0, cum_realized_pnl=0.0, p_up=0.630,
            )
            self.assertIsNone(it_p1_hi)
            self.assertIn("65%", note_p1_hi)

            # 2) Resting book_shield separation: 75% pull (peak=600 -> 150 shares left), calm spot:
            st_rest = L1PullState()
            st_rest.update(OrderBook("m1", ((0.61, 600.0),), ((0.62, 100.0),), now_ms - 300, "ws"), now_ms - 300)
            ctx_calm = _make_ctx(
                now_ms=now_ms, spot_mid=50_050.0, up_bid=0.61, up_ask=0.62, up_bid_sz=150.0,
                l1_state=st_rest, xex_lead_bps=0.1, perp_lead_bps=0.1, mom_3s_bps=0.0,
            )
            st_rest.update(ctx_calm.book, now_ms)  # type: ignore[arg-type]
            place_ctx = json.dumps({"p_spot": 0.63, "spot_mid": 50_050.0, "perp_lead": 0.1, "xex": 0.1})

            ord_atbid = {
                "slug": ctx_calm.slug, "side": "up", "price": 0.61, "placed_bid": 0.61, "shares": 2.5,
                "created_ms": now_ms - 1_000, "model_p_at_place": 0.63, "ctx_place_json": place_ctx,
            }
            ord_p1 = {**ord_atbid, "placed_bid": 0.60}

            # at_bid STILL triggers book_shield immediately!
            sig_ab = evaluate_v5e_cancel(ord_atbid, ctx_calm, now_ms, 0.63, is_book_event=True)
            self.assertIsNotNone(sig_ab)
            assert sig_ab is not None
            self.assertEqual(sig_ab.source, "book_shield")

            # +1c queue-top with calm spot & 150 shares remaining MUST NOT false-kill!
            self.assertIsNone(evaluate_v5e_cancel(ord_p1, ctx_calm, now_ms, 0.63, is_book_event=True))

            # +1c queue-top when residual depth truly drained (20 <= max(30, 5*2.5)) -> FIRES book_shield!
            ctx_thin = _make_ctx(
                now_ms=now_ms, spot_mid=50_050.0, up_bid=0.61, up_ask=0.62, up_bid_sz=20.0,
                l1_state=st_rest, xex_lead_bps=0.1, perp_lead_bps=0.1, mom_3s_bps=0.0,
            )
            st_rest.update(ctx_thin.book, now_ms)  # type: ignore[arg-type]
            sig_thin = evaluate_v5e_cancel(ord_p1, ctx_thin, now_ms, 0.63, is_book_event=True)
            self.assertIsNotNone(sig_thin)
            assert sig_thin is not None
            self.assertEqual(sig_thin.source, "book_shield")

            # +1c queue-top when external spot weakens (-0.3bp <= -0.2bp) even with 150 shares -> FIRES book_shield!
            st_ext = L1PullState()
            st_ext.update(OrderBook("m1", ((0.61, 600.0),), ((0.62, 100.0),), now_ms - 300, "ws"), now_ms - 300)
            ctx_ext = _make_ctx(
                now_ms=now_ms, spot_mid=50_048.5, up_bid=0.61, up_ask=0.62, up_bid_sz=150.0,
                l1_state=st_ext, xex_lead_bps=0.1, perp_lead_bps=0.1, mom_3s_bps=0.0,
            )
            st_ext.update(ctx_ext.book, now_ms)  # type: ignore[arg-type]
            sig_ext = evaluate_v5e_cancel(ord_p1, ctx_ext, now_ms, 0.63, is_book_event=True)
            self.assertIsNotNone(sig_ext)
            assert sig_ext is not None
            self.assertEqual(sig_ext.source, "book_shield")

    def test_bid2_350ms_flash_grace_and_leapfrog_only_to_sb_plus_1c(self) -> None:
        now_ms = 1_700_000_300_000
        ord_p1 = {
            "slug": "btc-updown-15m-1700000100", "side": "up", "price": 0.60, "placed_bid": 0.59, "shares": 2.5,
            "created_ms": now_ms - 1_000, "model_p_at_place": 0.62,
            "ctx_place_json": json.dumps({"p_spot": 0.62, "spot_mid": 50_050.0, "perp_lead": 0.1, "xex": 0.1}),
        }
        # Competitor outbids to 61c (book 61/62c, thick 400 shares), model only supports 61c (p=0.630 -> 62c edge 1.0c < 1.8c):
        ctx_b2 = _make_ctx(
            now_ms=now_ms, spot_mid=50_050.0, up_bid=0.61, up_ask=0.62, up_bid_sz=400.0,
            xex_lead_bps=0.1, perp_lead_bps=0.1, mom_3s_bps=0.0,
        )
        # 1) On healthy perp OBI (+0.2): survives +350ms (<= 1500ms healthy grace), then cancels cleanly at +1500ms!
        self.assertIsNone(
            evaluate_v5e_cancel(ord_p1, ctx_b2, now_ms, 0.630, is_book_event=True, bid2_since_ms=now_ms - 100)
        )
        self.assertIsNone(
            evaluate_v5e_cancel(ord_p1, ctx_b2, now_ms, 0.630, is_book_event=False, bid2_since_ms=now_ms - 350)
        )
        sig_b2 = evaluate_v5e_cancel(ord_p1, ctx_b2, now_ms, 0.630, is_book_event=False, bid2_since_ms=now_ms - 1_500)
        self.assertIsNotNone(sig_b2)
        assert sig_b2 is not None
        self.assertEqual(sig_b2.source, "drift")
        self.assertIn("买二滞留超时", sig_b2.reason)

        # 2) On bearish perp OBI (-0.40 <= -0.35): tightens back to 350ms fast bid2 cancel!
        ctx_b2_adv = _make_ctx(
            now_ms=now_ms, spot_mid=50_050.0, up_bid=0.61, up_ask=0.62, up_bid_sz=400.0,
            xex_lead_bps=0.1, perp_lead_bps=0.1, perp_obi_5=-0.40, mom_3s_bps=0.0,
        )
        sig_b2_adv = evaluate_v5e_cancel(ord_p1, ctx_b2_adv, now_ms, 0.630, is_book_event=False, bid2_since_ms=now_ms - 350)
        self.assertIsNotNone(sig_b2_adv)
        assert sig_b2_adv is not None
        self.assertEqual(sig_b2_adv.source, "drift")
        self.assertIn("350ms", sig_b2_adv.reason)

        # 3) Even at +50ms (< 350ms), if model supports sb+1c (62c, p=0.642 -> 2.2c >= 1.8c) & rush_impulse >=1.5bp:
        #    IMMEDIATELY leapfrogs straight to 62c (replace_price=0.62, NOT 61c)!
        ctx_leap = _make_ctx(
            now_ms=now_ms, spot_mid=50_050.0, up_bid=0.61, up_ask=0.62, up_bid_sz=400.0,
            xex_lead_bps=1.8, perp_lead_bps=1.8, mom_3s_bps=0.5,
        )
        sig_leap = evaluate_v5e_cancel(ord_p1, ctx_leap, now_ms, 0.642, is_book_event=False, bid2_since_ms=now_ms - 50)
        self.assertIsNotNone(sig_leap)
        assert sig_leap is not None
        self.assertEqual(sig_leap.source, "chase_top")
        self.assertAlmostEqual(sig_leap.replace_price or 0.0, 0.62)

        # 4) Even at +50ms (< 350ms), spot_shield still fires at 0ms!
        ctx_dump = _make_ctx(
            now_ms=now_ms, spot_mid=50_040.0, up_bid=0.61, up_ask=0.62, up_bid_sz=400.0,
            xex_lead_bps=0.0, perp_lead_bps=0.0, mom_3s_bps=-2.5,
        )
        sig_dump = evaluate_v5e_cancel(ord_p1, ctx_dump, now_ms, 0.630, is_book_event=False, bid2_since_ms=now_ms - 50)
        self.assertIsNotNone(sig_dump)
        assert sig_dump is not None
        self.assertEqual(sig_dump.source, "spot_shield")

    def test_place_then_cancel_accept_reject_fallback_risk_and_parallel_shield_cancel(self) -> None:
        from feeds import SpotTick
        from pricing_v5e import MultiScaleVol

        class _StubWallet:
            maker = "0x" + "1" * 40
            signer = "0x" + "1" * 40
            chain_id = 56
            predict_account = ""

            def __init__(self) -> None:
                self._n = 0

            def sign_order(self, _order: dict[str, Any], _neg: bool, _yb: bool) -> tuple[str, str]:
                self._n += 1
                return f"0x{self._n:064x}", "0x" + "a" * 130

        async def _run() -> None:
            with tempfile.TemporaryDirectory() as td:
                cfg = _make_cfg(Path(td), {"MARKETS": "BTC-15M", "BTC_MAX_FILLS": "2", "BTC_ORDER_USD": "1.50"})
                bot = V5ELiveBot(cfg)
                bot.mode = "live"
                bot.wallet = _StubWallet()  # type: ignore[assignment]
                bot.predict_ws.connected = True
                bot.predict_ws.wallet_jwt = "jwt-live"
                bot.REPLACE_CONFIRM_FALLBACK_MS = 80
                try:
                    t0 = 1_700_000_300_000
                    bot.now_ms = lambda: t0  # type: ignore[method-assign]
                    spec = ALL_SPECS["BTC-15M"]
                    st_ms, en_ms = spec.current_window(t0)
                    slug = spec.slug_of(st_ms)
                    ws_st = WindowState(
                        spec=spec, start_ms=st_ms, end_ms=en_ms, slug=slug,
                        meta=MarketMeta(
                            market_id="m-ptc", slug=slug, condition_id="0x1", question="BTC 15m",
                            status="OPEN", trading_status="OPEN", fee_bps=200, neg_risk=False,
                            yield_bearing=True, up_token="111", down_token="222",
                            up_index_set=1, down_index_set=2, up_is_first=True,
                            start_price=50_000.0, resolved_outcome=None, fetched_ms=t0,
                        ),
                        line=50_000.0, line_is_oracle=True,
                    )
                    ws_st.book = OrderBook("m-ptc", ((0.60, 200.0),), ((0.61, 200.0),), t0, "ws")
                    ws_st.l1_state.update(ws_st.book, t0)
                    bot.windows["BTC-15M"] = ws_st
                    bot.market_id_to_key["m-ptc"] = "BTC-15M"
                    bot.ledger.upsert_market(slug, "m-ptc", "BTC-15M", "BTC", "15m", st_ms, en_ms, 50_000.0, True, t0)

                    # Seed feeds so p_up ~ 0.629 (Mod-Mid=+2.4c<=3.5c, supports 61c rush_impulse from 60c at_bid!)
                    bot.spot.ticks["BTCUSDT"] = SpotTick("BTCUSDT", 50_038.0, 50_038.0, 50_038.0, t0)
                    bot.perp.ticks["BTCUSDT"] = SpotTick("BTCUSDT", 50_049.0, 50_049.0, 50_049.0, t0)
                    bot.perp._basis_ema["BTCUSDT"] = (0.0, t0)
                    bot.vol_multi["BTCUSDT"] = MultiScaleVol(0.55, 0.55, 0.55, 0.55)
                    bot.deribit.quotes["BTC"] = type("Q", (), {"atm_iv": 0.60, "ts_ms": t0})()  # type: ignore[assignment]
                    bot.deribit.quotes["ETH"] = type("Q", (), {"atm_iv": 0.60, "ts_ms": t0})()  # type: ignore[assignment]

                    # Seed existing OPEN at_bid order at 60c:
                    oh_old = "0x" + "f" * 64
                    bot.ledger.record_order_prepared(
                        order_hash=oh_old, salt=1, mode="live", strategy=STRATEGY_ID, slug=slug,
                        market_id="m-ptc", spec_key="BTC-15M", asset="BTC", tf="15m", start_ms=st_ms,
                        side="up", price=0.60, shares=2.5, notional_u=1.50, created_ms=t0 - 1_000,
                        expiry_ms=en_ms + 60_000, model_p_at_place=0.62, edge_at_place_c=2.0,
                        placed_bid=0.60, placed_ask=0.61,
                        ctx_place_json=json.dumps({"p_spot": 0.62, "spot_mid": 50_038.0, "perp_lead": 0.1, "xex": 0.1}),
                    )
                    bot.ledger.update_order(oh_old, order_id="oid-old", status="open", now_ms=t0 - 1_000)
                    bot._refresh_active_keys()

                    created_calls: list[dict[str, Any]] = []
                    removed_oids: list[list[str]] = []
                    removed_hashes: list[list[str]] = []
                    oid_seq = [100]

                    async def _fake_create(body: dict[str, Any], before_send: Any = None) -> dict[str, str]:
                        oid_seq[0] += 1
                        created_calls.append(body)
                        h = str(body["data"]["order"]["hash"]).lower()
                        return {"order_id": f"oid-new-{oid_seq[0]}", "hash": h, "code": "OK"}

                    async def _fake_rm_oids(ids: list[str]) -> dict[str, list[str]]:
                        removed_oids.append(list(ids))
                        return {"removed": list(ids), "noop": []}

                    async def _fake_rm_hashes(hashes: list[str]) -> dict[str, list[str]]:
                        removed_hashes.append(list(hashes))
                        return {"removed": list(hashes), "noop": []}

                    bot.api.create_order = _fake_create  # type: ignore[method-assign]
                    bot.api.remove_orders = _fake_rm_oids  # type: ignore[method-assign]
                    bot.api.remove_orders_by_hash = _fake_rm_hashes  # type: ignore[method-assign]

                    # --- Case A: Place-Then-Cancel probe gets async WS rejectedPostOnly -> old 60c NEVER cancelled! ---
                    await bot.step_keys(["BTC-15M"], allow_place=True, wait_submits=True)
                    self.assertEqual(len(created_calls), 1)
                    self.assertEqual(removed_oids, [])  # Old order NOT cancelled before WS verdict!
                    nh1 = str(created_calls[0]["data"]["order"]["hash"]).lower()
                    self.assertIn(nh1, bot._replace_old_by_new)
                    self.assertIn(oh_old, bot._replacing_old_hashes)

                    # Async Wallet WS rejectedPostOnly arrives -> cancels timer, keeps old 60c intact!
                    bot._on_wallet_event(
                        {"type": "orderNotAccepted", "orderHash": nh1, "orderId": "oid-new-101", "reason": "rejectedPostOnly"},
                        t0 + 40,
                    )
                    await asyncio.sleep(0.10)  # Past 80ms fallback -> MUST STILL NOT cancel old 60c!
                    self.assertEqual(removed_oids, [])
                    self.assertEqual(bot.ledger.get_order(oh_old)["status"], "open")  # type: ignore[index]
                    self.assertNotIn(oh_old, bot._replacing_old_hashes)

                    # --- Case B: Clear wall -> next Place-Then-Cancel gets Wallet WS orderAccepted -> cancels old 60c at 0ms! ---
                    bot._post_only_wall.clear()
                    await bot.step_keys(["BTC-15M"], allow_place=True, wait_submits=True)
                    self.assertEqual(len(created_calls), 2)
                    nh2 = str(created_calls[1]["data"]["order"]["hash"]).lower()
                    self.assertEqual(removed_oids, [])
                    bot._on_wallet_event({"type": "orderAccepted", "orderHash": nh2, "orderId": "oid-new-102"}, t0 + 120)
                    if bot._inflight_cancels:
                        await asyncio.gather(*list(bot._inflight_cancels), return_exceptions=True)
                    self.assertEqual(removed_oids, [["oid-old"]])
                    self.assertEqual(bot.ledger.get_order(oh_old)["status"], "cancelled_pending_check")  # type: ignore[index]

                    # --- Case C: Fallback timer (80ms) fires if Wallet WS drops orderAccepted! ---
                    removed_oids.clear()
                    bot.ledger.update_order(nh2, status="cancelled", final_checked_ms=t0 + 150)
                    oh_old2 = "0x" + "e" * 64
                    bot.ledger.record_order_prepared(
                        order_hash=oh_old2, salt=2, mode="live", strategy=STRATEGY_ID, slug=slug,
                        market_id="m-ptc", spec_key="BTC-15M", asset="BTC", tf="15m", start_ms=st_ms,
                        side="up", price=0.60, shares=2.5, notional_u=1.50, created_ms=t0 - 1_000,
                        expiry_ms=en_ms + 60_000, model_p_at_place=0.62, edge_at_place_c=2.0,
                        placed_bid=0.60, placed_ask=0.61,
                        ctx_place_json=json.dumps({"p_spot": 0.62, "spot_mid": 50_038.0, "perp_lead": 0.1, "xex": 0.1}),
                    )
                    bot.ledger.update_order(oh_old2, order_id="oid-old2", status="open", now_ms=t0 - 1_000)
                    bot._refresh_active_keys()
                    await bot.step_keys(["BTC-15M"], allow_place=True, wait_submits=True)
                    self.assertEqual(removed_oids, [])
                    await asyncio.sleep(0.11)  # > 80ms fallback
                    if bot._inflight_cancels:
                        await asyncio.gather(*list(bot._inflight_cancels), return_exceptions=True)
                    self.assertEqual(removed_oids, [["oid-old2"]])

                    # --- Case D: Final fill slot (1/2 filled) disables Place-Then-Cancel & falls back to safe serial cancel! ---
                    removed_oids.clear()
                    seq_d: list[str] = []
                    nh3 = str(created_calls[-1]["data"]["order"]["hash"]).lower()
                    bot.ledger.update_order(nh3, status="cancelled", final_checked_ms=t0 + 200)
                    bot.ledger.record_fill(
                        order_hash="0x" + "7" * 64, order_id="oid-fill-1", mode="live", strategy=STRATEGY_ID,
                        slug=slug, spec_key="BTC-15M", asset="BTC", tf="15m", side="up", fill_ms=t0 - 5_000,
                        shares=2.5, price=0.60, source="test",
                        place_rtt_ms=50, fill_book_mid=0.605, ctx_json="{}",
                    )
                    oh_old3 = "0x" + "d" * 64
                    bot.ledger.record_order_prepared(
                        order_hash=oh_old3, salt=3, mode="live", strategy=STRATEGY_ID, slug=slug,
                        market_id="m-ptc", spec_key="BTC-15M", asset="BTC", tf="15m", start_ms=st_ms,
                        side="up", price=0.60, shares=2.5, notional_u=1.50, created_ms=t0 - 1_000,
                        expiry_ms=en_ms + 60_000, model_p_at_place=0.62, edge_at_place_c=2.0,
                        placed_bid=0.60, placed_ask=0.61,
                        ctx_place_json=json.dumps({"p_spot": 0.62, "spot_mid": 50_038.0, "perp_lead": 0.1, "xex": 0.1}),
                    )
                    bot.ledger.update_order(oh_old3, order_id="oid-old3", status="open", now_ms=t0 - 1_000)
                    bot._refresh_active_keys()

                    async def _seq_create(body: dict[str, Any], before_send: Any = None) -> dict[str, str]:
                        seq_d.append("create")
                        return await _fake_create(body, before_send=before_send)

                    async def _seq_rm(ids: list[str]) -> dict[str, list[str]]:
                        seq_d.append(f"cancel:{','.join(ids)}")
                        return await _fake_rm_oids(ids)

                    bot.api.create_order = _seq_create  # type: ignore[method-assign]
                    bot.api.remove_orders = _seq_rm  # type: ignore[method-assign]
                    await bot.step_keys(["BTC-15M"], allow_place=True, wait_submits=True)
                    # Serial cancel MUST finish BEFORE new order creation (zero overlap, _replace_old_by_new empty!)
                    self.assertEqual(seq_d, ["cancel:oid-old3", "create"])
                    self.assertEqual(bot._replace_old_by_new, {})
                    self.assertEqual(bot._replacing_old_hashes, set())

                    # --- Case E: Parallel oid + hash cancel dispatch (neither blocks the other!) ---
                    ev_oid_started = asyncio.Event()
                    ev_hash_started = asyncio.Event()

                    async def _barrier_rm_oids(ids: list[str]) -> dict[str, list[str]]:
                        ev_oid_started.set()
                        await asyncio.wait_for(ev_hash_started.wait(), timeout=1.0)
                        return {"removed": list(ids), "noop": []}

                    async def _barrier_rm_hashes(hashes: list[str]) -> dict[str, list[str]]:
                        ev_hash_started.set()
                        await asyncio.wait_for(ev_oid_started.wait(), timeout=1.0)
                        return {"removed": list(hashes), "noop": []}

                    bot.api.remove_orders = _barrier_rm_oids  # type: ignore[method-assign]
                    bot.api.remove_orders_by_hash = _barrier_rm_hashes  # type: ignore[method-assign]
                    oh_a = "0x" + "5" * 64
                    oh_b = "0x" + "6" * 64
                    bot.ledger.record_order_prepared(
                        order_hash=oh_a, salt=4, mode="live", strategy=STRATEGY_ID, slug=slug,
                        market_id="m-ptc", spec_key="BTC-15M", asset="BTC", tf="15m", start_ms=st_ms,
                        side="up", price=0.60, shares=2.5, notional_u=1.50, created_ms=t0,
                        expiry_ms=en_ms + 60_000, model_p_at_place=0.62, edge_at_place_c=2.0,
                        placed_bid=0.60, placed_ask=0.61, ctx_place_json="{}",
                    )
                    bot.ledger.update_order(oh_a, order_id="oid-par-a", status="open", now_ms=t0)
                    bot.ledger.record_order_prepared(
                        order_hash=oh_b, salt=5, mode="live", strategy=STRATEGY_ID, slug=slug,
                        market_id="m-ptc", spec_key="BTC-15M", asset="BTC", tf="15m", start_ms=st_ms,
                        side="up", price=0.61, shares=2.5, notional_u=1.525, created_ms=t0,
                        expiry_ms=en_ms + 60_000, model_p_at_place=0.63, edge_at_place_c=2.0,
                        placed_bid=0.60, placed_ask=0.61, ctx_place_json="{}",
                    )
                    bot._inflight_submit_hashes.add(oh_b)
                    # If sequential, this would deadlock and timeout! Passing proves TRUE parallel execution!
                    await bot._execute_live_cancels_http(
                        [(dict(bot.ledger.get_order(oh_a)), "spot_shield", "急跌", None)],  # type: ignore[arg-type]
                        [(dict(bot.ledger.get_order(oh_b)), "spot_shield", "急跌", None)],  # type: ignore[arg-type]
                        t0 + 300,
                    )
                    self.assertTrue(ev_oid_started.is_set() and ev_hash_started.is_set())
                finally:
                    bot.close()

        asyncio.run(_run())


class TestMarkoutShieldAndHygieneUpgrades(unittest.TestCase):
    def test_item1_ofi_1s_and_perp_shield_solo_obi_hysteresis(self) -> None:
        from feeds import DepthFlowTracker

        # 1) DepthFlowTracker computes 1s OFI independently from 5s OFI (reversals not blocked by old 3s rally!)
        tr = DepthFlowTracker(["BTCUSDT"], ofi_prior_usd=100_000.0)
        t0 = 1_700_000_000_000
        tr.on_depth("BTCUSDT", [[50000.0, 2.0]], [[50001.0, 2.0]], t0)
        # Strong buy wave at t0 + 100ms
        tr.on_depth("BTCUSDT", [[50000.0, 12.0]], [[50001.0, 1.0]], t0 + 100)
        # Reversal sell wave 2.5s later -> 5s OFI still positive, 1s OFI flips sharply negative!
        m_rev = tr.on_depth("BTCUSDT", [[50000.0, 8.0]], [[50001.0, 5.0]], t0 + 2_600)
        assert m_rev is not None
        self.assertIsNotNone(m_rev.ofi_5s)
        self.assertIsNotNone(m_rev.ofi_1s)
        assert m_rev.ofi_5s is not None and m_rev.ofi_1s is not None
        self.assertGreater(m_rev.ofi_5s, 0.0)
        self.assertLess(m_rev.ofi_1s, -0.25)

        # 2) Cancel shield: solo p_obi5 <= -0.75 fires EVEN with positive p_ofi5=+0.50!
        now_ms = 1_700_000_300_000
        ord_up = {
            "slug": "btc-updown-15m-1700000100", "side": "up", "price": 0.61, "placed_bid": 0.60, "shares": 2.5,
            "created_ms": now_ms - 1_000, "model_p_at_place": 0.63,
            "ctx_place_json": json.dumps({"p_spot": 0.63, "spot_mid": 50_050.0, "perp_lead": 0.1, "xex": 0.1}),
        }
        ctx_solo = _make_ctx(
            now_ms=now_ms, spot_mid=50_050.0, up_bid=0.61, up_ask=0.62,
            perp_obi_5=-0.76, perp_ofi_5s=0.50, perp_ofi_1s=0.10, xex_lead_bps=0.1, perp_lead_bps=0.1, mom_3s_bps=0.0,
        )
        sig_solo = evaluate_v5e_cancel(ord_up, ctx_solo, now_ms, 0.63, is_book_event=False)
        self.assertIsNotNone(sig_solo)
        assert sig_solo is not None
        self.assertEqual(sig_solo.source, "perp_shield")

        # 3) Cancel shield: p_obi5 <= -0.60 AND p_ofi1s <= -0.25 fires EVEN with positive p_ofi5=+0.40!
        ctx_1s = _make_ctx(
            now_ms=now_ms, spot_mid=50_050.0, up_bid=0.61, up_ask=0.62,
            perp_obi_5=-0.62, perp_ofi_5s=0.40, perp_ofi_1s=-0.28, xex_lead_bps=0.1, perp_lead_bps=0.1, mom_3s_bps=0.0,
        )
        sig_1s = evaluate_v5e_cancel(ord_up, ctx_1s, now_ms, 0.63, is_book_event=False)
        self.assertIsNotNone(sig_1s)
        assert sig_1s is not None
        self.assertEqual(sig_1s.source, "perp_shield")

        # 4) Entry hysteresis: solo p_obi5 <= -0.55 blocked; (-0.46, ofi_1s=-0.22) blocked; (-0.50, ofi_1s=+0.10) allowed!
        with tempfile.TemporaryDirectory() as td:
            cfg = _make_cfg(Path(td), {"MARKETS": "BTC-15M", "REQUIRE_TOP_IMPROVE": "true"})
            ctx_blk_solo = _make_ctx(
                now_ms=now_ms, up_bid=0.60, up_ask=0.62, perp_obi_5=-0.56, perp_ofi_5s=0.40, perp_ofi_1s=0.10,
            )
            it_bs, note_bs = evaluate_v5e_entry(
                cfg, ctx_blk_solo, now_ms, market_fill_count=0, market_risk_usd=0.0, slot_risk_usd=0.0,
                unsettled_risk_usd=0.0, cum_realized_pnl=0.0, p_up=0.63,
            )
            self.assertIsNone(it_bs)
            self.assertIn("永续五档偏空", note_bs)

            ctx_blk_1s = _make_ctx(
                now_ms=now_ms, up_bid=0.60, up_ask=0.62, perp_obi_5=-0.46, perp_ofi_5s=0.40, perp_ofi_1s=-0.22,
            )
            it_b1, note_b1 = evaluate_v5e_entry(
                cfg, ctx_blk_1s, now_ms, market_fill_count=0, market_risk_usd=0.0, slot_risk_usd=0.0,
                unsettled_risk_usd=0.0, cum_realized_pnl=0.0, p_up=0.63,
            )
            self.assertIsNone(it_b1)
            self.assertIn("1sOFI逆向", note_b1)

            ctx_ok = _make_ctx(
                now_ms=now_ms, up_bid=0.60, up_ask=0.62, perp_obi_5=-0.50, perp_ofi_5s=0.40, perp_ofi_1s=0.10,
            )
            it_ok, note_ok = evaluate_v5e_entry(
                cfg, ctx_ok, now_ms, market_fill_count=0, market_risk_usd=0.0, slot_risk_usd=0.0,
                unsettled_risk_usd=0.0, cum_realized_pnl=0.0, p_up=0.63,
            )
            self.assertIsNotNone(it_ok, note_ok)

    def test_item2_plus1c_book_shield_confirms_on_perp_obi_or_book_obi(self) -> None:
        now_ms = 1_700_000_300_000
        place_ctx = json.dumps({"p_spot": 0.63, "spot_mid": 50_050.0, "perp_lead": 0.1, "xex": 0.1})
        ord_p1 = {
            "slug": "btc-updown-15m-1700000100", "side": "up", "price": 0.61, "placed_bid": 0.60, "shares": 2.5,
            "created_ms": now_ms - 1_000, "model_p_at_place": 0.63, "ctx_place_json": place_ctx,
        }
        # 75% L1 pull with 150 shares remaining & flat spot/perp price:
        # (a) perp_obi_5 <= -0.35 -> MUST fire book_shield immediately!
        st1 = L1PullState()
        st1.update(OrderBook("m1", ((0.61, 600.0),), ((0.62, 100.0),), now_ms - 300, "ws"), now_ms - 300)
        ctx_pobi = _make_ctx(
            now_ms=now_ms, spot_mid=50_050.0, up_bid=0.61, up_ask=0.62, up_bid_sz=150.0, up_ask_sz=100.0,
            l1_state=st1, xex_lead_bps=0.1, perp_lead_bps=0.1, perp_obi_5=-0.38, mom_3s_bps=0.0,
        )
        st1.update(ctx_pobi.book, now_ms)  # type: ignore[arg-type]
        sig1 = evaluate_v5e_cancel(ord_p1, ctx_pobi, now_ms, 0.63, is_book_event=True)
        self.assertIsNotNone(sig1)
        assert sig1 is not None
        self.assertEqual(sig1.source, "book_shield")

        # (b) Predict top-3 book OBI <= -0.25 (150 bid vs 300 ask -> -0.333) -> MUST fire book_shield immediately!
        st2 = L1PullState()
        st2.update(OrderBook("m1", ((0.61, 600.0),), ((0.62, 300.0),), now_ms - 300, "ws"), now_ms - 300)
        ctx_bobi = _make_ctx(
            now_ms=now_ms, spot_mid=50_050.0, up_bid=0.61, up_ask=0.62, up_bid_sz=150.0, up_ask_sz=300.0,
            l1_state=st2, xex_lead_bps=0.1, perp_lead_bps=0.1, perp_obi_5=0.10, mom_3s_bps=0.0,
        )
        st2.update(ctx_bobi.book, now_ms)  # type: ignore[arg-type]
        sig2 = evaluate_v5e_cancel(ord_p1, ctx_bobi, now_ms, 0.63, is_book_event=True)
        self.assertIsNotNone(sig2)
        assert sig2 is not None
        self.assertEqual(sig2.source, "book_shield")

    def test_item3_4_5_7_hedge_delay_max_diff_atm_narrow_and_spot_up_no_false_cancel(self) -> None:
        from predict_client import PredictApi

        # Item 3: 65ms hedged cancel delay
        self.assertAlmostEqual(PredictApi.CANCEL_HEDGE_DELAY_S, 0.065, places=6)

        now_ms = 1_700_000_300_000
        with tempfile.TemporaryDirectory() as td:
            cfg = _make_cfg(Path(td), {"MARKETS": "BTC-15M", "REQUIRE_TOP_IMPROVE": "true"})

            # Item 4: MAX_MODEL_BOOK_DIFF_C = 3.5c
            ctx_60 = _make_ctx(now_ms=now_ms, up_bid=0.60, up_ask=0.62)  # mid=61c
            it_ok, n_ok = evaluate_v5e_entry(
                cfg, ctx_60, now_ms, market_fill_count=0, market_risk_usd=0.0, slot_risk_usd=0.0,
                unsettled_risk_usd=0.0, cum_realized_pnl=0.0, p_up=0.644,  # +3.4c <= 3.5c
            )
            self.assertIsNotNone(it_ok, n_ok)
            it_hi, n_hi = evaluate_v5e_entry(
                cfg, ctx_60, now_ms, market_fill_count=0, market_risk_usd=0.0, slot_risk_usd=0.0,
                unsettled_risk_usd=0.0, cum_realized_pnl=0.0, p_up=0.646,  # +3.6c > 3.5c
            )
            self.assertIsNone(it_hi)
            self.assertIn("3.5¢", n_hi)

            # Item 5: 50-59c narrow 1c spread blocked, 50-59c 2c spread & 60-95c 1c spread allowed!
            ctx_atm_1c = _make_ctx(now_ms=now_ms, up_bid=0.55, up_ask=0.56)
            it_a1, n_a1 = evaluate_v5e_entry(
                cfg, ctx_atm_1c, now_ms, market_fill_count=0, market_risk_usd=0.0, slot_risk_usd=0.0,
                unsettled_risk_usd=0.0, cum_realized_pnl=0.0, p_up=0.58, allow_cross_ask_probe=True,
            )
            self.assertIsNone(it_a1)
            self.assertIn("平值窄盘口禁开", n_a1)

            ctx_atm_2c = _make_ctx(now_ms=now_ms, up_bid=0.54, up_ask=0.56)
            it_a2, n_a2 = evaluate_v5e_entry(
                cfg, ctx_atm_2c, now_ms, market_fill_count=0, market_risk_usd=0.0, slot_risk_usd=0.0,
                unsettled_risk_usd=0.0, cum_realized_pnl=0.0, p_up=0.57, allow_cross_ask_probe=True,
            )
            self.assertIsNotNone(it_a2, n_a2)
            assert it_a2 is not None
            self.assertAlmostEqual(it_a2.price, 0.55)

            ctx_60_1c = _make_ctx(now_ms=now_ms, up_bid=0.60, up_ask=0.61)
            it_60, n_60 = evaluate_v5e_entry(
                cfg, ctx_60_1c, now_ms, market_fill_count=0, market_risk_usd=0.0, slot_risk_usd=0.0,
                unsettled_risk_usd=0.0, cum_realized_pnl=0.0, p_up=0.63, allow_cross_ask_probe=True,
            )
            self.assertIsNotNone(it_60, n_60)
            assert it_60 is not None
            self.assertAlmostEqual(it_60.price, 0.61)

        # Item 7: xex_shield & perp_shield pulse MUST NOT false-cancel when Binance Spot jumped UP (+1.5bp)!
        p_base = compute_v5e_p_up(_make_ctx(now_ms=now_ms, spot_mid=50_040.0), now_ms)
        assert p_base is not None
        ord_up = {
            "slug": "btc-updown-15m-1700000100", "side": "up", "price": 0.61, "placed_bid": 0.60, "shares": 2.5,
            "created_ms": now_ms - 500, "model_p_at_place": p_base,
            "ctx_place_json": json.dumps({"p_spot": p_base, "spot_mid": 50_040.0, "perp_lead": 0.1, "xex": 0.1}),
        }
        # Spot rallied +1.5bp (50040 -> 50047.5) while OKX/Perp stayed flat -> xex=-1.4bp, perp=-1.6bp (lag artifact!)
        ctx_spot_up = _make_ctx(
            now_ms=now_ms, spot_mid=50_047.5, up_bid=0.61, up_ask=0.62,
            xex_lead_bps=-1.4, perp_lead_bps=-1.6, perp_obi_5=0.20, mom_3s_bps=2.0,
        )
        self.assertIsNone(evaluate_v5e_cancel(ord_up, ctx_spot_up, now_ms, p_base + 0.01, is_book_event=False))

        # Real external drop while spot is flat (+0.0bp): d_xex = -1.5bp <= -0.6bp -> MUST fire xex_shield!
        ctx_xex_real = _make_ctx(
            now_ms=now_ms, spot_mid=50_040.0, up_bid=0.61, up_ask=0.62,
            xex_lead_bps=-1.4, perp_lead_bps=0.0, perp_obi_5=0.10, mom_3s_bps=0.0,
        )
        sig_xr = evaluate_v5e_cancel(ord_up, ctx_xex_real, now_ms, p_base, is_book_event=False)
        self.assertIsNotNone(sig_xr)
        assert sig_xr is not None
        self.assertEqual(sig_xr.source, "xex_shield")

        # Real perp drop while spot is flat (+0.0bp): d_perp = -1.7bp <= -0.6bp -> MUST fire perp_shield!
        ctx_perp_real = _make_ctx(
            now_ms=now_ms, spot_mid=50_040.0, up_bid=0.61, up_ask=0.62,
            xex_lead_bps=0.0, perp_lead_bps=-1.6, perp_obi_5=0.10, mom_3s_bps=0.0,
        )
        sig_pr = evaluate_v5e_cancel(ord_up, ctx_perp_real, now_ms, p_base, is_book_event=False)
        self.assertIsNotNone(sig_pr)
        assert sig_pr is not None
        self.assertEqual(sig_pr.source, "perp_shield")

    def test_item6_matching_cancel_suppression_and_markout_age_cap(self) -> None:
        from feeds import SpotTick
        from pricing_v5e import MultiScaleVol

        async def _run() -> None:
            with tempfile.TemporaryDirectory() as td:
                cfg = _make_cfg(Path(td), {"MARKETS": "BTC-15M"})
                bot = V5ELiveBot(cfg)
                bot.mode = "live"
                try:
                    t0 = 1_700_000_300_000
                    bot.now_ms = lambda: t0  # type: ignore[method-assign]
                    spec = ALL_SPECS["BTC-15M"]
                    st_ms, en_ms = spec.current_window(t0)
                    slug = spec.slug_of(st_ms)
                    ws_st = WindowState(
                        spec=spec, start_ms=st_ms, end_ms=en_ms, slug=slug,
                        meta=MarketMeta(
                            market_id="m-hyg", slug=slug, condition_id="0x1", question="BTC 15m",
                            status="OPEN", trading_status="OPEN", fee_bps=200, neg_risk=False,
                            yield_bearing=True, up_token="111", down_token="222",
                            up_index_set=1, down_index_set=2, up_is_first=True,
                            start_price=50_000.0, resolved_outcome=None, fetched_ms=t0,
                        ),
                        line=50_000.0, line_is_oracle=True,
                    )
                    ws_st.book = OrderBook("m-hyg", ((0.61, 200.0),), ((0.62, 200.0),), t0, "ws")
                    ws_st.l1_state.update(ws_st.book, t0)
                    bot.windows["BTC-15M"] = ws_st
                    bot.ledger.upsert_market(slug, "m-hyg", "BTC-15M", "BTC", "15m", st_ms, en_ms, 50_000.0, True, t0)

                    # Seed feeds with severe spot drop that WOULD trigger spot_shield!
                    bot.spot.ticks["BTCUSDT"] = SpotTick("BTCUSDT", 49_980.0, 49_980.0, 49_980.0, t0)
                    bot.perp.ticks["BTCUSDT"] = SpotTick("BTCUSDT", 49_980.0, 49_980.0, 49_980.0, t0)
                    bot.perp._basis_ema["BTCUSDT"] = (0.0, t0)
                    bot.vol_multi["BTCUSDT"] = MultiScaleVol(0.55, 0.55, 0.55, 0.55)
                    bot.deribit.quotes["BTC"] = type("Q", (), {"atm_iv": 0.60, "ts_ms": t0})()  # type: ignore[assignment]

                    oh = "0x" + "9" * 64
                    bot.ledger.record_order_prepared(
                        order_hash=oh, salt=1, mode="live", strategy=STRATEGY_ID, slug=slug,
                        market_id="m-hyg", spec_key="BTC-15M", asset="BTC", tf="15m", start_ms=st_ms,
                        side="up", price=0.61, shares=2.5, notional_u=1.525, created_ms=t0 - 1_000,
                        expiry_ms=en_ms + 60_000, model_p_at_place=0.63, edge_at_place_c=2.0,
                        placed_bid=0.60, placed_ask=0.61,
                        ctx_place_json=json.dumps({"p_spot": 0.63, "spot_mid": 50_050.0, "perp_lead": 0.0, "xex": 0.0}),
                    )
                    bot.ledger.update_order(oh, order_id="oid-mhyg", status="open", now_ms=t0 - 1_000)
                    bot._refresh_active_keys()

                    rm_calls: list[list[str]] = []

                    async def _mock_rm(ids: list[str]) -> dict[str, list[str]]:
                        rm_calls.append(list(ids))
                        return {"removed": list(ids), "noop": []}

                    async def _noop_rec(*_a: Any, **_kw: Any) -> None:
                        return None

                    bot.api.remove_orders = _mock_rm  # type: ignore[method-assign]
                    bot._reconcile_live_order = _noop_rec  # type: ignore[method-assign]

                    # 1) Wallet WS orderMarketMatchPlan suppresses wasted cancel HTTP during 2s BNB settlement!
                    bot._on_wallet_event({"type": "orderMarketMatchPlan", "orderHash": oh, "orderId": "oid-mhyg"}, t0)
                    self.assertIn(oh, bot._matching_hashes)
                    await bot.step_keys(["BTC-15M"], allow_place=False, wait_submits=True)
                    self.assertEqual(rm_calls, [])

                    # 2) If on-chain tx fails (orderTransactionFailed), suppression clears and shield fires immediately!
                    bot._on_wallet_event({"type": "orderTransactionFailed", "orderHash": oh, "orderId": "oid-mhyg"}, t0 + 100)
                    self.assertNotIn(oh, bot._matching_hashes)
                    bot.now_ms = lambda: t0 + 100  # type: ignore[method-assign]
                    await bot.step_keys(["BTC-15M"], allow_place=False, wait_submits=True)
                    self.assertEqual(rm_calls, [["oid-mhyg"]])

                    # 3) Markout backfill age cap: late-reconciled fill (+61s) MUST NOT pollute markout_5s_c or 30s_c!
                    fid_late = bot.ledger.record_fill(
                        order_hash="0x" + "8" * 64, order_id="oid-late", mode="live", strategy=STRATEGY_ID,
                        slug=slug, spec_key="BTC-15M", asset="BTC", tf="15m", side="up",
                        fill_ms=t0 + 61_000, shares=2.5, price=0.61, source="predict_api:FILLED",
                        place_rtt_ms=50, fill_book_mid=0.50, ctx_json="{}", match_ms=t0,
                    )
                    fid_ok = bot.ledger.record_fill(
                        order_hash="0x" + "7" * 64, order_id="oid-ok", mode="live", strategy=STRATEGY_ID,
                        slug=slug, spec_key="BTC-15M", asset="BTC", tf="15m", side="up",
                        fill_ms=t0 + 57_000, shares=2.5, price=0.61, source="predict_api:FILLED",
                        place_rtt_ms=50, fill_book_mid=0.615, ctx_json="{}", match_ms=t0 + 55_000,
                    )
                    bot.now_ms = lambda: t0 + 61_500  # type: ignore[method-assign]
                    ws_st.book = OrderBook("m-hyg", ((0.64, 200.0),), ((0.66, 200.0),), t0 + 61_500, "ws")
                    bot.backfill_markouts()
                    row_late = bot.ledger.conn.execute(
                        "SELECT markout_5s_c, markout_30s_c, markout_120s_c FROM fills WHERE fill_id=?", (fid_late,)
                    ).fetchone()
                    row_ok = bot.ledger.conn.execute(
                        "SELECT markout_5s_c, markout_30s_c FROM fills WHERE fill_id=?", (fid_ok,)
                    ).fetchone()
                    self.assertIsNone(row_late["markout_5s_c"])
                    self.assertIsNone(row_late["markout_30s_c"])
                    self.assertAlmostEqual(row_ok["markout_5s_c"], 4.0, places=3)
                    self.assertIsNone(row_ok["markout_30s_c"])
                finally:
                    bot.close()

        asyncio.run(_run())

    def test_dual_ext_adverse_entry_and_chase_top_guard(self) -> None:
        now_ms = 1_700_000_300_000
        with tempfile.TemporaryDirectory() as td:
            cfg = _make_cfg(Path(td), {"MARKETS": "BTC-15M", "REQUIRE_TOP_IMPROVE": "true"})

            # 1) Exact live fill #13 scenario: both perp (-0.83bp) & xex (-0.90bp) <= -0.60bp -> MUST block entry!
            ctx_up_block = _make_ctx(now_ms=now_ms, up_bid=0.60, up_ask=0.62, perp_lead_bps=-0.83, xex_lead_bps=-0.90)
            it_blk, n_blk = evaluate_v5e_entry(
                cfg, ctx_up_block, now_ms, market_fill_count=0, market_risk_usd=0.0, slot_risk_usd=0.0,
                unsettled_risk_usd=0.0, cum_realized_pnl=0.0, p_up=0.64,
            )
            self.assertIsNone(it_blk)
            self.assertIn("双外盘共振逆向", n_blk)

            # Boundary -0.60 / -0.60 also blocked
            ctx_up_bnd = _make_ctx(now_ms=now_ms, up_bid=0.60, up_ask=0.62, perp_lead_bps=-0.60, xex_lead_bps=-0.60)
            it_bnd, n_bnd = evaluate_v5e_entry(
                cfg, ctx_up_bnd, now_ms, market_fill_count=0, market_risk_usd=0.0, slot_risk_usd=0.0,
                unsettled_risk_usd=0.0, cum_realized_pnl=0.0, p_up=0.64,
            )
            self.assertIsNone(it_bnd)
            self.assertIn("双外盘共振逆向", n_bnd)

            # 2) -0.50 / -0.50 is still allowed (historical m5=+0.43c)
            ctx_up_50 = _make_ctx(now_ms=now_ms, up_bid=0.60, up_ask=0.62, perp_lead_bps=-0.50, xex_lead_bps=-0.50)
            it_50, n_50 = evaluate_v5e_entry(
                cfg, ctx_up_50, now_ms, market_fill_count=0, market_risk_usd=0.0, slot_risk_usd=0.0,
                unsettled_risk_usd=0.0, cum_realized_pnl=0.0, p_up=0.64,
            )
            self.assertIsNotNone(it_50, n_50)

            # 3) Single-venue negative while the other is healthy (+0.10) stays allowed
            ctx_s1 = _make_ctx(now_ms=now_ms, up_bid=0.60, up_ask=0.62, perp_lead_bps=-0.85, xex_lead_bps=0.10)
            it_s1, n_s1 = evaluate_v5e_entry(
                cfg, ctx_s1, now_ms, market_fill_count=0, market_risk_usd=0.0, slot_risk_usd=0.0,
                unsettled_risk_usd=0.0, cum_realized_pnl=0.0, p_up=0.64,
            )
            self.assertIsNotNone(it_s1, n_s1)
            ctx_s2 = _make_ctx(now_ms=now_ms, up_bid=0.60, up_ask=0.62, perp_lead_bps=0.10, xex_lead_bps=-0.85)
            it_s2, n_s2 = evaluate_v5e_entry(
                cfg, ctx_s2, now_ms, market_fill_count=0, market_risk_usd=0.0, slot_risk_usd=0.0,
                unsettled_risk_usd=0.0, cum_realized_pnl=0.0, p_up=0.64,
            )
            self.assertIsNotNone(it_s2, n_s2)

            # 4) DOWN side sign symmetry: positive perp/xex (+0.83/+0.90) is adverse for DOWN (s=-1) -> blocked!
            ctx_dn_block = _make_ctx(now_ms=now_ms, up_bid=0.38, up_ask=0.40, perp_lead_bps=0.83, xex_lead_bps=0.90)
            it_dn, n_dn = evaluate_v5e_entry(
                cfg, ctx_dn_block, now_ms, market_fill_count=0, market_risk_usd=0.0, slot_risk_usd=0.0,
                unsettled_risk_usd=0.0, cum_realized_pnl=0.0, p_up=0.36,
            )
            self.assertIsNone(it_dn)
            self.assertIn("DN 双外盘共振逆向", n_dn)

        # 5) chase_top in evaluate_v5e_cancel also blocks chasing higher while dual external venues reversed!
        p_base = compute_v5e_p_up(_make_ctx(now_ms=now_ms, spot_mid=50_050.0), now_ms)
        assert p_base is not None
        ord_up = {
            "slug": "btc-updown-15m-1700000100", "side": "up", "price": 0.60, "placed_bid": 0.59, "shares": 2.5,
            "created_ms": now_ms - 500, "model_p_at_place": p_base,
            "ctx_place_json": json.dumps({"p_spot": p_base, "spot_mid": 50_050.0, "perp_lead": -0.55, "xex": -0.55}),
        }
        ctx_chase_blk = _make_ctx(
            now_ms=now_ms, spot_mid=50_050.0, up_bid=0.61, up_ask=0.64,
            perp_lead_bps=-0.65, xex_lead_bps=-0.65,
        )
        sig_blk = evaluate_v5e_cancel(ord_up, ctx_chase_blk, now_ms, 0.64, is_book_event=True)
        self.assertIsNone(sig_blk)

        ctx_chase_ok = _make_ctx(
            now_ms=now_ms, spot_mid=50_050.0, up_bid=0.61, up_ask=0.64,
            perp_lead_bps=-0.50, xex_lead_bps=-0.50,
        )
        sig_ok = evaluate_v5e_cancel(ord_up, ctx_chase_ok, now_ms, 0.64, is_book_event=True)
        self.assertIsNotNone(sig_ok)
        assert sig_ok is not None
        self.assertEqual(sig_ok.source, "chase_top")


if __name__ == "__main__":
    unittest.main()

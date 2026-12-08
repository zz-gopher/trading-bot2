"""Frozen V5-E Strategy Engine (`v5_e_xex_adapt`) + Live Micro-Trader Risk Cage.

100% EXACT 1:1 STRATEGY PARITY WITH `model_vs_book_lab/shadow_lab.py` (`v5_e_xex_adapt`):
- Allowed TFs: strictly `15m` ONLY (`BTC-15M`, `ETH-15M`, `BNB-15M`).
- Pricing brain: calibrated zero-drift 4-scale HAR (`df=6.5`) via `quick_xex_lead_prob`; Deribit IV is used only for the `V5_MAX_IV_RATIO` circuit breaker.
- Entry: mild `+1c` top-of-book improve when `spread >= 2c` (`px = bid1 + 1c <= ask1 - 1c` and post-improve `edge >= 0.5c`; default `REQUIRE_TOP_IMPROVE=False` allows `1c` spread / fallback to pure Bid1 with `edge >= 1.0c`), `edge <= 8.0c`, `book_obi3 >= -0.15`, `price in [0.50, 0.95]`, `spread in [0.5c, 15c]`,
  `elapsed_s >= 5.0s`, `xex_lead_bps * side_sign >= -1.0bp`.
- Fail-Closed Pre-Trade Physical Shield (ANY missing/NaN/out-of-range value strictly blocks placement):
  * `left_s >= 120.0s`
  * `0.05 < sigma_har <= 1.50`
  * `0.0 < iv_ratio <= 1.60`
  * `0.0 <= l1_pull <= 0.25`
- Defensive Millisecond Cancel Shields (+ fixed 15s TTL):
  * `left_s < 12.0s` or `slug != order.slug` -> `window_end`
  * `now_ms - created_ms >= 15_000` -> `ttl`
  * `l1_pull >= 0.35` (peak >= max(20, 3*shares), bid1 <= px) -> `book_shield`
  * `xex_s <= -1.2bp` -> `xex_shield`
  * `perp_s <= -1.5bp` or (`perp_obi_5 * s <= -0.60` and `perp_s <= -0.5bp`) -> `perp_shield`
  * `perp_obi_5 * s <= -0.50` and `perp_ofi_5s * s <= -0.35` -> `perp_shield`
  * `mom_3s_bps * s <= -2.0bp` or `spot_since_place <= -1.2bp` or `dp_c <= -1.2c` -> `spot_shield`
  * `edge_c < 0.0c` -> `edge_decay`
  * `is_book_event` and `side_bid >= order.price + 0.02 - 1e-6` -> `drift`
- Cooldowns (HFT zero-delay mode for 320 RPS tier): `0ms` entry throttle, `0ms` post-cancel/post-fill cooldown (real-time shields govern re-entry), `noop`-only `2.0s` reconciliation blind lock (cleared immediately on confirm), and `post_only_reject` unlocks immediately on the next Predict WS book frame (`100ms` max fallback).
- Live Risk Cage (Scheme C default):
  * Per-asset sizing & fill count (`BTC $1.50x2`, `ETH $1.02x2`, `BNB $1.02x2`), rounded up to 5 sig digits >= $1.00.
  * Per-15m-slot global risk cap (`MAX_SLOT_RISK_USD = $7.20`) & global open cap (`MAX_OPEN_USD = $14.50`).
  * Global hard stop-loss (`MAX_TOTAL_LOSS_USD = $50.00`), including pre-trade check that worst-case loss never breaches -$50.
"""
from __future__ import annotations

import json
import math
from dataclasses import dataclass
from typing import Any

from config import Config
from feeds import OrderBook
from predict_client import compute_buy_shares, limit_order_amounts
from pricing_v5e import compute_iv_ratio, quick_spot_base_prob, quick_xex_lead_prob

# --- FROZEN V5-E CONSTANTS (DO NOT CHANGE — LOCKED FOR 1:1 SHADOW PARITY) ---
STRATEGY_ID = "v5_e_xex_adapt"
ALLOWED_TFS: frozenset[str] = frozenset({"15m"})

MIN_PRICE = 0.50
MAX_PRICE = 0.95
MIN_EDGE_C = 1.0            # 1¢ 窄盘口纯买一（REQUIRE_TOP_IMPROVE=False）贴公允价做市底线
IMPROVE_MIN_SPREAD = 0.02   # 仅盘口价差 >= 2¢ 时允许温和垫 +1¢ 抢买一队首
IMPROVE_STEP_PX = 0.01      # 最多垫 +1¢，且严格 <= ask1 - 1¢ (100% Post-Only)
IMPROVE_MIN_EDGE_C = 0.5    # 宽盘口垫 +1¢ 抢买一后的贴公允价底线（无偏公允价校准）
MAX_EDGE_C = 8.0            # 离谱分歧保护：模型高出挂单价 >8¢ 拒单，防突发消息/基差异常
REQUIRE_TOP_IMPROVE = False  # 默认 False: 放开 1¢ 窄盘口每局正常参与；可在 .env 或控制台一键切 True 只做宽盘口
ENTRY_MIN_BOOK_OBI = -0.15  # Predict.fun 本盘口前三档 OBI 底线（卖压压顶不伸手接）
MIN_SPREAD = 0.005
MAX_SPREAD = 0.15
MIN_ELAPSED_S = 5.0
MIN_LEFT_ENTRY_BASE_S = 25.0
ENTRY_XEX_MIN_BPS = -1.0
MAX_BOOK_AGE_MS = 15_000
MAX_SPOT_AGE_MS = 5_000

V5_MIN_LEFT_S_15M = 120.0
V5_MAX_SIGMA_HAR = 1.50
V5_MAX_IV_RATIO = 1.60  # 无打折 deribit_iv / sigma_har 熔断线：放行正常亚洲盘(1.2~1.45)，严拦大事件暴涨
V5_MAX_L1_PULL = 0.25

TTL_MS = 15_000
CANCEL_END_LEFT_S = 12.0
CANCEL_BOOK_L1_PULL = 0.35      # 同价位大单陪跑抽梯 >=35% 立刻快撤
CANCEL_BOOK_L1_MIN_PEAK = 20.0  # 陪跑峰深度底线（并 >= 3x 自身份额），防小单自触发
CANCEL_XEX_BPS = -1.2
CANCEL_PERP_BPS = -1.5
CANCEL_PERP_OBI = -0.50
CANCEL_PERP_OFI = -0.35
CANCEL_PERP_FAST_OBI = -0.60       # 永续快速通道：挂单簿极度逆向 + 价格同步逆向，不等慢5s OFI
CANCEL_PERP_FAST_LEAD_BPS = -0.5
CANCEL_MOM3_BPS = -2.0
CANCEL_SPOT_DROP_BPS = -1.2     # 挂单后现货回撤 >=1.2bp 立刻急撤，根治冲高回落 mom3 致盲
CANCEL_DP_C = -1.2
CANCEL_EDGE_C = 0.0             # 公允价跌破挂单价(买贵了)即撤，匹配贴公允价做市门槛
CANCEL_DRIFT_PX = 0.02

ENTRY_THROTTLE_MS = 0           # 零人为发单延迟（320 RPS 高频配额，事件驱动立即抢队首）
POST_CANCEL_BLIND_LOCK_MS = 2_000  # 仅用于 noop 未知成交撤单的兜底盲锁（即时对账确认后立刻解锁）
POST_CANCEL_COOLDOWN_MS = 0     # 正常确认撤单零冷静期，由 6 道实时状态盾挡毒流
NON_SHOCK_CANCEL_COOLDOWN_MS = 0
NON_SHOCK_CANCEL_SOURCES: frozenset[str] = frozenset({"drift", "ttl"})
POST_FILL_COOLDOWN_MS = 0       # 成交后零人为冷静期，由 6 道实时状态盾 + max_fills 风控笼把关
POST_ONLY_REJECT_FALLBACK_MS = 100  # post_only 撞旧盘口帧被拒：下一条 Predict WS 盘口到达 0ms 解锁，兜底 100ms
L1_PEAK_WINDOW_MS = 1_200


@dataclass
class L1PullState:
    up_l1_peak: float = 0.0
    up_l1_peak_ms: int = 0
    dn_l1_peak: float = 0.0
    dn_l1_peak_ms: int = 0
    last_up_bid_px: float = 0.0
    last_dn_bid_px: float = 0.0

    def reset(self) -> None:
        self.up_l1_peak = 0.0
        self.up_l1_peak_ms = 0
        self.dn_l1_peak = 0.0
        self.dn_l1_peak_ms = 0
        self.last_up_bid_px = 0.0
        self.last_dn_bid_px = 0.0

    def update(self, bk: OrderBook, now_ms: int) -> None:
        """Exact rolling 1.2s peak L1 depth update matching `shadow_lab.py` lines 502-519."""
        sb = bk.best_up_bid
        sa = bk.best_up_ask
        if sb is not None:
            px, q = sb
            if math.isfinite(px) and math.isfinite(q) and q > 0.0:
                if abs(px - self.last_up_bid_px) > 1e-4 or now_ms - self.up_l1_peak_ms > L1_PEAK_WINDOW_MS or q >= self.up_l1_peak:
                    self.up_l1_peak = q
                    self.up_l1_peak_ms = now_ms
                    self.last_up_bid_px = px
        if sa is not None:
            dn_px = round(1.0 - sa[0], 4)
            q = sa[1]
            if math.isfinite(dn_px) and math.isfinite(q) and q > 0.0:
                if abs(dn_px - self.last_dn_bid_px) > 1e-4 or now_ms - self.dn_l1_peak_ms > L1_PEAK_WINDOW_MS or q >= self.dn_l1_peak:
                    self.dn_l1_peak = q
                    self.dn_l1_peak_ms = now_ms
                    self.last_dn_bid_px = dn_px

    def pull_ratio_strict(self, bk: OrderBook | None, side_sign: int) -> float | None:
        """Strictly Fail-Closed L1 withdrawal ratio matching `shadow_lab.py` lines 522-545."""
        if bk is None:
            return None
        if side_sign > 0:
            sb = bk.best_up_bid
            if sb is None or not math.isfinite(sb[0]) or not math.isfinite(sb[1]) or sb[1] < 0.0:
                return None
            if not math.isfinite(self.up_l1_peak) or self.up_l1_peak <= 1e-6 or self.up_l1_peak_ms <= 0:
                return None
            if sb[0] < self.last_up_bid_px - 1e-4:
                return 1.0
            val = max(0.0, min(1.0, 1.0 - sb[1] / self.up_l1_peak))
            return val if math.isfinite(val) else None
        sa = bk.best_up_ask
        if sa is None or not math.isfinite(sa[0]) or not math.isfinite(sa[1]) or sa[1] < 0.0:
            return None
        if not math.isfinite(self.dn_l1_peak) or self.dn_l1_peak <= 1e-6 or self.dn_l1_peak_ms <= 0:
            return None
        dn_px = round(1.0 - sa[0], 4)
        if dn_px < self.last_dn_bid_px - 1e-4:
            return 1.0
        val = max(0.0, min(1.0, 1.0 - sa[1] / self.dn_l1_peak))
        return val if math.isfinite(val) else None

    def peak_depth(self, side_sign: int) -> float:
        """Current 1.2s rolling peak L1 depth on the requested side."""
        pk = self.up_l1_peak if side_sign > 0 else self.dn_l1_peak
        return pk if (math.isfinite(pk) and pk > 0.0) else 0.0


@dataclass(frozen=True)
class MarketContext:
    spec_key: str
    slug: str
    asset: str
    symbol: str
    tf: str
    start_ms: int
    end_ms: int
    line: float
    spot_mid: float
    spot_recv_ms: int
    sigma_har: float
    deribit_iv: float | None
    deribit_regime_ratio: float | None
    vol_shape_ratio: float
    xex_lead_bps: float | None
    okx_lead_bps: float | None
    bybit_lead_bps: float | None
    perp_lead_bps: float
    perp_obi_5: float | None
    perp_ofi_5s: float | None
    spot_ofi_5s: float | None
    mom_3s_bps: float | None
    mom_10s_bps: float | None
    book: OrderBook | None
    l1_state: L1PullState


@dataclass(frozen=True)
class EntryIntent:
    spec_key: str
    slug: str
    asset: str
    tf: str
    side: str          # "up" | "down"
    side_sign: int     # +1 | -1
    price: float
    shares: float
    notional_u: float
    model_p_side: float
    edge_c: float
    placed_bid: float
    placed_ask: float
    l1_pull: float
    iv_ratio: float
    ctx_json: str


@dataclass(frozen=True)
class CancelSignal:
    source: str
    reason: str
    shock: bool


@dataclass(frozen=True)
class ShieldStatus:
    passed: bool
    reason: str
    left_ok: bool
    vol_ok: bool
    iv_ok: bool
    l1_ok: bool
    left_s: float
    sigma_har: float
    iv_ratio: float | None
    l1_pull: float | None


def side_book(bk: OrderBook, side_sign: int) -> tuple[float, float, float, float]:
    """Return (side_bid, side_ask, side_mid, side_l1_depth) for UP (+1) or DOWN (-1)."""
    sb = bk.best_up_bid
    sa = bk.best_up_ask
    if sb is None or sa is None:
        return 0.0, 0.0, 0.0, 0.0
    if side_sign > 0:
        b, bq = sb
        a, _ = sa
        return b, a, 0.5 * (b + a), bq
    b = round(1.0 - sa[0], 4)
    a = round(1.0 - sb[0], 4)
    return b, a, 0.5 * (b + a), sa[1]


def compute_v5e_p_up(ctx: MarketContext, now_ms: int) -> float | None:
    if (
        not math.isfinite(ctx.spot_mid) or ctx.spot_mid <= 0.0
        or not math.isfinite(ctx.line) or ctx.line <= 0.0
        or not math.isfinite(ctx.sigma_har) or ctx.sigma_har <= 0.05
    ):
        return None
    left_s = (ctx.end_ms - now_ms) / 1000.0
    if not math.isfinite(left_s) or left_s <= 1.0:
        return None
    return quick_xex_lead_prob(
        spot_mid=ctx.spot_mid,
        line=ctx.line,
        left_s=left_s,
        sigma_har=ctx.sigma_har,
        deribit_iv=ctx.deribit_iv,
        deribit_regime_ratio=ctx.deribit_regime_ratio,
        vol_shape_ratio=ctx.vol_shape_ratio,
        xex_lead_bps=ctx.xex_lead_bps,
        perp_lead_bps=ctx.perp_lead_bps,
        perp_obi_5=ctx.perp_obi_5,
        perp_ofi_5s=ctx.perp_ofi_5s,
        spot_ofi_5s=ctx.spot_ofi_5s,
        mom_10s_bps=ctx.mom_10s_bps,
    )


def compute_v5e_p_spot_up(ctx: MarketContext, now_ms: int) -> float | None:
    """Pure spot baseline UP probability (same sigma_xex & df=12.0, decoupled from perp_obi_5/front_flow)."""
    if (
        not math.isfinite(ctx.spot_mid) or ctx.spot_mid <= 0.0
        or not math.isfinite(ctx.line) or ctx.line <= 0.0
        or not math.isfinite(ctx.sigma_har) or ctx.sigma_har <= 0.05
    ):
        return None
    left_s = (ctx.end_ms - now_ms) / 1000.0
    if not math.isfinite(left_s) or left_s <= 1.0:
        return None
    return quick_spot_base_prob(
        spot_mid=ctx.spot_mid,
        line=ctx.line,
        left_s=left_s,
        sigma_har=ctx.sigma_har,
        deribit_iv=ctx.deribit_iv,
        deribit_regime_ratio=ctx.deribit_regime_ratio,
        vol_shape_ratio=ctx.vol_shape_ratio,
    )


def check_v5e_physics_shield(ctx: MarketContext, side_sign: int, left_s: float) -> ShieldStatus:
    """Fail-Closed V5-E adaptive physical shield (100% identical to `shadow_lab.py` lines 552-592)."""
    tf_l = (ctx.tf or "").lower()
    left_ok = math.isfinite(left_s) and tf_l in ALLOWED_TFS and left_s >= V5_MIN_LEFT_S_15M
    vol_ok = math.isfinite(ctx.sigma_har) and (0.05 < ctx.sigma_har <= V5_MAX_SIGMA_HAR)
    iv_ratio = compute_iv_ratio(
        sigma_har=ctx.sigma_har,
        deribit_iv=ctx.deribit_iv,
        deribit_regime_ratio=ctx.deribit_regime_ratio,
        vol_shape_ratio=ctx.vol_shape_ratio,
    )
    iv_ok = iv_ratio is not None and math.isfinite(iv_ratio) and (0.0 < iv_ratio <= V5_MAX_IV_RATIO)
    l1_pull = ctx.l1_state.pull_ratio_strict(ctx.book, side_sign)
    l1_ok = l1_pull is not None and math.isfinite(l1_pull) and (0.0 <= l1_pull <= V5_MAX_L1_PULL)

    if not left_ok:
        reason = f"尾盘禁开(left={left_s:.0f}s<{V5_MIN_LEFT_S_15M:.0f}s)" if tf_l in ALLOWED_TFS else f"非15m禁用({ctx.tf})"
    elif not vol_ok:
        reason = f"高波熔断(σ={ctx.sigma_har:.2f}>{V5_MAX_SIGMA_HAR:.2f})"
    elif not iv_ok:
        reason = "Deribit IV缺失(Fail-Closed)" if iv_ratio is None else f"IV偏高({iv_ratio:.2f}>{V5_MAX_IV_RATIO:.2f})"
    elif not l1_ok:
        reason = "L1深度缺失(Fail-Closed)" if l1_pull is None else f"买一抽梯({l1_pull*100:.0f}%>25%)"
    else:
        reason = "OK"

    return ShieldStatus(
        passed=(left_ok and vol_ok and iv_ok and l1_ok),
        reason=reason,
        left_ok=left_ok,
        vol_ok=vol_ok,
        iv_ok=iv_ok,
        l1_ok=l1_ok,
        left_s=left_s,
        sigma_har=ctx.sigma_har,
        iv_ratio=iv_ratio,
        l1_pull=l1_pull,
    )


def build_feature_snapshot_json(ctx: MarketContext, now_ms: int, p_up: float | None, side_sign: int, px: float) -> str:
    bk = ctx.book
    sb, sa, sm, l1d = side_book(bk, side_sign) if bk is not None else (0.0, 0.0, 0.0, 0.0)
    p_side = (p_up if side_sign > 0 else (1.0 - p_up)) if p_up is not None else None
    p_spot_up = compute_v5e_p_spot_up(ctx, now_ms)
    p_spot_side = (p_spot_up if side_sign > 0 else (1.0 - p_spot_up)) if p_spot_up is not None else None
    l1_pull = ctx.l1_state.pull_ratio_strict(bk, side_sign)
    iv_ratio = compute_iv_ratio(
        sigma_har=ctx.sigma_har,
        deribit_iv=ctx.deribit_iv,
        deribit_regime_ratio=ctx.deribit_regime_ratio,
        vol_shape_ratio=ctx.vol_shape_ratio,
    )
    payload = {
        "ts": now_ms,
        "left_s": round(max(0.0, (ctx.end_ms - now_ms) / 1000.0), 1),
        "px": round(px, 4),
        "spot_mid": round(ctx.spot_mid, 6) if (math.isfinite(ctx.spot_mid) and ctx.spot_mid > 0.0) else None,
        "imp_c": round((px - sb) * 100.0, 1) if sb > 0 else 0.0,
        "s_bid": round(sb, 4),
        "s_ask": round(sa, 4),
        "s_mid": round(sm, 4),
        "sp_c": round((sa - sb) * 100.0, 2) if (sb > 0 and sa > 0) else None,
        "p_xex": round(p_side, 5) if p_side is not None else None,
        "p_spot": round(p_spot_side, 5) if p_spot_side is not None else None,
        "edge_c": round((p_side - px) * 100.0, 2) if p_side is not None else None,
        "xex": round(ctx.xex_lead_bps * side_sign, 2) if ctx.xex_lead_bps is not None else None,
        "okx": round(ctx.okx_lead_bps * side_sign, 2) if ctx.okx_lead_bps is not None else None,
        "bybit": round(ctx.bybit_lead_bps * side_sign, 2) if ctx.bybit_lead_bps is not None else None,
        "perp_lead": round(ctx.perp_lead_bps * side_sign, 2),
        "p_obi5": round(ctx.perp_obi_5 * side_sign, 3) if ctx.perp_obi_5 is not None else None,
        "p_ofi5": round(ctx.perp_ofi_5s * side_sign, 3) if ctx.perp_ofi_5s is not None else None,
        "s_ofi5": round(ctx.spot_ofi_5s * side_sign, 3) if ctx.spot_ofi_5s is not None else None,
        "mom3": round(ctx.mom_3s_bps * side_sign, 2) if ctx.mom_3s_bps is not None else None,
        "mom10": round(ctx.mom_10s_bps * side_sign, 2) if ctx.mom_10s_bps is not None else None,
        "der_iv": round(ctx.deribit_iv, 4) if ctx.deribit_iv is not None else None,
        "sig_har": round(ctx.sigma_har, 4),
        "iv_ratio": round(iv_ratio, 4) if iv_ratio is not None else None,
        "l1_d": round(l1d, 2),
        "l1_pull": round(l1_pull, 3) if l1_pull is not None else None,
        "p_obi": round((bk.obi(3) or 0.0) * side_sign, 3) if bk is not None else None,
    }
    return json.dumps(payload, separators=(",", ":"))


def evaluate_v5e_cancel(
    order: dict[str, Any],
    ctx: MarketContext,
    now_ms: int,
    p_up: float | None,
    *,
    is_book_event: bool,
) -> CancelSignal | None:
    """Exact V5-E millisecond defensive cancel shields (line-for-line match to `shadow_lab.py` lines 800-849)."""
    side_str = str(order["side"])
    s = 1 if side_str == "up" else -1
    left_s = (ctx.end_ms - now_ms) / 1000.0
    if left_s < CANCEL_END_LEFT_S or ctx.slug != str(order["slug"]):
        return CancelSignal("window_end", f"窗口临近到期(left={left_s:.1f}s)", False)

    created_ms = int(order["created_ms"])
    if now_ms - created_ms >= TTL_MS:
        return CancelSignal("ttl", f"挂单超时重装({TTL_MS // 1000}s)", False)

    xex_s = (ctx.xex_lead_bps * s) if ctx.xex_lead_bps is not None else None
    perp_s = ctx.perp_lead_bps * s
    mom3_s = (ctx.mom_3s_bps * s) if ctx.mom_3s_bps is not None else None
    p_obi_s = (ctx.perp_obi_5 * s) if ctx.perp_obi_5 is not None else None
    p_ofi_s = (ctx.perp_ofi_5s * s) if ctx.perp_ofi_5s is not None else None

    px = float(order["price"])
    p_at_place = float(order["model_p_at_place"]) if order.get("model_p_at_place") is not None else None
    p_side = (p_up if s > 0 else (1.0 - p_up)) if p_up is not None else None
    edge_c = ((p_side - px) * 100.0) if p_side is not None else None

    # Extract placement baseline (`p_spot` and `spot_mid`) from ctx_place_json (zero schema change)
    p_spot_at_place: float | None = None
    spot_at_place: float | None = None
    raw_ctx_place = order.get("ctx_place_json")
    if raw_ctx_place:
        try:
            parsed_ctx = json.loads(str(raw_ctx_place))
            if isinstance(parsed_ctx, dict):
                v_ps = parsed_ctx.get("p_spot")
                if v_ps is not None and math.isfinite(float(v_ps)):
                    p_spot_at_place = float(v_ps)
                v_sm = parsed_ctx.get("spot_mid")
                if v_sm is not None and math.isfinite(float(v_sm)) and float(v_sm) > 0.0:
                    spot_at_place = float(v_sm)
        except Exception:
            p_spot_at_place = None
            spot_at_place = None
    if p_spot_at_place is None:
        p_spot_at_place = p_at_place
    p_spot_up_now = compute_v5e_p_spot_up(ctx, now_ms)
    p_spot_side_now = (p_spot_up_now if s > 0 else (1.0 - p_spot_up_now)) if p_spot_up_now is not None else None
    dp_spot_c = (
        ((p_spot_side_now - p_spot_at_place) * 100.0)
        if (p_spot_side_now is not None and p_spot_at_place is not None)
        else None
    )
    spot_drop_bps: float | None = None
    if spot_at_place is not None and math.isfinite(ctx.spot_mid) and ctx.spot_mid > 0.0:
        spot_drop_bps = ((ctx.spot_mid - spot_at_place) / spot_at_place) * 10_000.0 * s

    # 1) Companion whale L1 rug-pull shield (only when book is at/below our price & peak >= max(20, 3x own shares))
    if ctx.book is not None:
        sb_now, _, _, _ = side_book(ctx.book, s)
        if sb_now > 0.0 and sb_now <= px + 1e-4:
            order_sh = float(order.get("shares") or 0.0)
            min_peak = max(CANCEL_BOOK_L1_MIN_PEAK, 3.0 * order_sh)
            l1_pk = ctx.l1_state.peak_depth(s)
            l1_pull_now = ctx.l1_state.pull_ratio_strict(ctx.book, s)
            if l1_pk >= min_peak and l1_pull_now is not None and l1_pull_now >= CANCEL_BOOK_L1_PULL:
                return CancelSignal(
                    "book_shield",
                    f"盘口买一抽梯快撤(pull={l1_pull_now*100:.0f}%>=35% peak={l1_pk:.0f})",
                    True,
                )

    if xex_s is not None and xex_s <= CANCEL_XEX_BPS:
        return CancelSignal("xex_shield", f"OKX/Bybit逆向急跳({xex_s:+.2f}bp)", True)
    if perp_s <= CANCEL_PERP_BPS:
        return CancelSignal("perp_shield", f"永续逆向脉冲({perp_s:+.2f}bp)", True)
    if (p_obi_s is not None and p_obi_s <= CANCEL_PERP_OBI) and (p_ofi_s is not None and p_ofi_s <= CANCEL_PERP_OFI):
        return CancelSignal("perp_shield", f"永续深度+OFI逆向翻转({p_obi_s:+.2f}/{p_ofi_s:+.2f})", True)
    if (p_obi_s is not None and p_obi_s <= CANCEL_PERP_FAST_OBI) and (perp_s <= CANCEL_PERP_FAST_LEAD_BPS):
        return CancelSignal("perp_shield", f"永续深度+价差快速逆向({p_obi_s:+.2f}/{perp_s:+.2f}bp)", True)
    if (
        (mom3_s is not None and mom3_s <= CANCEL_MOM3_BPS)
        or (spot_drop_bps is not None and spot_drop_bps <= CANCEL_SPOT_DROP_BPS)
        or (dp_spot_c is not None and dp_spot_c <= CANCEL_DP_C)
    ):
        return CancelSignal(
            "spot_shield",
            f"币安急跳快撤(mom3={mom3_s or 0:+.2f}bp dSpot={spot_drop_bps or 0:+.2f}bp Δp_spot={dp_spot_c or 0:+.1f}¢)",
            True,
        )
    if edge_c is not None and edge_c < CANCEL_EDGE_C:
        return CancelSignal("edge_decay", f"模型优势跌破撤线({edge_c:+.1f}¢<{CANCEL_EDGE_C:.1f}¢)", False)

    if is_book_event and ctx.book is not None:
        sb, _, _, _ = side_book(ctx.book, s)
        if sb >= px + CANCEL_DRIFT_PX - 1e-6:
            return CancelSignal("drift", f"买单落后买一({px*100:.0f}¢<=买一{sb*100:.0f}¢-2¢)", False)

    return None


def evaluate_v5e_entry(
    cfg: Config,
    ctx: MarketContext,
    now_ms: int,
    *,
    market_fill_count: int,
    market_risk_usd: float,
    slot_risk_usd: float,
    unsettled_risk_usd: float,
    cum_realized_pnl: float,
    p_up: float | None = None,
) -> tuple[EntryIntent | None, str]:
    """Evaluate exact V5-E entry + Risk Cage. Returns (EntryIntent or None, human_reason)."""
    tf_l = (ctx.tf or "").lower()
    if tf_l not in ALLOWED_TFS:
        return None, f"非15m禁用({ctx.tf})"
    bk = ctx.book
    if bk is None or bk.crossed():
        return None, "盘口缺失或倒挂"
    if now_ms - bk.fetched_ms > MAX_BOOK_AGE_MS:
        return None, f"盘口过旧({(now_ms - bk.fetched_ms)//1000}s)"
    if now_ms - ctx.spot_recv_ms > MAX_SPOT_AGE_MS:
        return None, f"现货过旧({(now_ms - ctx.spot_recv_ms)//1000}s)"
    if (
        not math.isfinite(ctx.line) or ctx.line <= 0.0
        or not math.isfinite(ctx.spot_mid) or ctx.spot_mid <= 0.0
        or not math.isfinite(ctx.sigma_har) or ctx.sigma_har <= 0.05
    ):
        return None, "核心行情/波动率未就绪"

    left_s = (ctx.end_ms - now_ms) / 1000.0
    elapsed_s = (now_ms - ctx.start_ms) / 1000.0
    if not math.isfinite(left_s) or left_s < MIN_LEFT_ENTRY_BASE_S or elapsed_s < MIN_ELAPSED_S:
        return None, f"窗口边界(elapsed={elapsed_s:.0f}s left={left_s:.0f}s)"
    sp = bk.spread()
    if sp is None or not (MIN_SPREAD <= sp <= MAX_SPREAD):
        return None, f"价差超限({(sp or 0)*100:.1f}¢)"

    # Global $50 stop-loss gate BEFORE quoting
    if cum_realized_pnl <= -cfg.max_total_loss_usd:
        return None, f"已触发总止损({cum_realized_pnl:+.2f}U<=-{cfg.max_total_loss_usd:.0f}U)"

    lim = cfg.limit_for(ctx.asset)
    if market_fill_count >= lim.max_fills:
        return None, f"本局已满({market_fill_count}/{lim.max_fills}笔)"

    if p_up is None:
        p_up = compute_v5e_p_up(ctx, now_ms)
    if p_up is None or not math.isfinite(p_up):
        return None, "p_xex_lead未就绪"

    side_books: dict[int, tuple[float, float, float, float]] = {}
    for s in (1, -1):
        sb, sa, sm, l1d = side_book(bk, s)
        if sb <= 0.0 or sa <= 0.0 or sb >= sa - 1e-6:
            continue
        side_books[s] = (sb, sa, sm, l1d)
    if not side_books:
        return None, "单边盘口为空"

    chosen_s = 0
    chosen_tuple: tuple[float, float, float, float, float, float, float] | None = None
    best_e = -1e9
    reject_notes: list[str] = []

    req_top_improve = bool(getattr(cfg, "require_top_improve", REQUIRE_TOP_IMPROVE))
    for s, (sb, sa, sm, l1d) in side_books.items():
        p_side = p_up if s > 0 else (1.0 - p_up)
        if req_top_improve:
            # 严格仅挂 +1¢ 抢队首：禁用纯买一回退，彻底避开 1¢ 窄盘口巨鲸 FIFO 队尾毒流
            if (sa - sb) < IMPROVE_MIN_SPREAD - 1e-6:
                reject_notes.append(f"{'UP' if s>0 else 'DN'} 窄盘口不排队尾({(sa-sb)*100:.0f}¢)")
                continue
            px = round(sb + IMPROVE_STEP_PX, 4)
            if px > sa - 0.01 + 1e-6 or not (MIN_PRICE <= px <= MAX_PRICE):
                continue
            req_edge = IMPROVE_MIN_EDGE_C
        else:
            # 回退模式（REQUIRE_TOP_IMPROVE=False）：
            # - 1¢ 窄盘口：挂纯买一，要求 edge >= MIN_EDGE_C (3.0¢)
            # - >= 2¢ 宽盘口：若垫 +1¢ 后仍满足 edge >= IMPROVE_MIN_EDGE_C (2.0¢) 且严格 <= ask1 - 1¢，则挂 bid1 + 1¢；否则回退纯买一
            px = sb
            req_edge = MIN_EDGE_C
            if (sa - sb) >= IMPROVE_MIN_SPREAD - 1e-6:
                px_imp = round(sb + IMPROVE_STEP_PX, 4)
                if (
                    px_imp <= sa - 0.01 + 1e-6
                    and MIN_PRICE <= px_imp <= MAX_PRICE
                    and (p_side - px_imp) * 100.0 >= IMPROVE_MIN_EDGE_C
                ):
                    px = px_imp
                    req_edge = IMPROVE_MIN_EDGE_C
            if not (MIN_PRICE <= px <= MAX_PRICE):
                continue
        edge_c = (p_side - px) * 100.0
        if edge_c < req_edge:
            reject_notes.append(f"{'UP' if s>0 else 'DN'} edge={edge_c:+.1f}¢<{req_edge:.1f}¢")
            continue
        if edge_c > MAX_EDGE_C:
            reject_notes.append(f"{'UP' if s>0 else 'DN'} 离谱分歧拒单(edge={edge_c:+.1f}¢>{MAX_EDGE_C:.0f}¢)")
            continue
        if edge_c <= best_e:
            continue
        # 本盘口前三档 OBI 保护：卖压明显压顶不伸手接飞刀
        raw_bk_obi = bk.obi(3)
        if raw_bk_obi is not None and math.isfinite(raw_bk_obi):
            bk_obi_s = float(raw_bk_obi) * s
            if bk_obi_s < ENTRY_MIN_BOOK_OBI:
                reject_notes.append(f"{'UP' if s>0 else 'DN'} 本盘口卖压逆向(obi={bk_obi_s:+.2f})")
                continue
        # 前置急撤盾对齐：若下单瞬间已触发任一外部逆向撤单线，直接拦在门外，避免发单10ms原地自撤并白罚3秒冷静期
        if ctx.xex_lead_bps is not None and ctx.xex_lead_bps * s < ENTRY_XEX_MIN_BPS:
            reject_notes.append(f"{'UP' if s>0 else 'DN'} xex逆向({ctx.xex_lead_bps*s:+.2f}bp)")
            continue
        perp_s = ctx.perp_lead_bps * s
        if perp_s <= CANCEL_PERP_BPS:
            reject_notes.append(f"{'UP' if s>0 else 'DN'} 永续逆向({perp_s:+.2f}bp)")
            continue
        p_obi_s = (ctx.perp_obi_5 * s) if ctx.perp_obi_5 is not None else None
        p_ofi_s = (ctx.perp_ofi_5s * s) if ctx.perp_ofi_5s is not None else None
        if (p_obi_s is not None and p_obi_s <= CANCEL_PERP_OBI) and (p_ofi_s is not None and p_ofi_s <= CANCEL_PERP_OFI):
            reject_notes.append(f"{'UP' if s>0 else 'DN'} 永续深度+OFI逆向({p_obi_s:+.2f}/{p_ofi_s:+.2f})")
            continue
        if (p_obi_s is not None and p_obi_s <= CANCEL_PERP_FAST_OBI) and (perp_s <= CANCEL_PERP_FAST_LEAD_BPS):
            reject_notes.append(f"{'UP' if s>0 else 'DN'} 永续深度+价差逆向({p_obi_s:+.2f}/{perp_s:+.2f}bp)")
            continue
        mom3_s = (ctx.mom_3s_bps * s) if ctx.mom_3s_bps is not None else None
        if mom3_s is not None and mom3_s <= CANCEL_MOM3_BPS:
            reject_notes.append(f"{'UP' if s>0 else 'DN'} 币安3s逆向({mom3_s:+.2f}bp)")
            continue
        sh = check_v5e_physics_shield(ctx, s, left_s)
        if not sh.passed:
            reject_notes.append(f"{'UP' if s>0 else 'DN'} {sh.reason}")
            continue
        assert sh.l1_pull is not None and sh.iv_ratio is not None
        best_e = edge_c
        chosen_s = s
        chosen_tuple = (px, sb, sa, edge_c, p_side, sh.l1_pull, sh.iv_ratio)

    if chosen_s == 0 or chosen_tuple is None:
        empty_msg = "无满足[50-95¢]与+1¢抢队首方向" if req_top_improve else f"无满足[50-95¢]与Edge>={MIN_EDGE_C:.0f}¢方向"
        return None, ("；".join(reject_notes[:2]) if reject_notes else empty_msg)

    px, sb, sa, edge_c, p_side, l1_pull, iv_ratio = chosen_tuple

    # Compute exact Predict 5-sig-digit BUY shares guaranteeing notional >= max($1.00, order_usd)
    try:
        shares = compute_buy_shares(px, lim.order_usd)
        amounts = limit_order_amounts(True, px, shares)
        exact_px = amounts["price_per_share"] / 1e18
        exact_shares = amounts["amount"] / 1e18
        notional_u = amounts["notional"] / 1e18
    except Exception as exc:
        return None, f"下单量计算失败({exc})"

    # Live Risk Cage checks (per-market cap, same-15m-slot cap, cross-window open cap, -$50 worst-case cap)
    if market_risk_usd + notional_u > lim.max_market_usd + 1e-6:
        return None, f"单市场风险超限({market_risk_usd+notional_u:.2f}>{lim.max_market_usd:.2f}U)"
    if slot_risk_usd + notional_u > cfg.max_slot_risk_usd + 1e-6:
        return None, f"单局三币总风险超限({slot_risk_usd+notional_u:.2f}>{cfg.max_slot_risk_usd:.2f}U)"
    if unsettled_risk_usd + notional_u > cfg.max_open_usd + 1e-6:
        return None, f"跨窗口总敞口超限({unsettled_risk_usd+notional_u:.2f}>{cfg.max_open_usd:.2f}U)"
    if (cum_realized_pnl - unsettled_risk_usd - notional_u) <= -cfg.max_total_loss_usd:
        return None, (
            f"最坏总亏将触碰-{cfg.max_total_loss_usd:.0f}U止损线"
            f"(已结{cum_realized_pnl:+.2f}U 在途{unsettled_risk_usd:.2f}U 本单{notional_u:.2f}U)"
        )

    side_str = "up" if chosen_s > 0 else "down"
    ctx_json = build_feature_snapshot_json(ctx, now_ms, p_up, chosen_s, exact_px)
    return EntryIntent(
        spec_key=ctx.spec_key,
        slug=ctx.slug,
        asset=ctx.asset,
        tf=ctx.tf,
        side=side_str,
        side_sign=chosen_s,
        price=exact_px,
        shares=exact_shares,
        notional_u=notional_u,
        model_p_side=p_side,
        edge_c=edge_c,
        placed_bid=sb,
        placed_ask=sa,
        l1_pull=l1_pull,
        iv_ratio=iv_ratio,
        ctx_json=ctx_json,
    ), "OK"

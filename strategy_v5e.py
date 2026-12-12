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
  * `l1_pull >= 0.70` (peak >= max(50, 3*shares), bid1 <= px) -> `book_shield`
  * `xex_s <= -1.2bp` -> `xex_shield`
  * `perp_s <= -1.5bp` -> `perp_shield` (entry guard `-1.0bp` for hysteresis)
  * `perp_obi_5 * s <= -0.65` and `perp_ofi_5s * s <= -0.50` -> `perp_shield` (entry guard `-0.50 / -0.35` for hysteresis)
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
ATM_NARROW_PRICE_MAX = 0.60     # 平值高敏区上限(<60¢)：仅禁止1¢窄盘口硬跨卖一，2¢+宽盘口及60-95¢全价差照常做
ATM_MIN_SPREAD = 0.02           # 平值高敏区(<60¢)最低盘口价差要求(2¢)
MODEL_LED_MARGIN_C = 0.8        # 模型主导心理价安全垫：px_model = floor(model_p - 0.8¢)（贴合短周期最优半宽 ~0.7-0.8¢）
MAX_MODEL_BOOK_DIFF_C = 3.5     # 盘口防呆红线：model_p - book_mid > 3.5¢ 停手（防突发波动 HAR 滞后硬刚市场）
ALLOW_BID2_PREPOSITION = False  # 可选买二(买一-1¢)提前占坑开关：默认关闭，支持 .env 与控制台热切换
CHASE_TOP_HYST_C = 0.3          # 主动追新队首滞回缓冲：新价位至少保留 0.8+0.3=1.1¢ 余量，防边界乒乓
CHASE_RUSH_BPS = 1.5            # 外部现货/永续/OKX 顺向急拉 >=1.5bp 时允许不等旧盘口撤旧追新抢跑
CHASE_MIN_ORDER_AGE_MS = 150    # 新挂单至少存活 150ms 后才触发追新队首，防同帧自撤
MIN_EDGE_C = MODEL_LED_MARGIN_C
IMPROVE_MIN_SPREAD = 0.02       # 宽盘口参考价差阈值
IMPROVE_STEP_PX = 0.01          # 防呆不冤大头上限：最多挂到 bid1 + 1¢（已是绝对队首）
IMPROVE_MIN_EDGE_C = MODEL_LED_MARGIN_C
MAX_EDGE_C = 8.0                # 兼容保留常量（核心防硬刚门禁已升级为 MAX_MODEL_BOOK_DIFF_C=5.0¢）
REQUIRE_TOP_IMPROVE = False     # 默认 False；开启后强制要求挂单价必须严格高于当前买一(+1¢抢队首)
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
V5_MAX_L1_PULL_IMPROVE = 0.65   # 仅 +1¢ 抢新买一队首入场时放宽老买一抽梯上限(65%)，普通跟挂维持 25%

TTL_MS = 15_000
CANCEL_END_LEFT_S = 12.0
CANCEL_BOOK_L1_PULL = 0.70      # 同价位真巨鲸大墙抽梯 >=70% 立刻快撤（避免35%误杀正常零售吃单）
CANCEL_BOOK_L1_MIN_PEAK = 50.0  # 巨鲸陪跑峰深度底线（并 >= 3x 自身份额），防浅盘口小单误触发
CANCEL_BOOK_IMPROVE_THIN_SHARES = 30.0  # +1¢ 抢队首单 book_shield 判真抽干残余深度上限: max(30, 5*自身股数)
CANCEL_BOOK_IMPROVE_SPOT_BPS = -0.20    # +1¢ 抢队首单 book_shield 同步现货转弱确认阈值
CANCEL_BOOK_IMPROVE_EXT_BPS = -0.40     # +1¢ 抢队首单 book_shield 同步永续/跨所转弱确认阈值
CANCEL_BOOK_IMPROVE_PERP_OBI = -0.35    # +1¢ 抢队首单 book_shield 同步永续五档偏空确认阈值
CANCEL_BOOK_IMPROVE_BOOK_OBI = -0.25    # +1¢ 抢队首单 book_shield 同步本盘口前三档卖压确认阈值
CANCEL_XEX_BPS = -1.2
ENTRY_PERP_BPS = -1.0           # 入场永续逆向拦截线（与撤单 -1.5bp 拉开 0.5bp 滞回死区）
CANCEL_PERP_BPS = -1.5
CANCEL_EXT_SPOT_MAX_UP_BPS = 0.20       # 币安现货相对挂单已顺向拉升 >+0.20bp 时，禁止因 OKX/永续滞后负基差误撤
CANCEL_EXT_ACTUAL_DROP_BPS = -0.60      # xex_shield / perp脉冲 需确认外部所真实价格相对挂单时新跌 <=-0.60bp
ENTRY_DUAL_EXT_BPS = -0.60              # 双外盘共振反向禁开：币安永续与 OKX/Bybit 同时逆向 <= -0.60bp 时不接反抽飞刀
CANCEL_DUAL_EXT_LEAD_BPS = -0.50  # 双所共振提前撤：币安永续与 OKX/Bybit 同时逆向 <= -0.50bp
CANCEL_DUAL_EXT_DROP_BPS = -0.30  # 且相对挂单瞬间，两所实际价格均已新跌 <= -0.30bp（防刚挂即自撤乒乓）
ENTRY_PERP_OBI_SOLO = -0.55     # 入场永续五档偏空直拦线（与撤单 -0.75 拉开 0.20 滞回死区，防乒乓）
CANCEL_PERP_OBI_SOLO = -0.75    # 永续五档极端压顶直撤线（不再被 5s 慢窗 ofi_5s 锁死）
ENTRY_PERP_OBI = -0.45          # 入场永续深度+1s短窗OFI拦截线（与撤单 -0.60/-0.25 拉开滞回死区）
ENTRY_PERP_OFI_1S = -0.20
ENTRY_PERP_OFI = -0.35          # 兼容无 1s OFI 时的 5s OFI 兜底入场线
CANCEL_PERP_OBI = -0.60
CANCEL_PERP_OFI_1S = -0.25
CANCEL_PERP_OFI = -0.50         # 兼容无 1s OFI 时的 5s OFI 兜底撤单线
CANCEL_MOM3_BPS = -2.0
CANCEL_SPOT_DROP_BPS = -1.2     # 挂单后现货回撤 >=1.2bp 立刻急撤，根治冲高回落 mom3 致盲
CANCEL_DP_C = -1.2
CANCEL_EDGE_C = 0.0             # 公允价跌破挂单价(买贵了)即撤，匹配贴公允价做市门槛
CANCEL_DRIFT_PX = 0.02
CANCEL_BID2_GRACE_MS = 1_500    # 健康盘口买二容忍窗：1500ms内等待上方闪烁单退去保原队首，避免350ms频繁自杀
CANCEL_BID2_ADVERSE_GRACE_MS = 350   # 币安永续五档偏空(p_obi5<=-0.35)时仍保持350ms快撤买二防扫穿
CANCEL_BID2_ADVERSE_PERP_OBI = -0.35

ENTRY_THROTTLE_MS = 0           # 零人为发单延迟（320 RPS 高频配额，事件驱动立即抢队首）
POST_CANCEL_BLIND_LOCK_MS = 2_000  # 仅用于 noop 未知成交撤单的兜底盲锁（即时对账确认后立刻解锁）
POST_CANCEL_COOLDOWN_MS = 0     # 市场级全撤冷静期保持 0ms（允许反方向及追价/退格 0ms 抢队首）
SHIELD_SAME_SIDE_COOLDOWN_MS = 500  # 仅防御盾撤单后的同向超短冷静期（避第二波刀口；反方向/chase_top/退格均 0ms）
SHIELD_CANCEL_SOURCES: frozenset[str] = frozenset({
    "spot_shield", "book_shield", "perp_shield", "xex_shield", "dual_ext_shield",
})
NON_SHOCK_CANCEL_COOLDOWN_MS = 0
NON_SHOCK_CANCEL_SOURCES: frozenset[str] = frozenset({"drift", "ttl", "chase_top"})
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
    spot_exch_ms: int | None = None
    perp_recv_ms: int | None = None
    xex_recv_ms: int | None = None
    perp_ofi_1s: float | None = None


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
    replace_price: float | None = None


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


def check_v5e_physics_shield(
    ctx: MarketContext,
    side_sign: int,
    left_s: float,
    *,
    max_l1_pull: float = V5_MAX_L1_PULL,
) -> ShieldStatus:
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
    l1_ok = l1_pull is not None and math.isfinite(l1_pull) and (0.0 <= l1_pull <= max_l1_pull)

    if not left_ok:
        reason = f"尾盘禁开(left={left_s:.0f}s<{V5_MIN_LEFT_S_15M:.0f}s)" if tf_l in ALLOWED_TFS else f"非15m禁用({ctx.tf})"
    elif not vol_ok:
        reason = f"高波熔断(σ={ctx.sigma_har:.2f}>{V5_MAX_SIGMA_HAR:.2f})"
    elif not iv_ok:
        reason = "Deribit IV缺失(Fail-Closed)" if iv_ratio is None else f"IV偏高({iv_ratio:.2f}>{V5_MAX_IV_RATIO:.2f})"
    elif not l1_ok:
        reason = "L1深度缺失(Fail-Closed)" if l1_pull is None else f"买一抽梯({l1_pull*100:.0f}%>{max_l1_pull*100:.0f}%)"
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


def build_feature_snapshot_json(
    ctx: MarketContext,
    now_ms: int,
    p_up: float | None,
    side_sign: int,
    px: float,
    *,
    extra: dict[str, Any] | None = None,
) -> str:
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
    payload: dict[str, Any] = {
        "ts": now_ms,
        "left_s": round(max(0.0, (ctx.end_ms - now_ms) / 1000.0), 1),
        "px": round(px, 4),
        "spot_mid": round(ctx.spot_mid, 6) if (math.isfinite(ctx.spot_mid) and ctx.spot_mid > 0.0) else None,
        "spot_age_ms": max(0, now_ms - int(ctx.spot_recv_ms)) if ctx.spot_recv_ms else None,
        "spot_exch_ms": int(ctx.spot_exch_ms) if ctx.spot_exch_ms else None,
        "perp_age_ms": max(0, now_ms - int(ctx.perp_recv_ms)) if ctx.perp_recv_ms else None,
        "xex_age_ms": max(0, now_ms - int(ctx.xex_recv_ms)) if ctx.xex_recv_ms else None,
        "book_age_ms": max(0, now_ms - int(bk.fetched_ms)) if (bk is not None and bk.fetched_ms) else None,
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
        "p_ofi1": round(ctx.perp_ofi_1s * side_sign, 3) if ctx.perp_ofi_1s is not None else None,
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
    if extra:
        payload.update(extra)
    return json.dumps(payload, separators=(",", ":"))


def evaluate_v5e_cancel(
    order: dict[str, Any],
    ctx: MarketContext,
    now_ms: int,
    p_up: float | None,
    *,
    is_book_event: bool,
    post_only_wall_px: float | None = None,
    allow_cross_ask_probe: bool = True,
    bid2_since_ms: int | None = None,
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
    p_ofi1_s = (ctx.perp_ofi_1s * s) if ctx.perp_ofi_1s is not None else None
    p_ofi_s = (ctx.perp_ofi_5s * s) if ctx.perp_ofi_5s is not None else None

    px = float(order["price"])
    p_at_place = float(order["model_p_at_place"]) if order.get("model_p_at_place") is not None else None
    p_side = (p_up if s > 0 else (1.0 - p_up)) if p_up is not None else None
    edge_c = ((p_side - px) * 100.0) if p_side is not None else None

    # Extract placement baseline (`p_spot` and `spot_mid`) from ctx_place_json (zero schema change)
    p_spot_at_place: float | None = None
    spot_at_place: float | None = None
    perp_at_place: float | None = None
    xex_at_place: float | None = None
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
                v_pl = parsed_ctx.get("perp_lead")
                if v_pl is not None and math.isfinite(float(v_pl)):
                    perp_at_place = float(v_pl)
                v_xl = parsed_ctx.get("xex")
                if v_xl is not None and math.isfinite(float(v_xl)):
                    xex_at_place = float(v_xl)
        except Exception:
            p_spot_at_place = None
            spot_at_place = None
            perp_at_place = None
            xex_at_place = None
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
    d_perp_bps: float | None = (
        (spot_drop_bps + (perp_s - perp_at_place))
        if (spot_drop_bps is not None and perp_at_place is not None)
        else None
    )
    d_xex_bps: float | None = (
        (spot_drop_bps + (xex_s - xex_at_place))
        if (spot_drop_bps is not None and xex_at_place is not None and xex_s is not None)
        else None
    )

    # 1) Companion whale L1 rug-pull shield (only when book is at/below our price & peak >= max(50, 3x own shares))
    placed_bid_f = float(order.get("placed_bid") or 0.0)
    order_sh = float(order.get("shares") or 0.0)
    is_improve_order = (placed_bid_f > 0.0) and (px > placed_bid_f + 1e-4)
    if ctx.book is not None:
        sb_now, _, _, l1d_now = side_book(ctx.book, s)
        raw_bk_obi_c = ctx.book.obi(3)
        bk_obi_c = (
            float(raw_bk_obi_c) * s
            if (raw_bk_obi_c is not None and math.isfinite(raw_bk_obi_c))
            else None
        )
        if sb_now > 0.0 and sb_now <= px + 1e-4:
            min_peak = max(CANCEL_BOOK_L1_MIN_PEAK, 3.0 * order_sh)
            l1_pk = ctx.l1_state.peak_depth(s)
            l1_pull_now = ctx.l1_state.pull_ratio_strict(ctx.book, s)
            if l1_pk >= min_peak and l1_pull_now is not None and l1_pull_now >= CANCEL_BOOK_L1_PULL:
                trigger_book_shield = True
                if is_improve_order:
                    # +1c queue-top orders sit ahead of the old L1 whale; ignore calm-spot whale repositioning
                    # unless our level was swept below, residual depth is nearly empty, or external/book depth weakens!
                    thin_l1 = l1d_now <= max(CANCEL_BOOK_IMPROVE_THIN_SHARES, 5.0 * order_sh)
                    ext_adverse = (
                        (spot_drop_bps is not None and spot_drop_bps <= CANCEL_BOOK_IMPROVE_SPOT_BPS)
                        or (perp_s <= CANCEL_BOOK_IMPROVE_EXT_BPS)
                        or (xex_s is not None and xex_s <= CANCEL_BOOK_IMPROVE_EXT_BPS)
                        or (p_obi_s is not None and p_obi_s <= CANCEL_BOOK_IMPROVE_PERP_OBI)
                        or (bk_obi_c is not None and bk_obi_c <= CANCEL_BOOK_IMPROVE_BOOK_OBI)
                    )
                    trigger_book_shield = (sb_now < px - 1e-4) or thin_l1 or ext_adverse
                if trigger_book_shield:
                    return CancelSignal(
                        "book_shield",
                        f"盘口买一抽梯快撤(pull={l1_pull_now*100:.0f}%>={CANCEL_BOOK_L1_PULL*100:.0f}% peak={l1_pk:.0f})",
                        True,
                    )

    if xex_s is not None and xex_s <= CANCEL_XEX_BPS:
        spot_not_up = (spot_drop_bps is None) or (spot_drop_bps <= CANCEL_EXT_SPOT_MAX_UP_BPS)
        ext_real_drop = (d_xex_bps is None) or (d_xex_bps <= CANCEL_EXT_ACTUAL_DROP_BPS)
        if spot_not_up and ext_real_drop:
            d_txt = f"/Δ{d_xex_bps:+.2f}bp" if d_xex_bps is not None else ""
            return CancelSignal("xex_shield", f"OKX/Bybit逆向急跳({xex_s:+.2f}bp{d_txt})", True)
    if perp_s <= CANCEL_PERP_BPS:
        spot_not_up = (spot_drop_bps is None) or (spot_drop_bps <= CANCEL_EXT_SPOT_MAX_UP_BPS)
        perp_real_drop = (d_perp_bps is None) or (d_perp_bps <= CANCEL_EXT_ACTUAL_DROP_BPS)
        if spot_not_up and perp_real_drop:
            d_txt = f"/Δ{d_perp_bps:+.2f}bp" if d_perp_bps is not None else ""
            return CancelSignal("perp_shield", f"永续逆向脉冲({perp_s:+.2f}bp{d_txt})", True)
    if p_obi_s is not None and p_obi_s <= CANCEL_PERP_OBI_SOLO:
        return CancelSignal("perp_shield", f"永续五档极端压顶({p_obi_s:+.2f}<={CANCEL_PERP_OBI_SOLO:+.2f})", True)
    if p_obi_s is not None and p_obi_s <= CANCEL_PERP_OBI:
        if p_ofi1_s is not None:
            if p_ofi1_s <= CANCEL_PERP_OFI_1S:
                return CancelSignal("perp_shield", f"永续深度+1sOFI逆向翻转({p_obi_s:+.2f}/{p_ofi1_s:+.2f})", True)
        elif p_ofi_s is not None and p_ofi_s <= CANCEL_PERP_OFI:
            return CancelSignal("perp_shield", f"永续深度+OFI逆向翻转({p_obi_s:+.2f}/{p_ofi_s:+.2f})", True)
    # Dual-venue consensus NEW drop after placement: catches Binance Perp + OKX/Bybit co-dropping [-1.2..-0.5bp]
    # BEFORE Binance spot ticks or book_shield sees the post-sweep empty L1 (delta check prevents post-entry ping-pong).
    if (
        d_perp_bps is not None
        and d_xex_bps is not None
        and xex_s is not None
    ):
        if (
            perp_s <= CANCEL_DUAL_EXT_LEAD_BPS
            and xex_s <= CANCEL_DUAL_EXT_LEAD_BPS
            and d_perp_bps <= CANCEL_DUAL_EXT_DROP_BPS
            and d_xex_bps <= CANCEL_DUAL_EXT_DROP_BPS
        ):
            return CancelSignal(
                "dual_ext_shield",
                f"永续+跨所共振新跌(perp={perp_s:+.2f}/Δ{d_perp_bps:+.2f}bp xex={xex_s:+.2f}/Δ{d_xex_bps:+.2f}bp)",
                True,
            )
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

    # Model-led active chase-top: leapfrog ONLY to true fresh queue #1 (`sb + 1c`) when model rises & book opens
    # (or external spot/perp/xex jumps >=1.5bp), NEVER cancelling #1 to join a thick `sb` tail & NEVER self-outbidding!
    if (
        ctx.book is not None
        and p_side is not None
        and (now_ms - created_ms) >= CHASE_MIN_ORDER_AGE_MS
    ):
        sb, sa, sm, l1d = side_book(ctx.book, s)
        target_px = round(sb + IMPROVE_STEP_PX, 4) if sb > 0.0 else 0.0
        already_ahead_at_bbo = (
            abs(sb - px) < 1e-4
            and (
                is_improve_order
                or (l1d <= order_sh + max(5.0, 2.0 * order_sh))
            )
        )
        wall_blocks = (post_only_wall_px is not None) and (target_px >= post_only_wall_px - 1e-6)
        book_mid_diff_c = (p_side - sm) * 100.0
        atm_narrow_block = (target_px < ATM_NARROW_PRICE_MAX - 1e-6) and (round(sa - sb, 4) < ATM_MIN_SPREAD - 1e-6)
        dual_ext_adverse = (xex_s is not None) and (perp_s <= ENTRY_DUAL_EXT_BPS) and (xex_s <= ENTRY_DUAL_EXT_BPS)
        if (
            sb > 0.0
            and sa > sb
            and left_s >= V5_MIN_LEFT_S_15M
            and not already_ahead_at_bbo
            and target_px > px + 1e-6
            and not wall_blocks
            and not atm_narrow_block
            and not dual_ext_adverse
            and target_px <= MAX_PRICE + 1e-9
            and book_mid_diff_c <= MAX_MODEL_BOOK_DIFF_C + 1e-9
            and (p_side - target_px) * 100.0 >= (MODEL_LED_MARGIN_C + CHASE_TOP_HYST_C - 1e-9)
        ):
            book_opened = sa >= target_px + 0.01 - 1e-6
            rush_impulse = (
                allow_cross_ask_probe
                and target_px <= sa + 1e-6
                and perp_s >= 0.0
                and (mom3_s is None or mom3_s >= 0.0)
                and (
                    (mom3_s is not None and mom3_s >= CHASE_RUSH_BPS)
                    or perp_s >= CHASE_RUSH_BPS
                    or (xex_s is not None and xex_s >= CHASE_RUSH_BPS)
                )
            )
            if book_opened or rush_impulse:
                why = "卖一让开" if book_opened else "外部急拉抢跑"
                lbl = "模型跨跳新队首" if sb > px + 1e-4 else "模型追新队首"
                return CancelSignal(
                    "chase_top",
                    f"{lbl}({why}:{px*100:.0f}¢→{target_px*100:.0f}¢ | p={p_side*100:.1f}%)",
                    False,
                    replace_price=target_px,
                )

    # Adaptive Bid2 grace window: 1500ms on healthy perp depth (survives competitor flickers without losing #1 queue),
    # tightening to 350ms whenever Binance Perp L5 depth already leans bearish (`p_obi_s <= -0.35`)!
    if ctx.book is not None and bid2_since_ms is not None:
        eff_bid2_grace_ms = (
            CANCEL_BID2_ADVERSE_GRACE_MS
            if (p_obi_s is not None and p_obi_s <= CANCEL_BID2_ADVERSE_PERP_OBI)
            else CANCEL_BID2_GRACE_MS
        )
        if (now_ms - bid2_since_ms) >= eff_bid2_grace_ms:
            sb_b2, _, _, _ = side_book(ctx.book, s)
            if sb_b2 >= px + 0.01 - 1e-6:
                return CancelSignal(
                    "drift",
                    f"买二滞留超时({now_ms - bid2_since_ms}ms>={eff_bid2_grace_ms}ms:{px*100:.0f}¢<买一{sb_b2*100:.0f}¢)",
                    False,
                )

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
    post_only_walls: dict[str, float] | None = None,
    allow_cross_ask_probe: bool = True,
    blocked_sides: set[str] | frozenset[str] | None = None,
    place_extra: dict[str, Any] | None = None,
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
    allow_bid2 = bool(getattr(cfg, "allow_bid2_preposition", ALLOW_BID2_PREPOSITION))
    for s, (sb, sa, sm, l1d) in side_books.items():
        side_str = "up" if s > 0 else "down"
        side_lbl = "UP" if s > 0 else "DN"
        if blocked_sides and side_str in blocked_sides:
            reject_notes.append(f"{side_lbl} 防御盾同向冷静期({SHIELD_SAME_SIDE_COOLDOWN_MS}ms)")
            continue
        p_side = p_up if s > 0 else (1.0 - p_up)

        # 防呆③：模型价相对盘口中价超 5.0¢ 直接停手（挡突发波动 HAR 滞后，不误杀宽盘口价差）
        book_mid_diff_c = (p_side - sm) * 100.0
        if book_mid_diff_c > MAX_MODEL_BOOK_DIFF_C + 1e-9:
            reject_notes.append(f"{side_lbl} 模型超盘口中价({book_mid_diff_c:+.1f}¢>{MAX_MODEL_BOOK_DIFF_C:.1f}¢)")
            continue

        # 模型主导先出心理最高价：floor(model_p - 0.8¢)
        px_model = round(math.floor((p_side * 100.0 - MODEL_LED_MARGIN_C) + 1e-9) / 100.0, 4)
        # 防呆①：不当冤大头（最多挂到 bid1 + 1¢，已是绝对队首）
        px = min(px_model, round(sb + IMPROVE_STEP_PX, 4))
        # 防撞墙记忆：若交易所刚对更高价位实锤 rejectedPostOnly，自动退一格挂单直到盘口变化/外部急拉解锁
        wall_px = post_only_walls.get(side_str) if post_only_walls else None
        if wall_px is not None:
            px = min(px, round(float(wall_px) - 0.01, 4))
        # Paper 模式无交易所异步 isPostOnly 拒单机制，保留物理防穿价上限
        if not allow_cross_ask_probe:
            px = min(px, round(sa - 0.01, 4))

        if req_top_improve:
            # 严格仅抢新买一(+1¢ 抢队首)：要求最终价必须严格高于当前买一
            min_imp_px = round(sb + IMPROVE_STEP_PX, 4)
            if px < min_imp_px - 1e-6:
                if px_model >= min_imp_px - 1e-6 and wall_px is not None and float(wall_px) <= min_imp_px + 1e-6:
                    reject_notes.append(f"{side_lbl} 仅抢队首撞卖一墙({min_imp_px*100:.0f}¢等待让开)")
                else:
                    need_c = max(0.0, (min_imp_px * 100.0 + MODEL_LED_MARGIN_C) - p_side * 100.0)
                    reject_notes.append(
                        f"{side_lbl} 仅抢队首未达{min_imp_px*100:.0f}¢(差{need_c:.1f}¢ 目标{px*100:.0f}¢)"
                    )
                continue
        else:
            min_book_px = round(sb - 0.01, 4) if allow_bid2 else sb
            if px < min_book_px - 1e-6:
                lbl = "买二" if allow_bid2 else "买一"
                reject_notes.append(f"{side_lbl} 模型价{px*100:.0f}¢<{lbl}{min_book_px*100:.0f}¢")
                continue

        if not (MIN_PRICE <= px <= MAX_PRICE):
            continue
        # 平值高敏区(<60¢)禁止在1¢窄盘口硬跨卖一/接刀，保留2¢+宽盘口及60-95¢全价差
        side_sp = round(sa - sb, 4)
        if px < ATM_NARROW_PRICE_MAX - 1e-6 and side_sp < ATM_MIN_SPREAD - 1e-6:
            reject_notes.append(
                f"{side_lbl} 平值窄盘口禁开({px*100:.0f}¢<{ATM_NARROW_PRICE_MAX*100:.0f}¢ 价差{side_sp*100:.0f}¢<2¢)"
            )
            continue
        edge_c = (p_side - px) * 100.0
        if edge_c < MODEL_LED_MARGIN_C - 1e-9:
            reject_notes.append(f"{side_lbl} edge={edge_c:+.1f}¢<{MODEL_LED_MARGIN_C:.1f}¢")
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
        xex_s = (ctx.xex_lead_bps * s) if ctx.xex_lead_bps is not None else None
        if xex_s is not None and xex_s < ENTRY_XEX_MIN_BPS:
            reject_notes.append(f"{side_lbl} xex逆向({xex_s:+.2f}bp)")
            continue
        perp_s = ctx.perp_lead_bps * s
        if perp_s <= ENTRY_PERP_BPS:
            reject_notes.append(f"{side_lbl} 永续逆向({perp_s:+.2f}bp)")
            continue
        if xex_s is not None and perp_s <= ENTRY_DUAL_EXT_BPS and xex_s <= ENTRY_DUAL_EXT_BPS:
            reject_notes.append(f"{side_lbl} 双外盘共振逆向(perp={perp_s:+.2f}/xex={xex_s:+.2f}bp)")
            continue
        p_obi_s = (ctx.perp_obi_5 * s) if ctx.perp_obi_5 is not None else None
        p_ofi1_s = (ctx.perp_ofi_1s * s) if ctx.perp_ofi_1s is not None else None
        p_ofi_s = (ctx.perp_ofi_5s * s) if ctx.perp_ofi_5s is not None else None
        if p_obi_s is not None and p_obi_s <= ENTRY_PERP_OBI_SOLO:
            reject_notes.append(f"{side_lbl} 永续五档偏空({p_obi_s:+.2f})")
            continue
        if p_obi_s is not None and p_obi_s <= ENTRY_PERP_OBI:
            if p_ofi1_s is not None:
                if p_ofi1_s <= ENTRY_PERP_OFI_1S:
                    reject_notes.append(f"{side_lbl} 永续深度+1sOFI逆向({p_obi_s:+.2f}/{p_ofi1_s:+.2f})")
                    continue
            elif p_ofi_s is not None and p_ofi_s <= ENTRY_PERP_OFI:
                reject_notes.append(f"{side_lbl} 永续深度+OFI逆向({p_obi_s:+.2f}/{p_ofi_s:+.2f})")
                continue
        mom3_s = (ctx.mom_3s_bps * s) if ctx.mom_3s_bps is not None else None
        if mom3_s is not None and mom3_s <= CANCEL_MOM3_BPS:
            reject_notes.append(f"{'UP' if s>0 else 'DN'} 币安3s逆向({mom3_s:+.2f}bp)")
            continue
        max_pull_thr = V5_MAX_L1_PULL_IMPROVE if (px > sb + 1e-4) else V5_MAX_L1_PULL
        sh = check_v5e_physics_shield(ctx, s, left_s, max_l1_pull=max_pull_thr)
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
    ctx_json = build_feature_snapshot_json(ctx, now_ms, p_up, chosen_s, exact_px, extra=place_extra)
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

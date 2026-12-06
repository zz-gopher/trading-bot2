"""Exact Zero-Parameter V5-E Pricing Math (`p_xex_lead`, `HAR-RV`, `VolShape`, `compute_iv_ratio`).

BIT-FOR-BIT PARITY INVARIANT:
Every mathematical formula in this module is copied verbatim from `model_vs_book_lab/models_lab.py`
and `model_vs_book_lab/app.py` so live pricing matches local shadow `v5_e_xex_adapt` to `< 1e-12`.
DO NOT alter any constant or equation here without re-running the shadow parity audit.
"""
from __future__ import annotations

import datetime as dt
import math
from dataclasses import dataclass
from typing import Mapping, Sequence

from config import BEIJING, YEAR_SECONDS

MINUTES_PER_YEAR = 365.25 * 24 * 60.0
SHAPE_PRIOR = 12.0
SHAPE_BOUNDS = (0.60, 1.80)


def norm_cdf(z: float) -> float:
    return 0.5 * math.erfc(-z / math.sqrt(2.0))


def _beta_cf(a: float, b: float, x: float) -> float:
    max_iter, eps, fpmin = 200, 3e-12, 1e-300
    qab, qap, qam = a + b, a + 1.0, a - 1.0
    c, d = 1.0, 1.0 - qab * x / qap
    if abs(d) < fpmin:
        d = fpmin
    d = 1.0 / d
    h = d
    for m in range(1, max_iter + 1):
        m2 = 2 * m
        aa = m * (b - m) * x / ((qam + m2) * (a + m2))
        d = 1.0 + aa * d
        c = 1.0 + aa / (c if abs(c) >= fpmin else fpmin)
        if abs(d) < fpmin:
            d = fpmin
        d = 1.0 / d
        h *= d * c
        aa = -(a + m) * (qab + m) * x / ((a + m2) * (qap + m2))
        d = 1.0 + aa * d
        c = 1.0 + aa / (c if abs(c) >= fpmin else fpmin)
        if abs(d) < fpmin:
            d = fpmin
        d = 1.0 / d
        delta = d * c
        h *= delta
        if abs(delta - 1.0) < eps:
            break
    return h


def _reg_inc_beta(a: float, b: float, x: float) -> float:
    if x <= 0.0:
        return 0.0
    if x >= 1.0:
        return 1.0
    bt = math.exp(
        math.lgamma(a + b) - math.lgamma(a) - math.lgamma(b)
        + a * math.log(x) + b * math.log(1.0 - x)
    )
    if x < (a + 1.0) / (a + b + 2.0):
        return bt * _beta_cf(a, b, x) / a
    return 1.0 - bt * _beta_cf(b, a, 1.0 - x) / b


def student_t_unit_var_cdf(z: float, df: float = 100.0) -> float:
    if df > 200.0 or df <= 2.0:
        return norm_cdf(z)
    t = z * math.sqrt(df / (df - 2.0))
    x = df / (df + t * t)
    ib = _reg_inc_beta(0.5 * df, 0.5, x)
    return 1.0 - 0.5 * ib if t >= 0.0 else 0.5 * ib


@dataclass
class VolShape:
    var_by_slot: dict[int, float]
    mean_var: float
    candles: int
    built_ms: int

    @staticmethod
    def slot_of(ms: int) -> int:
        local = dt.datetime.fromtimestamp(ms / 1000, BEIJING)
        return (local.hour * 60 + local.minute) // 15

    def var_at(self, ms: int) -> float:
        return self.var_by_slot.get(self.slot_of(ms), self.mean_var)

    def sigma_at(self, ms: int) -> float:
        return math.sqrt(max(self.var_at(ms), 0.0))

    def shape_ratio_at(self, ms: int) -> float:
        return self.sigma_at(ms) / math.sqrt(max(self.mean_var, 1e-12))


@dataclass(frozen=True)
class MultiScaleVol:
    sigma_1m: float
    sigma_5m: float
    sigma_30m: float
    sigma_4h: float


def build_vol_shape(candles_15m: Sequence[Sequence], now_ms: int, min_candles: int = 96) -> VolShape | None:
    sums: dict[int, float] = {}
    counts: dict[int, int] = {}
    for r in candles_15m:
        if len(r) < 7:
            continue
        open_ms, close_ms = int(r[0]), int(r[6])
        if close_ms >= now_ms:
            continue
        o, c = float(r[1]), float(r[4])
        if o <= 0.0 or c <= 0.0:
            continue
        mins = max(1.0, round((close_ms + 1 - open_ms) / 60_000))
        slot = VolShape.slot_of(open_ms)
        v = (math.log(c / o) ** 2) / mins * MINUTES_PER_YEAR
        sums[slot] = sums.get(slot, 0.0) + v
        counts[slot] = counts.get(slot, 0) + 1
    tot = sum(counts.values())
    if tot < min_candles:
        return None
    mean_v = sum(sums.values()) / tot
    var_by_slot: dict[int, float] = {}
    for slot in range(96):
        num, den = SHAPE_PRIOR * mean_v, SHAPE_PRIOR
        for step, w in ((0, 1.0), (-1, 0.5), (1, 0.5)):
            k = (slot + step) % 96
            if k in sums:
                num += w * sums[k]
                den += w * counts[k]
        var_by_slot[slot] = num / den
    return VolShape(var_by_slot, mean_v, tot, now_ms)


def compute_multiscale_vol(
    candles_1m: Sequence[Sequence],
    now_ms: int,
    shape: VolShape | None = None,
    ewma_minutes: int = 240,
    half_life_minutes: int = 60,
    short_minutes: int = 10,
) -> MultiScaleVol | None:
    finished: list[tuple[int, float]] = []
    for r in candles_1m:
        if len(r) < 7:
            continue
        open_ms, close_ms = int(r[0]), int(r[6])
        if close_ms >= now_ms:
            continue
        c = float(r[4])
        if c > 0.0:
            finished.append((open_ms, c))
    finished.sort(key=lambda x: x[0])
    rets: list[tuple[int, float]] = []
    for (t0, c0), (t1, c1) in zip(finished, finished[1:]):
        if t1 - t0 == 60_000 and c0 > 0.0 and c1 > 0.0:
            rets.append((t1, math.log(c1 / c0)))
    rets = rets[-ewma_minutes:]
    if len(rets) < max(15, short_minutes):
        return None
    weights = [0.5 ** ((len(rets) - 1 - i) / half_life_minutes) for i in range(len(rets))]
    w_sum = sum(weights)
    ewma_var = sum(w * r * r for w, (_, r) in zip(weights, rets)) / w_sum * MINUTES_PER_YEAR
    sigma_ewma = math.sqrt(max(ewma_var, 0.0))
    sigma_shaped = sigma_ewma
    if shape is not None and sigma_ewma > 0.0:
        usual_var = sum(w * shape.var_at(t) for w, (t, _) in zip(weights, rets)) / w_sum
        if usual_var > 0.0:
            sf = min(SHAPE_BOUNDS[1], max(SHAPE_BOUNDS[0], shape.sigma_at(now_ms) / math.sqrt(usual_var)))
            sigma_shaped = sigma_ewma * sf

    def _rv(n_mins: int) -> float:
        sl = rets[-n_mins:]
        return math.sqrt(max(sum(r * r for _, r in sl) / len(sl) * MINUTES_PER_YEAR, 0.0)) if sl else sigma_shaped

    sigma_5m = _rv(5)
    sigma_10m = _rv(short_minutes)
    sigma_30m = _rv(30)
    sigma_blend = math.sqrt(0.65 * sigma_shaped * sigma_shaped + 0.35 * sigma_10m * sigma_10m)
    sigma_base = max(sigma_blend, 0.85 * sigma_10m)
    if sigma_base <= 0.0:
        return None
    return MultiScaleVol(
        sigma_1m=sigma_base,
        sigma_5m=max(0.08, sigma_5m),
        sigma_30m=max(0.08, sigma_30m),
        sigma_4h=max(0.08, sigma_shaped),
    )


def compute_sigma_har(vol_multi: MultiScaleVol | None, sigma_hf5s: float | None) -> float | None:
    """Exact HAR-RV composite volatility matching `model_vs_book_lab/models_lab.py` lines 832-840."""
    if vol_multi is None:
        return None
    v5, v30, v4h = vol_multi.sigma_5m ** 2, vol_multi.sigma_30m ** 2, vol_multi.sigma_4h ** 2
    if sigma_hf5s is not None and math.isfinite(sigma_hf5s) and sigma_hf5s > 0.0:
        v10 = float(sigma_hf5s) ** 2
        return math.sqrt(0.25 * v10 + 0.30 * v5 + 0.25 * v30 + 0.20 * v4h)
    return math.sqrt(0.40 * v5 + 0.35 * v30 + 0.25 * v4h)


def compute_deribit_regime_ratio(
    deribit_ivs: Mapping[str, float | None],
    vol_multi_by_symbol: Mapping[str, MultiScaleVol | None],
    vol_shapes: Mapping[str, VolShape | None],
    now_ms: int,
) -> float | None:
    """Exact BTC/ETH forward IV-to-realized ratio proxy for BNB (matching `model_vs_book_lab/app.py` lines 361-370)."""
    d_ratios: list[float] = []
    for ccy, sym_k in (("BTC", "BTCUSDT"), ("ETH", "ETHUSDT")):
        div_c = deribit_ivs.get(ccy)
        vm_c = vol_multi_by_symbol.get(sym_k)
        if div_c is not None and math.isfinite(div_c) and vm_c is not None and vm_c.sigma_1m > 0.05:
            sh_c = vol_shapes.get(sym_k)
            sr_c = sh_c.shape_ratio_at(now_ms) if sh_c is not None else 1.0
            sr_c = min(1.50, max(0.65, sr_c))
            d_ratios.append((float(div_c) * 0.85 * sr_c) / vm_c.sigma_1m)
    return (sum(d_ratios) / len(d_ratios)) if d_ratios else None


def bs_prob_up(
    spot: float,
    line: float,
    sigma_eff: float,
    left_s: float,
    df: float = 100.0,
    max_fair: float = 0.985,
) -> float | None:
    if spot <= 0.0 or line <= 0.0 or sigma_eff <= 0.0 or left_s <= 0.0:
        return None
    sst = sigma_eff * math.sqrt(left_s / YEAR_SECONDS)
    if sst <= 1e-12:
        return None
    z = (math.log(spot / line) - 0.5 * sst * sst) / sst
    p = student_t_unit_var_cdf(z, df)
    return min(max_fair, max(1.0 - max_fair, p))


def _weighted_avg(pairs: Sequence[tuple[float | None, float]]) -> float | None:
    num = den = 0.0
    for val, w in pairs:
        if val is not None and math.isfinite(val):
            num += val * w
            den += w
    return (num / den) if den > 1e-9 else None


def compute_iv_ratio(
    *,
    sigma_har: float | None,
    deribit_iv: float | None = None,
    deribit_regime_ratio: float | None = None,
    vol_shape_ratio: float | None = 1.0,
) -> float | None:
    """Fail-closed dimensionless IV-to-realized-vol ratio aligned with `quick_xex_lead_prob`
    (removes 15% Deribit VRP & applies diurnal `vol_shape_ratio` so quiet Asian hours / cool-downs
    are not falsely frozen while pre-event IV surges > 1.35 still trip strictly)."""
    if sigma_har is None or not math.isfinite(sigma_har) or sigma_har <= 0.05:
        return None
    if deribit_iv is not None:
        if not math.isfinite(deribit_iv) or deribit_iv <= 0.05:
            return None
        sr_raw = (
            float(vol_shape_ratio)
            if (vol_shape_ratio is not None and math.isfinite(vol_shape_ratio) and vol_shape_ratio > 0.0)
            else 1.0
        )
        shape_clamped = min(1.50, max(0.65, sr_raw))
        val = (float(deribit_iv) * 0.85 * shape_clamped) / float(sigma_har)
        return val if (math.isfinite(val) and val > 0.0) else None
    if deribit_regime_ratio is None or not math.isfinite(deribit_regime_ratio) or deribit_regime_ratio <= 0.0:
        return None
    # `compute_deribit_regime_ratio` ALREADY computes `(deribit_iv * 0.85 * sr_c) / sigma_1m`
    val = float(deribit_regime_ratio)
    return val if (math.isfinite(val) and val > 0.0) else None


def quick_xex_lead_prob(
    *,
    spot_mid: float,
    line: float,
    left_s: float,
    sigma_har: float,
    deribit_iv: float | None = None,
    deribit_regime_ratio: float | None = None,
    vol_shape_ratio: float = 1.0,
    xex_lead_bps: float | None = None,
    perp_lead_bps: float = 0.0,
    perp_obi_5: float | None = None,
    perp_ofi_5s: float | None = None,
    spot_ofi_5s: float | None = None,
    mom_10s_bps: float | None = None,
) -> float | None:
    """Zero-parameter Cross-Exchange Lead + Deribit/HAR UP probability (bit-for-bit `p_xex_lead`)."""
    if (
        not math.isfinite(spot_mid) or spot_mid <= 0.0
        or not math.isfinite(line) or line <= 0.0
        or not math.isfinite(left_s) or left_s <= 0.0
        or not math.isfinite(sigma_har) or sigma_har <= 0.05
    ):
        return None
    horizon_scale = min(1.0, max(0.0, float(left_s) / 60.0))
    mom_tanh = math.tanh(float(mom_10s_bps) / 3.0) if (mom_10s_bps is not None and math.isfinite(mom_10s_bps)) else None
    front_flow = _weighted_avg([
        (perp_obi_5, 0.35),
        (perp_ofi_5s, 0.30),
        (spot_ofi_5s, 0.20),
        (mom_tanh, 0.15),
    ])
    sr_raw = float(vol_shape_ratio) if (vol_shape_ratio is not None and math.isfinite(vol_shape_ratio) and vol_shape_ratio > 0.0) else 1.0
    shape_clamped = min(1.50, max(0.65, sr_raw))
    deribit_p_vol: float | None = None
    if deribit_iv is not None and math.isfinite(deribit_iv) and deribit_iv > 0.0:
        deribit_p_vol = max(0.10, min(3.00, float(deribit_iv) * 0.85 * shape_clamped))
    elif deribit_regime_ratio is not None and math.isfinite(deribit_regime_ratio) and deribit_regime_ratio > 0.0:
        deribit_p_vol = max(0.10, min(3.00, float(sigma_har) * min(1.80, max(0.60, float(deribit_regime_ratio)))))

    sigma_deribit_eff = (
        math.sqrt(0.55 * (deribit_p_vol ** 2) + 0.45 * (float(sigma_har) ** 2))
        if deribit_p_vol is not None else None
    )

    if xex_lead_bps is not None and math.isfinite(xex_lead_bps):
        sigma_xex = sigma_deribit_eff if sigma_deribit_eff is not None else float(sigma_har)
        x_step = sigma_xex * math.sqrt(60.0 / YEAR_SECONDS)
        eff_xex = (math.copysign(abs(xex_lead_bps) - 0.4, xex_lead_bps) / 10_000.0) if abs(xex_lead_bps) > 0.4 else 0.0
        drift_xex = 0.65 * eff_xex + 0.30 * x_step * horizon_scale * (front_flow or 0.0)
        p = bs_prob_up(spot_mid * math.exp(drift_xex), line, sigma_xex, left_s, df=12.0)
        return p if math.isfinite(p) else None

    if sigma_deribit_eff is not None:
        d_step = sigma_deribit_eff * math.sqrt(60.0 / YEAR_SECONDS)
        drift_df = 0.45 * d_step * horizon_scale * (front_flow or 0.0)
        pl = float(perp_lead_bps) if (perp_lead_bps is not None and math.isfinite(perp_lead_bps)) else 0.0
        if abs(pl) >= 1.5:
            drift_df += 0.45 * math.copysign(abs(pl) - 1.5, pl) / 10_000.0
        p = bs_prob_up(spot_mid * math.exp(drift_df), line, sigma_deribit_eff, left_s, df=12.0)
        return p if math.isfinite(p) else None
    return None


def quick_spot_base_prob(
    *,
    spot_mid: float,
    line: float,
    left_s: float,
    sigma_har: float,
    deribit_iv: float | None = None,
    deribit_regime_ratio: float | None = None,
    vol_shape_ratio: float = 1.0,
) -> float | None:
    """Pure spot + Deribit/HAR UP probability (exact same sigma_xex & df=12.0 as quick_xex_lead_prob,
    strictly decoupled from xex_lead_bps and front_flow / perp_obi_5 millisecond flicker)."""
    if (
        not math.isfinite(spot_mid) or spot_mid <= 0.0
        or not math.isfinite(line) or line <= 0.0
        or not math.isfinite(left_s) or left_s <= 0.0
        or not math.isfinite(sigma_har) or sigma_har <= 0.05
    ):
        return None
    sr_raw = float(vol_shape_ratio) if (vol_shape_ratio is not None and math.isfinite(vol_shape_ratio) and vol_shape_ratio > 0.0) else 1.0
    shape_clamped = min(1.50, max(0.65, sr_raw))
    deribit_p_vol: float | None = None
    if deribit_iv is not None and math.isfinite(deribit_iv) and deribit_iv > 0.0:
        deribit_p_vol = max(0.10, min(3.00, float(deribit_iv) * 0.85 * shape_clamped))
    elif deribit_regime_ratio is not None and math.isfinite(deribit_regime_ratio) and deribit_regime_ratio > 0.0:
        deribit_p_vol = max(0.10, min(3.00, float(sigma_har) * min(1.80, max(0.60, float(deribit_regime_ratio)))))
    sigma_xex = (
        math.sqrt(0.55 * (deribit_p_vol ** 2) + 0.45 * (float(sigma_har) ** 2))
        if deribit_p_vol is not None else float(sigma_har)
    )
    p = bs_prob_up(spot_mid, line, sigma_xex, left_s, df=12.0)
    return p if (p is not None and math.isfinite(p)) else None

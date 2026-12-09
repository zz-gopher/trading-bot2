"""Configuration & Fail-Closed Live Risk Cage for Predict.fun V5-E Live Micro-Trader.

Design invariants:
- Strictly 15m markets ONLY (`BTC-15M`, `ETH-15M`, `BNB-15M`). 5m markets are permanently rejected.
- Default Fail-Closed: `MODE=paper` and `LIVE_TRADING_ALLOWED=false`.
- V5-E strategy thresholds are intentionally NOT configurable here — they are frozen in `strategy_v5e.py`
  so live execution remains 100% 1:1 comparable with local shadow `v5_e_xex_adapt`.
- Secrets (`PREDICT_PRIVATE_KEY`, `PREDICT_API_KEY`, `WEB_CONTROL_KEY`, `WEB_TOKEN`) are masked in repr().
"""
from __future__ import annotations

import datetime as dt
import os
import re
from dataclasses import dataclass
from pathlib import Path
from typing import Mapping

_ADDR_RE = re.compile(r"^0x[0-9a-fA-F]{40}$")
_PRIVKEY_RE = re.compile(r"^(?:0x)?[0-9a-fA-F]{64}$")
_WEB_TOKEN_RE = re.compile(r"^[A-Za-z0-9_-]{8,64}$")

BEIJING = dt.timezone(dt.timedelta(hours=8))
YEAR_SECONDS = 365.25 * 24 * 3600.0
MIN_ORDER_USD = 1.00


@dataclass(frozen=True)
class MarketSpec:
    key: str
    asset: str
    symbol: str
    minutes: int
    slug_stem: str
    tie_band: float = 0.0001

    @property
    def tf(self) -> str:
        return f"{self.minutes}m"

    @property
    def window_ms(self) -> int:
        return self.minutes * 60_000

    def current_window(self, now_ms: int) -> tuple[int, int]:
        w = self.window_ms
        st = now_ms - (now_ms % w)
        return st, st + w

    def slug_of(self, start_ms: int) -> str:
        return f"{self.slug_stem}-updown-{self.minutes}m-{start_ms // 1000}"

    def title_label(self, start_ms: int) -> str:
        s = dt.datetime.fromtimestamp(start_ms / 1000, BEIJING).strftime("%m-%d %H:%M")
        e = dt.datetime.fromtimestamp((start_ms + self.window_ms) / 1000, BEIJING).strftime("%H:%M")
        return f"{self.asset} {self.tf} {s}-{e}"


# Strictly 15m ONLY — Stage 4 blind audit conclusively rejected 5m markets.
ALL_SPECS: dict[str, MarketSpec] = {
    "BTC-15M": MarketSpec("BTC-15M", "BTC", "BTCUSDT", 15, "btc"),
    "ETH-15M": MarketSpec("ETH-15M", "ETH", "ETHUSDT", 15, "eth"),
    "BNB-15M": MarketSpec("BNB-15M", "BNB", "BNBUSDT", 15, "bnb"),
}
ALL_MARKET_KEYS: tuple[str, ...] = ("BTC-15M", "ETH-15M", "BNB-15M")


def parse_dotenv(path: Path) -> dict[str, str]:
    out: dict[str, str] = {}
    if not path.exists() or not path.is_file():
        return out
    for raw in path.read_text(encoding="utf-8", errors="ignore").splitlines():
        line = raw.strip()
        if not line or line.startswith("#") or "=" not in line:
            continue
        k, v = line.split("=", 1)
        k = k.strip()
        v = v.strip()
        if len(v) >= 2 and v[0] == v[-1] and v[0] in ("'", '"'):
            v = v[1:-1]
        if k:
            out[k] = v
    return out


def _as_bool(raw: str, default: bool = False) -> bool:
    t = (raw or "").strip().lower()
    if not t:
        return default
    if t in {"1", "true", "yes", "on", "y"}:
        return True
    if t in {"0", "false", "no", "off", "n"}:
        return False
    raise ValueError(f"非法布尔配置值: {raw!r}")


def _as_float(raw: str, default: float, *, lo: float | None = None, hi: float | None = None, name: str = "") -> float:
    t = (raw or "").strip()
    val = float(t) if t else float(default)
    if lo is not None and val < lo:
        raise ValueError(f"配置 {name} ({val}) 不能小于 {lo}")
    if hi is not None and val > hi:
        raise ValueError(f"配置 {name} ({val}) 不能大于 {hi}")
    return val


def _as_int(raw: str, default: int, *, lo: int | None = None, hi: int | None = None, name: str = "") -> int:
    t = (raw or "").strip()
    val = int(t) if t else int(default)
    if lo is not None and val < lo:
        raise ValueError(f"配置 {name} ({val}) 不能小于 {lo}")
    if hi is not None and val > hi:
        raise ValueError(f"配置 {name} ({val}) 不能大于 {hi}")
    return val


@dataclass(frozen=True)
class AssetRiskLimit:
    asset: str
    order_usd: float
    max_fills: int

    @property
    def max_market_usd(self) -> float:
        # Small 2% tolerance above target notional covers upward 5-sig-digit share quantization.
        return round(self.order_usd * self.max_fills * 1.02, 4)


@dataclass(frozen=True)
class Config:
    base_dir: Path
    data_dir: Path
    mode: str
    live_trading_allowed: bool
    log_level: str

    predict_api_base: str
    predict_ws_url: str
    predict_api_key: str
    predict_private_key: str
    predict_account: str
    chain_id: int
    bnb_rpc_url: str

    markets: tuple[str, ...]
    asset_limits: Mapping[str, AssetRiskLimit]
    max_slot_risk_usd: float
    max_open_usd: float
    max_total_loss_usd: float

    live_redeem_enabled: bool
    live_redeem_interval_seconds: int
    live_redeem_min_usd: float
    live_redeem_min_bnb: float

    web_console_enabled: bool
    web_console_host: str
    web_console_port: int
    web_token: str
    web_control_key: str
    require_top_improve: bool = False
    allow_bid2_preposition: bool = False

    @property
    def is_live(self) -> bool:
        return self.mode == "live" and self.live_trading_allowed

    @property
    def stop_loss_lock_path(self) -> Path:
        return self.data_dir / "STOP_LOSS_LOCK.json"

    def active_specs(self) -> list[MarketSpec]:
        return [ALL_SPECS[k] for k in self.markets]

    def limit_for(self, asset: str) -> AssetRiskLimit:
        return self.asset_limits[asset.upper()]

    def __repr__(self) -> str:
        return (
            f"Config(mode={self.mode!r}, is_live={self.is_live}, markets={self.markets}, "
            f"require_top_improve={self.require_top_improve}, "
            f"allow_bid2_preposition={self.allow_bid2_preposition}, "
            f"max_slot_risk_usd={self.max_slot_risk_usd}, max_total_loss_usd={self.max_total_loss_usd}, "
            f"chain_id={self.chain_id}, web={self.web_console_host}:{self.web_console_port})"
        )

    @classmethod
    def from_mapping(cls, env: Mapping[str, str], *, base_dir: Path, allow_live_cli_readonly: bool = False) -> Config:
        def get(k: str, default: str = "") -> str:
            return str(env.get(k, default) or "").strip()

        def get_any(keys: tuple[str, ...], default: str = "") -> str:
            for k in keys:
                val = str(env.get(k, "") or "").strip()
                if val:
                    return val
            return default

        mode = get("MODE", "paper").lower()
        if mode not in {"paper", "live"}:
            raise ValueError(f"非法 MODE={mode!r}（仅支持 paper 或 live）")
        live_allowed = _as_bool(get("LIVE_TRADING_ALLOWED", "false"), False)

        api_key = get("PREDICT_API_KEY", "")
        priv_key = get("PREDICT_PRIVATE_KEY", "")
        # Support both Predict.fun naming conventions: PREDICT_ACCOUNT (crypto_tail_maker_m) & PREDICT_ADDRESS
        predict_account = get_any(("PREDICT_ACCOUNT", "PREDICT_ADDRESS"), "")
        chain_id = _as_int(get_any(("CHAIN_ID", "PREDICT_CHAIN_ID"), "56"), 56, name="CHAIN_ID")
        if chain_id != 56:
            raise ValueError(f"非法 CHAIN_ID={chain_id}（仅支持 BNB 主网 56）")

        if priv_key and not _PRIVKEY_RE.fullmatch(priv_key):
            raise ValueError("非法 PREDICT_PRIVATE_KEY 格式：应为 64 位十六进制私钥（可带 0x 前缀）")
        if predict_account and not _ADDR_RE.fullmatch(predict_account):
            raise ValueError("非法 PREDICT_ACCOUNT / PREDICT_ADDRESS 格式：应为 0x 开头的 42 位以太坊/BSC 地址")

        web_token = get("WEB_TOKEN", "").strip("/")
        if web_token and not _WEB_TOKEN_RE.fullmatch(web_token):
            raise ValueError("非法 WEB_TOKEN 格式：仅允许 8~64 位字母/数字/下划线/短横线（不含斜杠或空格）")

        if mode == "live" and not allow_live_cli_readonly:
            if not live_allowed:
                raise ValueError("安全拦截：MODE=live 时必须显式设置 LIVE_TRADING_ALLOWED=true")
            if not priv_key:
                raise ValueError("安全拦截：MODE=live 缺少 PREDICT_PRIVATE_KEY")
            if not api_key:
                raise ValueError("安全拦截：MODE=live 缺少 PREDICT_API_KEY")

        raw_mkts = get("MARKETS", ",".join(ALL_MARKET_KEYS))
        mkts: list[str] = []
        for part in raw_mkts.split(","):
            k = part.strip().upper()
            if not k:
                continue
            if k not in ALL_SPECS:
                raise ValueError(f"不允许的市场 {k!r}：V5-E 仅允许 {','.join(ALL_MARKET_KEYS)}（严禁 5m）")
            if k not in mkts:
                mkts.append(k)
        if not mkts:
            raise ValueError("MARKETS 不能为空")

        asset_limits: dict[str, AssetRiskLimit] = {
            "BTC": AssetRiskLimit(
                asset="BTC",
                order_usd=_as_float(get("BTC_ORDER_USD", "1.50"), 1.50, lo=MIN_ORDER_USD, hi=50.0, name="BTC_ORDER_USD"),
                max_fills=_as_int(get("BTC_MAX_FILLS", "2"), 2, lo=1, hi=5, name="BTC_MAX_FILLS"),
            ),
            "ETH": AssetRiskLimit(
                asset="ETH",
                order_usd=_as_float(get("ETH_ORDER_USD", "1.02"), 1.02, lo=MIN_ORDER_USD, hi=50.0, name="ETH_ORDER_USD"),
                max_fills=_as_int(get("ETH_MAX_FILLS", "2"), 2, lo=1, hi=5, name="ETH_MAX_FILLS"),
            ),
            "BNB": AssetRiskLimit(
                asset="BNB",
                order_usd=_as_float(get("BNB_ORDER_USD", "1.02"), 1.02, lo=MIN_ORDER_USD, hi=50.0, name="BNB_ORDER_USD"),
                max_fills=_as_int(get("BNB_MAX_FILLS", "2"), 2, lo=1, hi=5, name="BNB_MAX_FILLS"),
            ),
        }

        max_slot = _as_float(get("MAX_SLOT_RISK_USD", "7.20"), 7.20, lo=1.0, hi=500.0, name="MAX_SLOT_RISK_USD")
        max_open = _as_float(get("MAX_OPEN_USD", "14.50"), 14.50, lo=max_slot, hi=1000.0, name="MAX_OPEN_USD")
        max_total_loss = _as_float(get("MAX_TOTAL_LOSS_USD", "50.00"), 50.00, lo=5.0, hi=10_000.0, name="MAX_TOTAL_LOSS_USD")

        raw_data_dir = get("DATA_DIR", "data")
        dp = Path(raw_data_dir)
        data_dir = dp if dp.is_absolute() else (base_dir / dp)

        log_level = get("LOG_LEVEL", "INFO").upper()
        if log_level not in {"DEBUG", "INFO", "WARNING", "ERROR", "CRITICAL"}:
            log_level = "INFO"

        return cls(
            base_dir=base_dir,
            data_dir=data_dir,
            mode=mode,
            live_trading_allowed=live_allowed,
            log_level=log_level,
            predict_api_base=get("PREDICT_API_BASE", "https://api.predict.fun/v1").rstrip("/"),
            predict_ws_url=get("PREDICT_WS_URL", "wss://ws.predict.fun/ws"),
            predict_api_key=api_key,
            predict_private_key=priv_key,
            predict_account=predict_account,
            chain_id=chain_id,
            bnb_rpc_url=get("BNB_RPC_URL", "https://bsc-dataseed.bnbchain.org/"),
            markets=tuple(mkts),
            asset_limits=asset_limits,
            max_slot_risk_usd=max_slot,
            max_open_usd=max_open,
            max_total_loss_usd=max_total_loss,
            live_redeem_enabled=_as_bool(get_any(("LIVE_REDEEM_ENABLED", "LIVE_AUTO_REDEEM"), "false"), False),
            live_redeem_interval_seconds=_as_int(
                get("LIVE_REDEEM_INTERVAL_SECONDS", "300"), 300, lo=30, hi=3600, name="LIVE_REDEEM_INTERVAL_SECONDS"
            ),
            live_redeem_min_usd=_as_float(get("LIVE_REDEEM_MIN_USD", "1.0"), 1.0, lo=0.0, hi=1000.0, name="LIVE_REDEEM_MIN_USD"),
            live_redeem_min_bnb=_as_float(
                get("LIVE_REDEEM_MIN_BNB", "0.0005"), 0.0005, lo=0.0, hi=1.0, name="LIVE_REDEEM_MIN_BNB"
            ),
            web_console_enabled=_as_bool(get("WEB_CONSOLE_ENABLED", "true"), True),
            web_console_host=get("WEB_CONSOLE_HOST", "127.0.0.1"),
            web_console_port=_as_int(
                get_any(("WEB_CONSOLE_PORT", "PORT"), "8788"), 8788, lo=0, hi=65535, name="WEB_CONSOLE_PORT"
            ),
            web_token=web_token,
            web_control_key=get("WEB_CONTROL_KEY", ""),
            require_top_improve=_as_bool(get("REQUIRE_TOP_IMPROVE", "false"), False),
            allow_bid2_preposition=_as_bool(get("ALLOW_BID2_PREPOSITION", "false"), False),
        )

    @classmethod
    def from_env(cls, *, base_dir: Path | None = None, allow_live_cli_readonly: bool = False) -> Config:
        root = (base_dir or Path(__file__).resolve().parent).resolve()
        merged = parse_dotenv(root / ".env")
        for k, v in os.environ.items():
            merged[k] = v
        return cls.from_mapping(merged, base_dir=root, allow_live_cli_readonly=allow_live_cli_readonly)

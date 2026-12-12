"""Predict.fun v1 REST client & EIP-712 / Kernel 0.3.1 order signer.

Combines battle-tested production engineering from `crypto_tail_maker_m` & `huice` 1.150.0:
- Verified BNB Chain Mainnet (56) CTF Exchange v1 protocol, EOA + Kernel 0.3.1 smart wallet.
- Whole-cent tick price quantization (`10^16` wei) + 5-significant-digit share quantization with
  exact upward share sizing (`compute_buy_shares`) so orders NEVER fail Predict's $1.00 minimum.
- Tightened signed order expiry (`order_expiry`): `max(end_ms/1000 + 60, now_ms/1000 + 135)` so an
  uncancelled order during crash/outage cannot linger hours after market settlement (`huice` 1.150.0).
- Three isolated Keep-Alive pools (`_cancel_pool` Express bypass, `_write_pool`, `_read_pool`),
  isolated cancel 429 backoff, single-flight JWT auth, and strict `OrderRejected` vs `unknown` split.
"""
from __future__ import annotations

import asyncio
import base64
import collections
import contextlib
import decimal
import json
import random
import socket
import threading
import time
import urllib.error
import urllib.parse
import urllib.request
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
from decimal import Decimal as D
from typing import Any, Callable, Mapping

try:
    import requests as _requests
    from requests.adapters import HTTPAdapter as _HTTPAdapter
except ImportError:
    _requests = None
    _HTTPAdapter = None

_TLS_LOCAL = threading.local()
_STALE_CONN_TOKENS = (
    "remotedisconnected",
    "connection aborted",
    "connectionreseterror",
    "brokenpipeerror",
    "badstatusline",
    "eof occurred in violation of protocol",
)

WEI = 10 ** 18
PRICE_TICK_WEI = 10 ** 16
MIN_ORDER_USD = 1.0
MAX_SALT = 2_147_483_648
ZERO_ADDRESS = "0x" + "0" * 40
PROTOCOL_NAME, PROTOCOL_VERSION = "predict.fun CTF Exchange", "1"
KERNEL_NAME, KERNEL_VERSION = "Kernel", "0.3.1"

# huice 1.150.0 expiry bounds: 60s grace after window end, never below 135s from now (Predict hard min is 120s).
ORDER_END_GRACE_SECONDS = 60
ORDER_MIN_EXPIRY_SECONDS = 135

UP_WORDS = {"yes", "up", "涨", "上涨", "higher", "above"}
DOWN_WORDS = {"no", "down", "跌", "下跌", "lower", "below"}
FILLED_STATUSES = {"FILLED", "MATCHED", "COMPLETED", "DONE"}
FINAL_STATUSES = {
    "FILLED", "CANCELLED", "CANCELED", "EXPIRED", "INVALIDATED", "REJECTED",
    "FAILED", "MATCHED", "CLOSED", "COMPLETED", "DONE", "SETTLED", "RESOLVED", "UNKNOWN",
}
OPEN_STATUSES = {
    "OPEN", "PENDING", "ACTIVE", "LIVE", "NEW",
    "PARTIAL", "PARTIALLY_FILLED", "PARTIALLY FILLED", "RESTING",
}

ADDRESSES: dict[int, dict[str, str]] = {
    56: {
        "CTF_EXCHANGE": "0x8BC070BEdAB741406F4B1Eb65A72bee27894B689",
        "NEG_RISK_CTF_EXCHANGE": "0x365fb81bd4A24D6303cd2F19c349dE6894D8d58A",
        "NEG_RISK_ADAPTER": "0xc3Cf7c252f65E0d8D88537dF96569AE94a7F1A6E",
        "CONDITIONAL_TOKENS": "0x22DA1810B194ca018378464a58f6Ac2B10C9d244",
        "NEG_RISK_CONDITIONAL_TOKENS": "0x22DA1810B194ca018378464a58f6Ac2B10C9d244",
        "YIELD_BEARING_CTF_EXCHANGE": "0x6bEb5a40C032AFc305961162d8204CDA16DECFa5",
        "YIELD_BEARING_NEG_RISK_CTF_EXCHANGE": "0x8A289d458f5a134bA40015085A8F50Ffb681B41d",
        "YIELD_BEARING_NEG_RISK_ADAPTER": "0x41dCe1A4B8FB5e6327701750aF6231B7CD0B2A40",
        "YIELD_BEARING_CONDITIONAL_TOKENS": "0x9400F8Ad57e9e0F352345935d6D3175975eb1d9F",
        "YIELD_BEARING_NEG_RISK_CONDITIONAL_TOKENS": "0xF64b0b318AAf83BD9071110af24D24445719A07F",
        "USDT": "0x55d398326f99059fF775485246999027B3197955",
        "ECDSA_VALIDATOR": "0x845ADb2C711129d4f3966735eD98a9F09fC4cE57",
    },
}
RPC_URLS: dict[int, str] = {
    56: "https://bsc-dataseed.bnbchain.org/",
}

ORDER_TYPES = [
    ("salt", "uint256"), ("maker", "address"), ("signer", "address"), ("taker", "address"),
    ("tokenId", "uint256"), ("makerAmount", "uint256"), ("takerAmount", "uint256"),
    ("expiration", "uint256"), ("nonce", "uint256"), ("feeRateBps", "uint256"),
    ("side", "uint8"), ("signatureType", "uint8"),
]
DOMAIN_TYPES = [
    ("name", "string"), ("version", "string"), ("chainId", "uint256"), ("verifyingContract", "address"),
]


class ApiError(RuntimeError):
    def __init__(self, message: str, status: int = 0, retry_after: float = 0.0):
        super().__init__(message)
        self.status = status
        self.retry_after = retry_after


class OrderRejected(ApiError):
    """Definite 4xx / success=false rejection (NOT 409/timeout): order was definitely NOT placed."""


class OrderNotSent(OrderRejected):
    """Aborted locally inside the send gate before HTTP bytes were transmitted."""


def _tcp_keepalive_options() -> list[tuple[int, int, int]]:
    opts: list[tuple[int, int, int]] = [
        (socket.IPPROTO_TCP, socket.TCP_NODELAY, 1),
        (socket.SOL_SOCKET, socket.SO_KEEPALIVE, 1),
    ]
    if hasattr(socket, "TCP_KEEPIDLE"):
        opts.append((socket.IPPROTO_TCP, socket.TCP_KEEPIDLE, 15))
    if hasattr(socket, "TCP_KEEPINTVL"):
        opts.append((socket.IPPROTO_TCP, socket.TCP_KEEPINTVL, 5))
    if hasattr(socket, "TCP_KEEPCNT"):
        opts.append((socket.IPPROTO_TCP, socket.TCP_KEEPCNT, 3))
    return opts


def _make_keepalive_session(pool_connections: int = 4, pool_maxsize: int = 4) -> Any:
    if _requests is None or _HTTPAdapter is None:
        return None
    sess = _requests.Session()

    class _KeepAliveAdapter(_HTTPAdapter):  # type: ignore[valid-type, misc]
        def init_poolmanager(self, *args: Any, **kwargs: Any) -> Any:
            kwargs["socket_options"] = _tcp_keepalive_options()
            return super().init_poolmanager(*args, **kwargs)

    adapter = _KeepAliveAdapter(pool_connections=pool_connections, pool_maxsize=pool_maxsize, max_retries=0)
    sess.mount("https://", adapter)
    sess.mount("http://", adapter)
    return sess


def _keepalive_session() -> Any:
    if _requests is None:
        return None
    sess = getattr(_TLS_LOCAL, "session", None)
    if sess is None:
        sess = _make_keepalive_session(pool_connections=4, pool_maxsize=8)
        _TLS_LOCAL.session = sess
    return sess


def _reset_keepalive_session() -> Any:
    old = getattr(_TLS_LOCAL, "session", None)
    if old is not None:
        with contextlib.suppress(Exception):
            old.close()
    sess = _make_keepalive_session(pool_connections=4, pool_maxsize=8)
    _TLS_LOCAL.session = sess
    return sess


def _is_stale_keepalive_error(exc: Exception) -> bool:
    msg = str(exc).lower()
    return any(tok in msg for tok in _STALE_CONN_TOKENS)


def _is_timeout_error(exc: Exception) -> bool:
    if isinstance(exc, (TimeoutError, socket.timeout)):
        return True
    if _requests is not None and isinstance(exc, _requests.exceptions.Timeout):
        return True
    msg = str(exc).lower()
    return "timed out" in msg or "readtimeout" in msg or "connecttimeout" in msg


def exchange_key(neg_risk: bool, yield_bearing: bool) -> str:
    return ("YIELD_BEARING_" if yield_bearing else "") + ("NEG_RISK_CTF_EXCHANGE" if neg_risk else "CTF_EXCHANGE")


def tokens_key(neg_risk: bool, yield_bearing: bool) -> str:
    return ("YIELD_BEARING_" if yield_bearing else "") + ("NEG_RISK_CONDITIONAL_TOKENS" if neg_risk else "CONDITIONAL_TOKENS")


def to_wei(value: Any) -> int:
    return int((D(str(value)) * WEI).quantize(D(1), rounding=decimal.ROUND_DOWN))


def from_wei(value: Any) -> float:
    return int(value) / WEI


def tick_price(price_wei: int) -> int:
    ticks, rem = divmod(max(price_wei, 0), PRICE_TICK_WEI)
    if rem and PRICE_TICK_WEI - rem <= 10 ** 9:
        ticks += 1
    return ticks * PRICE_TICK_WEI


def retain_sig(num: int, digits: int) -> int:
    if num == 0:
        return 0
    sign, num = (-1, -num) if num < 0 else (1, num)
    excess = len(str(num)) - digits
    if excess <= 0:
        return sign * num
    scale = 10 ** excess
    return sign * (num // scale) * scale


def retain_sig_ceil(num: int, digits: int) -> int:
    """Round a positive integer UP to `digits` significant digits so quantized shares never fall short."""
    if num <= 0:
        return 0
    excess = len(str(num)) - digits
    if excess <= 0:
        return num
    scale = 10 ** excess
    return ((num + scale - 1) // scale) * scale


def compute_buy_shares(price: float, target_usd: float) -> float:
    """Compute exact 5-sig-digit BUY shares whose quantized notional is guaranteed >= max($1.00, target_usd)."""
    p_wei = tick_price(to_wei(price))
    if p_wei <= 0 or p_wei >= WEI:
        raise ValueError(f"非法挂单价格：{price}")
    min_notional_wei = to_wei(max(MIN_ORDER_USD, target_usd))
    # Ceiling integer division: p_wei * q_wei // WEI >= min_notional_wei
    raw_q_wei = (min_notional_wei * WEI + p_wei - 1) // p_wei
    q_wei = retain_sig_ceil(raw_q_wei, 5)
    # Verify after retain_sig (floor) that notional still >= min_notional_wei
    while (p_wei * retain_sig(q_wei, 5)) // WEI < min_notional_wei:
        step = 10 ** max(0, len(str(q_wei)) - 5)
        q_wei += step
    return from_wei(q_wei)


def order_expiry(end_ms: int, now_ms: int) -> int:
    """huice 1.150.0 tightened order expiry: end_ms + 60s, floored at now_ms + 135s."""
    return max(int(end_ms) // 1000 + ORDER_END_GRACE_SECONDS, int(now_ms) // 1000 + ORDER_MIN_EXPIRY_SECONDS)


def limit_order_amounts(is_buy: bool, price: float, shares: float) -> dict[str, int]:
    """Compute exact wei amounts for a Predict.fun LIMIT BUY (side=0) or SELL (side=1) order."""
    p_wei = tick_price(to_wei(price))
    q_wei = retain_sig(to_wei(shares), 5)
    if p_wei <= 0 or p_wei >= WEI:
        raise ValueError(f"非法挂单价格：{price}")
    if q_wei < 10 ** 16:
        raise ValueError(f"挂单数量不足 0.01 份：{shares}")
    notional_wei = p_wei * q_wei // WEI
    if notional_wei < int(MIN_ORDER_USD * WEI) - 10 ** 15:
        raise ValueError(f"订单名义金额不足 $1.00（${notional_wei / WEI:.4f}）")
    return {
        "price_per_share": p_wei,
        "maker": notional_wei if is_buy else q_wei,
        "taker": q_wei if is_buy else notional_wei,
        "amount": q_wei,
        "notional": notional_wei,
    }


_ETH_DEPS_CACHE: tuple[Any, ...] | None = None


def _eth_deps() -> Any:
    global _ETH_DEPS_CACHE
    if _ETH_DEPS_CACHE is not None:
        return _ETH_DEPS_CACHE
    try:
        import eth_abi
        import eth_utils
        from eth_account import Account
        from eth_account.messages import _hash_eip191_message, encode_defunct, encode_typed_data
    except ImportError as exc:
        raise RuntimeError("实盘签名需要安装 eth-account：pip install -r requirements.txt") from exc
    _ETH_DEPS_CACHE = (Account, encode_defunct, encode_typed_data, _hash_eip191_message, eth_abi, eth_utils)
    return _ETH_DEPS_CACHE


def _eip712_u256(val: int | str) -> bytes:
    iv = int(val)
    if iv < 0:
        raise ValueError(f"EIP-712 uint 不能为负: {val!r}")
    return iv.to_bytes(32, "big")


def _eip712_addr(addr: str) -> bytes:
    s = str(addr).strip()
    if s.startswith(("0x", "0X")):
        s = s[2:]
    raw = bytes.fromhex(s)
    if len(raw) != 20:
        raise ValueError(f"非法以太坊地址长度: {addr!r}")
    return b"\x00" * 12 + raw


def _encode_order_struct_payload(order_typehash: bytes, order: Mapping[str, Any]) -> bytes:
    """Exact EIP-712 ABI encoding for Predict CTF Exchange `Order` (all 12 fields are fixed 32-byte static words)."""
    return b"".join((
        order_typehash,
        _eip712_u256(order["salt"]),
        _eip712_addr(order["maker"]),
        _eip712_addr(order["signer"]),
        _eip712_addr(order["taker"]),
        _eip712_u256(order["tokenId"]),
        _eip712_u256(order["makerAmount"]),
        _eip712_u256(order["takerAmount"]),
        _eip712_u256(order["expiration"]),
        _eip712_u256(order["nonce"]),
        _eip712_u256(order["feeRateBps"]),
        _eip712_u256(order["side"]),
        _eip712_u256(order["signatureType"]),
    ))


class Wallet:
    """EOA or Predict smart account (Kernel 0.3.1) signer with precomputed EIP-712 domain caches."""

    def __init__(self, private_key: str, chain_id: int = 56, predict_account: str = ""):
        Account, encode_defunct, encode_typed_data, hash_eip191, eth_abi, eth_utils = _eth_deps()
        from eth_account.messages import SignableMessage
        if chain_id not in ADDRESSES:
            raise ValueError(f"不支持的 chain_id={chain_id}（仅支持 BNB 主网 56）")
        self.chain_id = chain_id
        self.addresses = ADDRESSES[chain_id]
        self.account = Account.from_key(private_key)
        self.signer: str = self.account.address
        self.predict_account = eth_utils.to_checksum_address(predict_account) if predict_account else ""
        self.maker: str = self.predict_account or self.signer

        keccak = eth_utils.keccak
        self._keccak = keccak
        self._encode_defunct = encode_defunct
        self._hash_eip191 = hash_eip191
        self._SignableMessage = SignableMessage

        domain_type_str = "EIP712Domain(" + ",".join(f"{t} {n}" for n, t in DOMAIN_TYPES) + ")"
        order_type_str = "Order(" + ",".join(f"{t} {n}" for n, t in ORDER_TYPES) + ")"
        domain_typehash = keccak(text=domain_type_str)
        self._order_typehash: bytes = keccak(text=order_type_str)
        self._kernel_typehash: bytes = keccak(text="Kernel(bytes32 hash)")

        proto_name_h = keccak(text=PROTOCOL_NAME)
        proto_ver_h = keccak(text=PROTOCOL_VERSION)
        chain_b = _eip712_u256(self.chain_id)
        self._order_domain_seps: dict[tuple[bool, bool], bytes] = {}
        for nr in (False, True):
            for yb in (False, True):
                vc = self.addresses[exchange_key(nr, yb)]
                self._order_domain_seps[(nr, yb)] = keccak(
                    domain_typehash + proto_name_h + proto_ver_h + chain_b + _eip712_addr(vc)
                )

        self._validator_prefix: str = "0x01" + self.addresses["ECDSA_VALIDATOR"][2:]
        self._kernel_domain_sep: bytes = b""
        if self.predict_account:
            self._kernel_domain_sep = keccak(
                domain_typehash
                + keccak(text=KERNEL_NAME)
                + keccak(text=KERNEL_VERSION)
                + chain_b
                + _eip712_addr(self.predict_account)
            )
            # One-time boot parity self-check against eth_abi.encode (0 hot-path cost)
            ref_kdom = keccak(eth_abi.encode(
                ["bytes32", "bytes32", "bytes32", "uint256", "address"],
                [domain_typehash, keccak(text=KERNEL_NAME), keccak(text=KERNEL_VERSION), self.chain_id, self.predict_account],
            ))
            if self._kernel_domain_sep != ref_kdom:
                raise RuntimeError("Kernel EIP-712 domain separator self-check mismatch")

        # One-time boot parity self-check against reference encode_typed_data across all 4 exchange modes (0 hot-path cost)
        probe = build_order(self, "1", WEI, WEI, 200, 1_800_000_000, is_buy=True, salt=1)
        for nr in (False, True):
            for yb in (False, True):
                ref_hash = "0x" + hash_eip191(encode_typed_data(full_message=self.typed_data(probe, nr, yb))).hex()
                if self.order_hash(probe, nr, yb) != ref_hash:
                    raise RuntimeError(f"Order EIP-712 fast hash self-check mismatch (nr={nr}, yb={yb})")

    def typed_data(self, order: dict, neg_risk: bool, yield_bearing: bool) -> dict:
        return {
            "types": {
                "EIP712Domain": [{"name": n, "type": t} for n, t in DOMAIN_TYPES],
                "Order": [{"name": n, "type": t} for n, t in ORDER_TYPES],
            },
            "primaryType": "Order",
            "domain": {
                "name": PROTOCOL_NAME,
                "version": PROTOCOL_VERSION,
                "chainId": self.chain_id,
                "verifyingContract": self.addresses[exchange_key(neg_risk, yield_bearing)],
            },
            "message": {
                name: int(order[name]) if typ.startswith("uint") else order[name]
                for name, typ in ORDER_TYPES
            },
        }

    def _order_parts(self, order: Mapping[str, Any], neg_risk: bool, yield_bearing: bool) -> tuple[bytes, bytes, bytes]:
        domain_sep = self._order_domain_seps[(bool(neg_risk), bool(yield_bearing))]
        struct_hash = self._keccak(_encode_order_struct_payload(self._order_typehash, order))
        digest_bytes = self._keccak(b"\x19\x01" + domain_sep + struct_hash)
        return domain_sep, struct_hash, digest_bytes

    def order_hash(self, order: dict, neg_risk: bool, yield_bearing: bool) -> str:
        _, _, digest_bytes = self._order_parts(order, neg_risk, yield_bearing)
        return "0x" + digest_bytes.hex()

    def sign_order(self, order: dict, neg_risk: bool, yield_bearing: bool) -> tuple[str, str]:
        domain_sep, struct_hash, digest_bytes = self._order_parts(order, neg_risk, yield_bearing)
        digest_hex = "0x" + digest_bytes.hex()
        if self.predict_account:
            return digest_hex, self._kernel_sign_bytes(digest_bytes)
        signable = self._SignableMessage(b"\x01", domain_sep, struct_hash)
        signed = self.account.sign_message(signable)
        return digest_hex, "0x" + signed.signature.hex()

    def sign_text(self, message: str) -> str:
        msg_def = self._encode_defunct(text=message)
        if self.predict_account:
            return self._kernel_sign_bytes(bytes(self._hash_eip191(msg_def)))
        return "0x" + self.account.sign_message(msg_def).signature.hex()

    def _kernel_sign_bytes(self, msg_hash_bytes: bytes) -> str:
        wrapped = self._keccak(self._kernel_typehash + msg_hash_bytes)
        digest = self._keccak(b"\x19\x01" + self._kernel_domain_sep + wrapped)
        signed = self.account.sign_message(self._encode_defunct(primitive=digest))
        return self._validator_prefix + signed.signature.hex()

    def kernel_sign(self, message_hash: str) -> str:
        return self._kernel_sign_bytes(bytes.fromhex(message_hash.removeprefix("0x")))

    def sign_transaction(self, tx: dict[str, Any]) -> bytes:
        signed = self.account.sign_transaction(tx)
        return bytes(getattr(signed, "raw_transaction", None) or getattr(signed, "rawTransaction"))


def build_order(
    wallet: Wallet,
    token_id: str,
    maker_amount: int,
    taker_amount: int,
    fee_bps: int,
    expiration_sec: int,
    is_buy: bool = True,
    salt: int | None = None,
) -> dict[str, Any]:
    return {
        "salt": str(random.SystemRandom().randint(1, MAX_SALT) if salt is None else salt),
        "maker": wallet.maker,
        "signer": wallet.maker,
        "taker": ZERO_ADDRESS,
        "tokenId": str(token_id),
        "makerAmount": str(maker_amount),
        "takerAmount": str(taker_amount),
        "expiration": str(int(expiration_sec)),
        "nonce": "0",
        "feeRateBps": str(int(fee_bps)),
        "side": 0 if is_buy else 1,
        "signatureType": 0,
    }


def make_post_only_body(
    wallet: Wallet,
    token_id: str,
    price: float,
    shares: float,
    fee_bps: int,
    expiration_sec: int,
    neg_risk: bool,
    yield_bearing: bool,
    action: str = "buy",
    salt: int | None = None,
) -> tuple[str, dict[str, Any], dict[str, float]]:
    """Sign a Post-Only LIMIT BUY order. Returns (order_hash_lower, request_body, exact_meta)."""
    is_buy = action.lower() == "buy"
    amounts = limit_order_amounts(is_buy, price, shares)
    order = build_order(
        wallet, token_id, amounts["maker"], amounts["taker"], fee_bps, expiration_sec, is_buy=is_buy, salt=salt
    )
    digest, signature = wallet.sign_order(order, neg_risk, yield_bearing)
    body = {
        "data": {
            "order": {**order, "signature": signature, "hash": digest},
            "strategy": "LIMIT",
            "pricePerShare": str(amounts["price_per_share"]),
            "isPostOnly": True,
            "selfTradePrevention": "CANCEL_TAKER",
        }
    }
    meta = {
        "price": from_wei(amounts["price_per_share"]),
        "shares": from_wei(amounts["amount"]),
        "notional_usd": from_wei(amounts["notional"]),
        "salt": int(order["salt"]),
        "expiration": int(expiration_sec),
    }
    return digest.lower(), body, meta


def _jwt_expiry(token: str) -> int:
    try:
        payload = token.split(".")[1]
        data = json.loads(base64.urlsafe_b64decode(payload + "=" * (-len(payload) % 4)))
        return int(data.get("exp") or 0)
    except Exception:
        return 0


def parse_levels(rows: Any, is_bids: bool) -> tuple[tuple[float, float], ...]:
    out: list[tuple[float, float]] = []
    for row in rows if isinstance(rows, list) else []:
        try:
            p, s = (row[0], row[1]) if isinstance(row, (list, tuple)) else (
                row.get("price"), row.get("size", row.get("quantity"))
            )
            pf, sf = float(p), float(s)
        except (IndexError, TypeError, ValueError, AttributeError):
            continue
        if 0.0 < pf < 1.0 and sf > 0.0:
            out.append((round(pf, 4), sf))
    out.sort(key=lambda x: x[0], reverse=is_bids)
    return tuple(out[:20])


@dataclass
class MarketMeta:
    market_id: str
    slug: str
    condition_id: str
    question: str
    status: str
    trading_status: str
    fee_bps: int
    neg_risk: bool
    yield_bearing: bool
    up_token: str
    down_token: str
    up_index_set: int
    down_index_set: int
    up_is_first: bool
    start_price: float | None
    resolved_outcome: str | None
    fetched_ms: int


def extract_start_price(node: Any) -> float | None:
    keys = (
        "startPrice", "start_price", "priceToBeat", "price_to_beat",
        "targetPrice", "strikePrice", "strike_price", "referencePrice", "openPrice",
    )

    def walk(x: Any, depth: int = 0) -> float | None:
        if depth > 7:
            return None
        if isinstance(x, Mapping):
            for k in keys:
                v = x.get(k)
                if v not in (None, "", 0, "0", False):
                    with contextlib.suppress(ValueError, TypeError):
                        f = float(v)
                        if f > 0.0:
                            return f
            for v in x.values():
                r = walk(v, depth + 1)
                if r is not None:
                    return r
        elif isinstance(x, list):
            for item in x:
                r = walk(item, depth + 1)
                if r is not None:
                    return r
        return None

    return walk(node)


def parse_resolution(market: Mapping[str, Any]) -> str | None:
    res = market.get("resolution")
    if isinstance(res, Mapping):
        name = str(res.get("name") or res.get("outcome") or "").strip().lower()
        if name in UP_WORDS:
            return "up"
        if name in DOWN_WORDS:
            return "down"
        if name in {"tie", "draw", "split", "50-50"}:
            return "tie"
    outcomes = sorted(
        (o for o in (market.get("outcomes") or []) if isinstance(o, dict)),
        key=lambda o: int(o.get("indexSet") or 0),
    )
    if len(outcomes) != 2:
        return None
    won = [
        o for o in outcomes
        if str(o.get("status") or "").strip().upper() in {"WON", "WIN", "WINNER"} or o.get("won") is True
    ]
    if len(won) == 2:
        return "tie"
    if len(won) == 1:
        name = str(won[0].get("name") or "").strip().lower()
        if name in UP_WORDS:
            return "up"
        if name in DOWN_WORDS:
            return "down"
        return "up" if won[0] is outcomes[0] else "down"
    pays = []
    for o in outcomes:
        v = next((o[k] for k in ("payout", "payoutNumerator", "payoutPerShare") if o.get(k) not in (None, "")), None)
        if v is None:
            return None
        with contextlib.suppress(ValueError, TypeError):
            pays.append(float(v))
    if len(pays) == 2 and sum(pays) > 0:
        if abs(pays[0] - pays[1]) <= 1e-6:
            return "tie"
        winner = outcomes[0] if pays[0] > pays[1] else outcomes[1]
        name = str(winner.get("name") or "").strip().lower()
        if name in UP_WORDS:
            return "up"
        if name in DOWN_WORDS:
            return "down"
        return "up" if winner is outcomes[0] else "down"
    return None


def parse_market_meta(market: Mapping[str, Any], slug: str, now_ms: int, default_fee: int = 200) -> MarketMeta | None:
    outcomes = sorted(
        (o for o in (market.get("outcomes") or []) if isinstance(o, dict)),
        key=lambda o: int(o.get("indexSet") or 0),
    )
    if len(outcomes) != 2:
        return None
    names = [str(o.get("name") or "").strip().lower() for o in outcomes]
    up_idx = next((i for i, n in enumerate(names) if n in UP_WORDS), None)
    dn_idx = next((i for i, n in enumerate(names) if n in DOWN_WORDS), None)
    if up_idx is None and dn_idx is not None:
        up_idx = 1 - dn_idx
    elif dn_idx is None and up_idx is not None:
        dn_idx = 1 - up_idx
    elif up_idx is None and dn_idx is None:
        up_idx, dn_idx = 0, 1
    if up_idx == dn_idx:
        return None
    up_o, dn_o = outcomes[up_idx], outcomes[dn_idx]
    up_tok = str(up_o.get("onChainId") or up_o.get("tokenId") or up_o.get("token_id") or "")
    dn_tok = str(dn_o.get("onChainId") or dn_o.get("tokenId") or dn_o.get("token_id") or "")
    fee = default_fee
    with contextlib.suppress(ValueError, TypeError):
        raw_fee = market.get("feeRateBps")
        if raw_fee is not None and 0 <= int(raw_fee) <= 10_000:
            fee = int(raw_fee)
    return MarketMeta(
        market_id=str(market.get("id") or ""),
        slug=slug,
        condition_id=str(market.get("conditionId") or ""),
        question=str(market.get("question") or market.get("title") or ""),
        status=str(market.get("status") or ""),
        trading_status=str(market.get("tradingStatus") or ""),
        fee_bps=fee,
        neg_risk=bool(market.get("isNegRisk")),
        yield_bearing=bool(market.get("isYieldBearing")),
        up_token=up_tok,
        down_token=dn_tok,
        up_index_set=int(up_o.get("indexSet") or (up_idx + 1)),
        down_index_set=int(dn_o.get("indexSet") or (dn_idx + 1)),
        up_is_first=(up_idx == 0),
        start_price=extract_start_price(market),
        resolved_outcome=parse_resolution(market),
        fetched_ms=now_ms,
    )


def extract_order_keys(row: Mapping[str, Any]) -> tuple[str, str]:
    nested = row.get("order") if isinstance(row.get("order"), Mapping) else {}
    oh = str(row.get("orderHash") or row.get("hash") or nested.get("hash") or "").strip().lower()
    oid = str(row.get("id") or row.get("orderId") or row.get("order_id") or "").strip()
    return oh, oid


def parse_order_fill(row: Mapping[str, Any], ordered_shares: float) -> tuple[float, str, float | None]:
    status = str(row.get("status") or "").upper()
    try:
        amount = int(str(row.get("amount") or "0"))
        filled = int(str(row.get("amountFilled") or row.get("filled") or "0"))
    except ValueError:
        try:
            amount = int(float(row.get("amount") or 0))
            filled = int(float(row.get("amountFilled") or 0))
        except (TypeError, ValueError):
            amount, filled = 0, 0
    if amount <= 0:
        sh = ordered_shares if status in FILLED_STATUSES else 0.0
    else:
        if filled <= 0 and status in FILLED_STATUSES:
            filled = amount
        sh = min(ordered_shares, ordered_shares * filled / amount)

    avg_p = None
    for k in ("averagePrice", "avgPrice", "priceFilled", "filledPrice", "executedPrice", "averageFillPrice"):
        val = row.get(k)
        if val in (None, "", 0, "0"):
            continue
        with contextlib.suppress(ValueError, TypeError, decimal.InvalidOperation):
            d = D(str(val))
            if d > 1:
                d = d / WEI
            if 0 < d <= 1:
                avg_p = float(d)
                break
    return sh, status, avg_p


def is_order_final(row: Mapping[str, Any], ordered_shares: float) -> bool:
    sh, status, _ = parse_order_fill(row, ordered_shares)
    if status in OPEN_STATUSES:
        return False
    if status in FINAL_STATUSES:
        return True
    return ordered_shares > 0 and sh >= ordered_shares - 1e-9


def _http_sync(
    url: str,
    payload: dict | None,
    timeout: float,
    headers: dict[str, str],
    allow_stale_retry: bool = False,
    get_session: Any = None,
    reset_session: Any = None,
    allow_timeout_retry: bool = False,
    connect_timeout: float | None = None,
    before_send: Callable[[], str] | None = None,
) -> str:
    req_headers = {"User-Agent": "predict-v5e-live/1.0", "Accept": "application/json", **headers}
    data = None
    if payload is not None:
        data = json.dumps(payload).encode("utf-8")
        req_headers["Content-Type"] = "application/json"
    method = "POST" if data is not None else "GET"

    sess_fn = get_session or _keepalive_session
    reset_fn = reset_session or _reset_keepalive_session
    sess = sess_fn()
    if sess is not None:
        if timeout > 0:
            c_to = min(2.5, timeout) if connect_timeout is None else min(connect_timeout, timeout)
            req_timeout: Any = (c_to, timeout)
        else:
            req_timeout = timeout
        for attempt in range(2):
            if before_send is not None:
                abort_why = before_send()
                if abort_why:
                    raise OrderNotSent(abort_why, status=0)
            try:
                resp = sess.request(
                    method, url, data=data, headers=req_headers, timeout=req_timeout, allow_redirects=False
                )
                break
            except Exception as exc:
                # Always recycle the thread-local session after ANY transport/timeout error so a half-open
                # or unread HTTP/1.1 socket never poisons subsequent orders/cancels!
                sess = reset_fn()
                can_retry = (
                    (allow_stale_retry and _is_stale_keepalive_error(exc))
                    or (allow_timeout_retry and _is_timeout_error(exc))
                )
                if attempt == 0 and can_retry:
                    if sess is not None:
                        continue
                raise ApiError(f"网络错误: {exc}") from None
        if resp.status_code >= 400:
            retry_after = 0.0
            ra = resp.headers.get("Retry-After")
            if ra:
                with contextlib.suppress(ValueError):
                    retry_after = float(ra)
            raise ApiError(f"HTTP {resp.status_code}: {resp.text[:300]}", status=resp.status_code, retry_after=retry_after)
        return resp.text

    if before_send is not None:
        abort_why = before_send()
        if abort_why:
            raise OrderNotSent(abort_why, status=0)
    req = urllib.request.Request(url, data=data, headers=req_headers, method=method)
    try:
        with urllib.request.urlopen(req, timeout=timeout) as resp:
            return resp.read().decode("utf-8", errors="replace")
    except urllib.error.HTTPError as exc:
        body = ""
        with contextlib.suppress(Exception):
            body = exc.read().decode("utf-8", errors="replace")[:300]
        retry_after = 0.0
        ra = exc.headers.get("Retry-After") if exc.headers else None
        if ra:
            with contextlib.suppress(ValueError):
                retry_after = float(ra)
        raise ApiError(f"HTTP {exc.code}: {body}", status=exc.code, retry_after=retry_after) from None
    except Exception as exc:
        raise ApiError(f"网络错误: {exc}") from None


class PredictApi:
    """Async Predict.fun REST API client with isolated Express Cancel & Order pools + single-flight JWT auth."""

    PARALLEL = 18
    READ_PARALLEL = 8
    WRITE_WORKERS = 6
    CANCEL_WORKERS = 6
    BACKOFF_SECONDS = 20.0
    SESSION_MAX_IDLE_S = 45.0  # Legacy reference threshold; hot-path _get_session never tears down warm sockets!
    WARM_IDLE_S = 15.0         # Proactively warm idle hot-pool sockets every 15s off the trading hot path!
    CANCEL_HEDGE_DELAY_S = 0.065
    CANCEL_CONNECT_TIMEOUT_S = 0.35
    CANCEL_READ_TIMEOUT_S = 0.45
    CREATE_CONNECT_TIMEOUT_S = 0.40
    CREATE_READ_TIMEOUT_S = 1.0
    JWT_PROACTIVE_REFRESH_S = 600.0
    JWT_SOFT_REFRESH_S = 300.0
    JWT_CANCEL_HARD_MARGIN_S = 30.0
    _CANCEL_PATHS: frozenset[str] = frozenset({"/orders/remove", "/orders/remove-by-hash"})
    _WRITE_PATHS: frozenset[str] = frozenset({"/orders"})

    def __init__(self, base: str, api_key: str = "", wallet: Wallet | None = None):
        self.base = base.rstrip("/")
        self.api_key = api_key
        self.wallet = wallet
        self.jwt = ""
        self.jwt_exp = 0
        self._auth_lock: tuple[Any, asyncio.Lock] | None = None
        self._bg_auth_task: asyncio.Task[Any] | None = None
        self._warming = False
        self._gate = asyncio.Semaphore(self.PARALLEL)
        self._read_gate = asyncio.Semaphore(self.READ_PARALLEL)
        self._cancel_pool = ThreadPoolExecutor(max_workers=self.CANCEL_WORKERS, thread_name_prefix="v5e-cancel")
        self._write_pool = ThreadPoolExecutor(max_workers=self.WRITE_WORKERS, thread_name_prefix="v5e-write")
        self._read_pool = ThreadPoolExecutor(max_workers=self.READ_PARALLEL, thread_name_prefix="v5e-read")
        self._tls = threading.local()
        self._sessions_lock = threading.Lock()
        self._sessions: list[Any] = []
        self.blocked_until = 0.0
        self.cancel_blocked_until = 0.0
        self.rate_limit_hits: collections.deque[float] = collections.deque(maxlen=200)
        self.calls = 0

    def _get_session(self) -> Any:
        if _requests is None:
            return None
        now_m = time.monotonic()
        sess = getattr(self._tls, "session", None)
        if sess is None:
            sess = _make_keepalive_session(pool_connections=2, pool_maxsize=4)
            self._tls.session = sess
            if sess is not None:
                with self._sessions_lock:
                    self._sessions.append(sess)
        self._tls.last_used = now_m
        return sess

    def _reset_session(self) -> Any:
        old = getattr(self._tls, "session", None)
        if old is not None:
            with contextlib.suppress(Exception):
                old.close()
            with self._sessions_lock:
                with contextlib.suppress(ValueError):
                    self._sessions.remove(old)
        sess = _make_keepalive_session(pool_connections=2, pool_maxsize=4)
        self._tls.session = sess
        self._tls.last_used = time.monotonic()
        if sess is not None:
            with self._sessions_lock:
                self._sessions.append(sess)
        return sess

    def close(self) -> None:
        if self._bg_auth_task is not None and not self._bg_auth_task.done():
            with contextlib.suppress(Exception):
                self._bg_auth_task.cancel()
        self._bg_auth_task = None
        self._cancel_pool.shutdown(wait=False)
        self._write_pool.shutdown(wait=False)
        self._read_pool.shutdown(wait=False)
        with self._sessions_lock:
            for s in self._sessions:
                with contextlib.suppress(Exception):
                    s.close()
            self._sessions.clear()

    def _warm_worker_sync(self, url: str, headers: dict[str, str], min_idle_s: float, stagger_s: float) -> tuple[int, float]:
        """Warm this pool thread's Keep-Alive TLS socket ONLY if currently cold/idle >= min_idle_s.

        Returns (status_code_flag, retry_after):
          - (0, 0.0): already warm (skipped HTTP)
          - (1, 0.0): warmed successfully
          - (-1, retry_after): hit HTTP 429 (caller updates blocked_until)
          - (-2, 0.0): transient network/HTTP error (leaves last_used=0 so next sweep retries)
        """
        now_m = time.monotonic()
        sess = getattr(self._tls, "session", None)
        last_used = float(getattr(self._tls, "last_used", 0.0) or 0.0)
        if sess is not None and last_used > 0.0 and (now_m - last_used) < min_idle_s:
            if stagger_s > 0.0:
                time.sleep(stagger_s)
            return (0, 0.0)
        try:
            _http_sync(
                url,
                None,
                1.0,
                headers,
                True,
                self._get_session,
                self._reset_session,
                False,
                0.5,
            )
            rem = stagger_s - (time.monotonic() - now_m)
            if rem > 0.0:
                time.sleep(rem)
            return (1, 0.0)
        except ApiError as err:
            self._tls.last_used = 0.0
            if err.status == 429 or err.retry_after > 0:
                return (-1, float(err.retry_after))
            return (-2, 0.0)
        except Exception:
            self._tls.last_used = 0.0
            return (-2, 0.0)

    async def warm_hot_pools(
        self,
        probe_path: str,
        *,
        min_idle_s: float | None = None,
        include_cancel: bool = True,
        cancel_budget: int | None = None,
        write_budget: int | None = None,
    ) -> int:
        """Keep `_cancel_pool` (6) and `_write_pool` (6) TCP+TLS sockets warm off the trading hot path.

        Pass `cancel_budget=2` / `write_budget=2` while trading so at least 4 of 6 workers in BOTH
        dedicated pools ALWAYS remain 100% free for instant parallel cancels and order placements.
        """
        if _requests is None or not probe_path or self._warming or self.cooldown_left(is_cancel=False) > 0:
            return 0
        self._warming = True
        try:
            loop = asyncio.get_running_loop()
            url = self.base + (probe_path if probe_path.startswith("/") else "/" + probe_path)
            hdrs = self.headers(include_auth=False)
            idle_thr = self.WARM_IDLE_S if min_idle_s is None else max(2.0, float(min_idle_s))
            tasks = []
            if include_cancel:
                n_cancel = (
                    self.CANCEL_WORKERS
                    if cancel_budget is None
                    else max(0, min(self.CANCEL_WORKERS, int(cancel_budget)))
                )
                tasks.extend(
                    loop.run_in_executor(self._cancel_pool, self._warm_worker_sync, url, hdrs, idle_thr, 0.015)
                    for _ in range(n_cancel)
                )
            n_write = (
                self.WRITE_WORKERS
                if write_budget is None
                else max(0, min(self.WRITE_WORKERS, int(write_budget)))
            )
            if n_write > 0:
                tasks.extend(
                    loop.run_in_executor(self._write_pool, self._warm_worker_sync, url, hdrs, idle_thr, 0.015)
                    for _ in range(n_write)
                )
            if not tasks:
                return 0
            results = await asyncio.gather(*tasks, return_exceptions=True)
            warmed = 0
            for res in results:
                if not isinstance(res, tuple) or len(res) != 2:
                    continue
                flag, ra = res
                if flag == 1:
                    warmed += 1
                elif flag == -1:
                    now_m = time.monotonic()
                    wait = max(float(ra), self.BACKOFF_SECONDS)
                    self.blocked_until = max(self.blocked_until, now_m + wait)
                    self.rate_limit_hits.append(now_m)
            return warmed
        finally:
            self._warming = False

    def headers(self, include_auth: bool = True) -> dict[str, str]:
        h: dict[str, str] = {}
        if self.api_key:
            h["x-api-key"] = self.api_key
        if include_auth and self.jwt:
            h["Authorization"] = f"Bearer {self.jwt}"
        return h

    def cooldown_left(self, is_cancel: bool = False) -> float:
        until = self.cancel_blocked_until if is_cancel else self.blocked_until
        return max(0.0, until - time.monotonic())

    async def call(
        self,
        method: str,
        path: str,
        payload: dict | None = None,
        timeout: float = 12.0,
        priority: bool = False,
        include_auth: bool = True,
        before_send: Callable[[], str] | None = None,
        connect_timeout: float | None = None,
        bypass_cooldown: bool = False,
    ) -> Any:
        is_cancel = path in self._CANCEL_PATHS
        use_cancel_lane = is_cancel or bypass_cooldown
        is_place = (method.upper() == "POST") and (path in self._WRITE_PATHS)
        left = self.cooldown_left(is_cancel=use_cancel_lane)
        if left > 0:
            raise ApiError(f"Predict 限流冷却中（剩 {left:.0f}s）", status=429, retry_after=left)
        if method == "POST" and payload is None:
            payload = {}
        self.calls += 1
        loop = asyncio.get_running_loop()
        # Strict 3-lane physical thread isolation:
        #   - `_cancel_pool` (6): cancel & emergency cancel auth ONLY
        #   - `_write_pool`  (6): POST /orders placement ONLY (never blocked by reconcile GETs or reads!)
        #   - `_read_pool`   (8): market reads, auth, and priority reconcile GETs
        pool = self._cancel_pool if use_cancel_lane else (self._write_pool if is_place else self._read_pool)
        allow_stale_retry = (method == "GET") or is_cancel
        allow_timeout_retry = is_cancel

        async def _do() -> str:
            if (rem := self.cooldown_left(is_cancel=use_cancel_lane)) > 0:
                raise ApiError(f"Predict 限流冷却中（剩 {rem:.0f}s）", status=429, retry_after=rem)
            if before_send is not None:
                abort_why = before_send()
                if abort_why:
                    raise OrderNotSent(abort_why, status=0)
            try:
                return await loop.run_in_executor(
                    pool,
                    _http_sync,
                    self.base + path,
                    payload,
                    timeout,
                    self.headers(include_auth),
                    allow_stale_retry,
                    self._get_session,
                    self._reset_session,
                    allow_timeout_retry,
                    connect_timeout,
                    before_send,
                )
            except ApiError as err:
                if err.status == 429 or err.retry_after > 0:
                    now_m = time.monotonic()
                    wait = max(err.retry_after, self.BACKOFF_SECONDS)
                    self.blocked_until = max(self.blocked_until, now_m + wait)
                    if use_cancel_lane:
                        c_wait = min(5.0, err.retry_after) if err.retry_after > 0 else 1.0
                        self.cancel_blocked_until = max(self.cancel_blocked_until, now_m + c_wait)
                    if err.status == 429:
                        self.rate_limit_hits.append(now_m)
                raise

        if use_cancel_lane or is_place:
            raw = await _do()
        elif priority:
            async with self._gate:
                raw = await _do()
        else:
            async with self._read_gate, self._gate:
                raw = await _do()
        try:
            return json.loads(raw) if raw else {}
        except json.JSONDecodeError:
            raise ApiError("Predict 返回非 JSON 应答") from None

    def _get_auth_lock(self) -> asyncio.Lock:
        loop = asyncio.get_running_loop()
        if self._auth_lock is None or self._auth_lock[0] is not loop:
            self._auth_lock = (loop, asyncio.Lock())
        return self._auth_lock[1]

    def _schedule_bg_auth_refresh(self) -> None:
        if self.wallet is None or self.cooldown_left(is_cancel=False) > 0:
            return
        if self._bg_auth_task is not None and not self._bg_auth_task.done():
            return

        async def _bg_refresh() -> None:
            with contextlib.suppress(Exception):
                await self.ensure_auth(min_ttl_s=self.JWT_PROACTIVE_REFRESH_S)

        with contextlib.suppress(RuntimeError):
            self._bg_auth_task = asyncio.create_task(_bg_refresh(), name="v5e-bg-auth")

    async def ensure_auth(self, *, is_cancel: bool = False, min_ttl_s: float | None = None) -> None:
        now_s = time.time()
        margin = (
            float(min_ttl_s)
            if min_ttl_s is not None
            else float(self.JWT_CANCEL_HARD_MARGIN_S if is_cancel else self.JWT_SOFT_REFRESH_S)
        )
        if self.jwt and (not self.jwt_exp or now_s < self.jwt_exp - margin):
            if is_cancel and self.jwt_exp and now_s >= self.jwt_exp - self.JWT_SOFT_REFRESH_S:
                self._schedule_bg_auth_refresh()
            return
        async with self._get_auth_lock():
            now_s = time.time()
            if self.jwt and (not self.jwt_exp or now_s < self.jwt_exp - margin):
                if is_cancel and self.jwt_exp and now_s >= self.jwt_exp - self.JWT_SOFT_REFRESH_S:
                    self._schedule_bg_auth_refresh()
                return
            if self.wallet is None:
                raise ApiError("未配置钱包，无法登录 Predict")
            msg_resp = await self.call(
                "GET",
                "/auth/message",
                timeout=4.0,
                priority=True,
                include_auth=False,
                connect_timeout=1.5,
                bypass_cooldown=is_cancel,
            )
            message = str(((msg_resp or {}).get("data") or {}).get("message") or "")
            if not message:
                raise ApiError(f"登录消息异常: {msg_resp}")
            sig = self.wallet.sign_text(message)
            auth_resp = await self.call(
                "POST",
                "/auth",
                {"signer": self.wallet.maker, "signature": sig, "message": message},
                timeout=4.0,
                priority=True,
                include_auth=False,
                connect_timeout=1.5,
                bypass_cooldown=is_cancel,
            )
            token = str(((auth_resp or {}).get("data") or {}).get("token") or "")
            if not token:
                raise ApiError("Predict 登录未返回 JWT token")
            self.jwt = token
            self.jwt_exp = _jwt_expiry(token)

    async def authed(
        self,
        method: str,
        path: str,
        payload: dict | None = None,
        timeout: float = 12.0,
        priority: bool = False,
        before_send: Callable[[], str] | None = None,
        connect_timeout: float | None = None,
    ) -> Any:
        is_cancel = path in self._CANCEL_PATHS
        if is_cancel:
            await self.ensure_auth(is_cancel=True)
        else:
            await self.ensure_auth()
        used = self.jwt
        try:
            return await self.call(
                method,
                path,
                payload,
                timeout=timeout,
                priority=priority,
                include_auth=True,
                before_send=before_send,
                connect_timeout=connect_timeout,
            )
        except ApiError as err:
            if err.status != 401 or self.wallet is None or "do not belong to this wallet" in str(err).lower():
                raise
            if self.jwt == used:
                self.jwt = ""
            if is_cancel:
                await self.ensure_auth(is_cancel=True)
            else:
                await self.ensure_auth()
            return await self.call(
                method,
                path,
                payload,
                timeout=timeout,
                priority=priority,
                include_auth=True,
                before_send=before_send,
                connect_timeout=connect_timeout,
            )

    # --- Public Market Reads ---
    async def get_category(self, slug: str) -> dict | None:
        try:
            res = await self.call("GET", f"/categories/{urllib.parse.quote(slug)}", include_auth=False)
            return res if isinstance(res, dict) else None
        except ApiError as err:
            if err.status == 404:
                return None
            raise

    @staticmethod
    def _listing_complete(node: Mapping[str, Any]) -> bool:
        """Match huice preopen.listing_complete: verify category node has every signing field before skipping /markets/{id}."""
        req = ("id", "conditionId", "status", "tradingStatus", "outcomes", "feeRateBps", "isNegRisk", "isYieldBearing")
        if not all(k in node for k in req):
            return False
        outcomes = node.get("outcomes")
        return (
            isinstance(outcomes, list)
            and len(outcomes) >= 2
            and all(
                isinstance(o, Mapping) and (o.get("onChainId") or o.get("tokenId") or o.get("token_id"))
                for o in outcomes
            )
        )

    async def discover_market(self, slug: str, now_ms: int) -> MarketMeta | None:
        cat = await self.get_category(slug)
        if not cat:
            return None
        cat_strike = extract_start_price(cat)
        found: list[dict] = []

        def walk(node: Any, depth: int = 0) -> None:
            if depth > 7:
                return
            if isinstance(node, dict):
                if node.get("id") is not None and ("conditionId" in node or "question" in node or "outcomes" in node):
                    found.append(node)
                    return
                for v in node.values():
                    walk(v, depth + 1)
            elif isinstance(node, list):
                for v in node:
                    walk(v, depth + 1)

        walk(cat)
        if not found:
            return None
        node = found[0]
        mid = str(node.get("id") or "")
        meta = parse_market_meta(node, slug, now_ms) if self._listing_complete(node) else None
        # Fallback to authoritative GET /markets/{id} if category omitted feeRateBps/isNegRisk/isYieldBearing/tokens/startPrice
        if mid and (meta is None or (meta.start_price is None and cat_strike is None)):
            with contextlib.suppress(Exception):
                detail = await self.get_market(mid)
                det_meta = parse_market_meta(detail, slug, now_ms)
                if det_meta is not None:
                    meta = det_meta
        if meta is None:
            meta = parse_market_meta(node, slug, now_ms)
        if meta is None:
            return None
        if meta.start_price is None and cat_strike is not None:
            meta.start_price = cat_strike
        return meta

    async def get_market(self, market_id: str) -> dict:
        ans = await self.call("GET", f"/markets/{urllib.parse.quote(str(market_id))}", include_auth=False)
        if isinstance(ans, dict) and ans.get("success") is False:
            raise ApiError(f"市场详情失败: {ans}")
        data = ans.get("data", ans) if isinstance(ans, dict) else {}
        if not isinstance(data, dict) or not data:
            raise ApiError("市场详情格式异常")
        return data

    async def get_orderbook(self, market_id: str) -> tuple[tuple[tuple[float, float], ...], tuple[tuple[float, float], ...]]:
        ans = await self.call("GET", f"/markets/{urllib.parse.quote(str(market_id))}/orderbook", include_auth=False)
        book = ans.get("data", ans) if isinstance(ans, dict) else {}
        if not isinstance(book, dict) or ("bids" not in book and "asks" not in book):
            raise ApiError("订单簿格式异常")
        return parse_levels(book.get("bids"), True), parse_levels(book.get("asks"), False)

    # --- Authenticated Trading Calls ---
    async def create_order(self, body: dict, *, before_send: Callable[[], str] | None = None) -> dict[str, str]:
        try:
            ans = await self.authed(
                "POST",
                "/orders",
                body,
                timeout=self.CREATE_READ_TIMEOUT_S,
                priority=True,
                before_send=before_send,
                connect_timeout=self.CREATE_CONNECT_TIMEOUT_S,
            )
        except OrderNotSent:
            raise
        except ApiError as err:
            text_l = str(err).lower()
            is_dup = err.status == 409 or any(
                w in text_l for w in ("already exist", "already placed", "duplicate", "exists")
            )
            if (400 <= err.status < 500 or "限流冷却中" in str(err)) and not is_dup:
                raise OrderRejected(str(err), status=err.status, retry_after=err.retry_after) from None
            raise
        data = ans.get("data") if isinstance(ans, dict) else None
        if not isinstance(ans, dict) or ans.get("success") is False or not isinstance(data, dict):
            msg = json.dumps(ans, ensure_ascii=False)[:240]
            if any(w in msg.lower() for w in ("already exist", "already placed", "duplicate", "exists")):
                raise ApiError(f"重复订单待对账: {msg}", status=409)
            raise OrderRejected(f"下单被拒: {msg}", status=400)
        oid = str(data.get("orderId") or data.get("id") or data.get("order_id") or "")
        if not oid:
            raise ApiError(f"下单应答缺少 orderId: {json.dumps(ans, ensure_ascii=False)[:200]}")
        return {
            "order_id": oid,
            "hash": str(data.get("orderHash") or data.get("hash") or "").lower(),
            "code": str(data.get("code") or ""),
        }

    @staticmethod
    def _parse_remove_response(ans: Any) -> dict[str, list[str]]:
        if not isinstance(ans, dict) or ans.get("success") is False:
            raise ApiError(f"撤单被拒: {json.dumps(ans, ensure_ascii=False)[:240]}")
        data = ans.get("data") if isinstance(ans.get("data"), dict) else ans
        return {
            "removed": [str(i) for i in (data.get("removed") or [])],
            "noop": [str(i) for i in (data.get("noop") or [])],
        }

    @staticmethod
    def _is_hedgeable_cancel_error(exc: BaseException) -> bool:
        """True for transient transport/timeout/5xx errors where a 2nd warm lane can rescue immediately."""
        if isinstance(exc, OrderNotSent):
            return False
        if isinstance(exc, ApiError):
            if exc.status in (400, 401, 403, 404, 422, 429):
                return False
            return exc.status == 0 or exc.status >= 500
        return isinstance(exc, Exception)

    async def _remove_hedged(self, path: str, payload: dict[str, Any]) -> dict[str, list[str]]:
        # Only await auth upfront if JWT is missing or inside hard 30s margin so normal soft-window
        # background refresh never runs ahead of the primary cancel HTTP call.
        now_s = time.time()
        if (not self.jwt) or (self.jwt_exp and now_s >= self.jwt_exp - self.JWT_CANCEL_HARD_MARGIN_S):
            await self.ensure_auth(is_cancel=True)

        won = threading.Event()

        def _abort_if_won() -> str:
            return "撤单已由竞速通道完成" if won.is_set() else ""

        async def _send_once() -> dict[str, list[str]]:
            ans = await self.authed(
                "POST",
                path,
                payload,
                timeout=self.CANCEL_READ_TIMEOUT_S,
                priority=True,
                before_send=_abort_if_won,
                connect_timeout=self.CANCEL_CONNECT_TIMEOUT_S,
            )
            return self._parse_remove_response(ans)

        def _consume_loser(fut: asyncio.Task[Any]) -> None:
            if not fut.cancelled():
                with contextlib.suppress(BaseException):
                    fut.exception()

        primary = asyncio.create_task(_send_once(), name="v5e-cancel-primary")
        hedge: asyncio.Task[dict[str, list[str]]] | None = None
        try:
            hedge_delay = float(self.CANCEL_HEDGE_DELAY_S)
            if hedge_delay <= 0.0:
                res = await primary
                won.set()
                return res

            done, _ = await asyncio.wait({primary}, timeout=hedge_delay)
            if primary in done:
                try:
                    res = primary.result()
                    won.set()
                    return res
                except BaseException as primary_err:
                    if not self._is_hedgeable_cancel_error(primary_err) or self.cooldown_left(is_cancel=True) > 0:
                        raise
                    res = await _send_once()
                    won.set()
                    return res

            # Primary still in flight past CANCEL_HEDGE_DELAY_S (120ms): keep primary alive and race a 2nd warm lane!
            if self.cooldown_left(is_cancel=True) > 0:
                res = await primary
                won.set()
                return res

            hedge = asyncio.create_task(_send_once(), name="v5e-cancel-hedge")
            pending: set[asyncio.Task[dict[str, list[str]]]] = {primary, hedge}
            last_err: BaseException | None = None
            while pending:
                finished, pending = await asyncio.wait(pending, return_when=asyncio.FIRST_COMPLETED)
                for t in finished:
                    try:
                        res = t.result()
                        won.set()
                        for other in (pending | finished):
                            if other is not t:
                                if other.done():
                                    _consume_loser(other)
                                else:
                                    other.add_done_callback(_consume_loser)
                        return res
                    except BaseException as exc:
                        last_err = exc
            assert last_err is not None
            raise last_err
        except asyncio.CancelledError:
            won.set()
            if not primary.done():
                primary.cancel()
                primary.add_done_callback(_consume_loser)
            if hedge is not None and not hedge.done():
                hedge.cancel()
                hedge.add_done_callback(_consume_loser)
            raise

    async def remove_orders(self, ids: list[str]) -> dict[str, list[str]]:
        if not ids:
            return {"removed": [], "noop": []}
        return await self._remove_hedged("/orders/remove", {"data": {"ids": [str(i) for i in ids]}})

    async def remove_orders_by_hash(self, hashes: list[str]) -> dict[str, list[str]]:
        """Official Predict.fun POST /v1/orders/remove-by-hash (1-RTT cancel without waiting for order_id).

        Note: Predict rejects the entire batch with HTTP 400 if any hash does not exist on its engine yet,
        so callers cancelling in-flight/unknown orders should pass a single hash `[order_hash]`.
        """
        if not hashes:
            return {"removed": [], "noop": []}
        return await self._remove_hedged("/orders/remove-by-hash", {"data": {"hashes": [str(h) for h in hashes]}})

    async def get_order_by_hash(
        self,
        order_hash: str,
        *,
        priority: bool = False,
        timeout: float = 12.0,
        connect_timeout: float | None = None,
    ) -> dict | None:
        try:
            ans = await self.authed(
                "GET",
                f"/orders/{urllib.parse.quote(order_hash)}",
                timeout=timeout,
                priority=priority,
                connect_timeout=connect_timeout,
            )
        except ApiError as err:
            if err.status == 404:
                return None
            raise
        if isinstance(ans, dict) and ans.get("success") is False:
            raise ApiError(f"查询订单失败: {ans}")
        row = ans.get("data", ans) if isinstance(ans, dict) else None
        if isinstance(row, list):
            want = order_hash.lower()
            row = next(
                (r for r in row if isinstance(r, dict) and extract_order_keys(r)[0] == want),
                next((r for r in row if isinstance(r, dict) and (r.get("id") is not None or r.get("order") or r.get("status"))), None),
            )
        if isinstance(row, dict) and (row.get("id") is not None or row.get("order") or row.get("status")):
            return row
        return None

    async def _paged_list(self, path: str, query: dict[str, Any], max_pages: int = 10) -> tuple[list[dict], bool]:
        rows: list[dict] = []
        after = ""
        for _ in range(max_pages):
            q = {**query, "first": 50}
            if after:
                q["after"] = after
            ans = await self.authed("GET", f"{path}?{urllib.parse.urlencode(q)}")
            if isinstance(ans, dict) and ans.get("success") is False:
                raise ApiError(f"拉取 {path} 失败: {ans}")
            data = ans.get("data", ans) if isinstance(ans, dict) else ans
            page: list[Any] = []
            if isinstance(data, dict):
                for key in ("items", "orders", "positions", "results", "rows"):
                    if isinstance(data.get(key), list):
                        page = data[key]
                        break
            elif isinstance(data, list):
                page = data
            rows.extend(r for r in page if isinstance(r, dict))
            cursor = ans.get("cursor") if isinstance(ans, dict) else None
            if isinstance(cursor, dict):
                cursor = cursor.get("after") or cursor.get("next") or cursor.get("endCursor")
            if not cursor or not page or str(cursor) == after:
                return rows, True
            after = str(cursor)
        return rows, False

    async def get_open_orders(self, max_pages: int = 10) -> tuple[list[dict], bool]:
        return await self._paged_list("/orders", {"status": "OPEN"}, max_pages=max_pages)

    async def get_positions(self, max_pages: int = 20) -> tuple[list[dict], bool]:
        return await self._paged_list("/positions", {}, max_pages=max_pages)

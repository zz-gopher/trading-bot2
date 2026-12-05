"""BNB Chain JSON-RPC client & crash-safe automated Predict.fun position redeemer (EOA + Kernel 0.3.1).

Directly implements the verified Predict.fun BNB Chain Mainnet (56) contract ABIs, Kernel.execute wrapper,
5-step USDT/ERC-1155 approval matrix, PayoutRedemption log decoding, and crash-safe redeem state machine:
- Pre-simulates via eth_estimateGas before spending gas (reverts -> TxNotSent, zero gas wasted).
- Persists pending tx_hash in SQLite BEFORE eth_sendRawTransaction (crash-safe: never double-redeems).
- Reconciles pending tx receipts first; stops sending further txs if one goes TxPending.
- Enforces minimum BNB gas floor and minimum redeemable USD floor.
"""
from __future__ import annotations

import asyncio
import contextlib
import json
import logging
import re
import threading
import time
from concurrent.futures import ThreadPoolExecutor
from typing import Any, Callable

from ledger import Ledger
from predict_client import (
    ApiError,
    PredictApi,
    RPC_URLS,
    Wallet,
    ZERO_ADDRESS,
    _eth_deps,
    _http_sync,
    _make_keepalive_session,
    from_wei,
    tokens_key,
)

LOG = logging.getLogger("v5e.chain")

RPC_TIMEOUT = 15.0
MAX_UINT256 = (1 << 256) - 1
SETTLED_MARKET_STATUSES = {"RESOLVED", "SETTLED", "CLOSED", "FINALIZED"}
TX_REFUSED = ("insufficient funds", "underpriced", "intrinsic gas too low", "exceeds block gas limit", "txpool is full")

PAYOUT_TOKENS_TOPIC = "0x2682012a4a4f1973119f1c9b90745d1bd91fa2bab387344f044cb3586864d18d"
PAYOUT_ADAPTER_TOPIC = "0x9140a6a270ef945260c03894b3c6b3b2695e9d5101feef0ff24fec960cfd3224"

# huice 1.150.0 (RDM-REVERT-REASON-DROPPED): 4-byte custom revert selectors from Predict CTF / Adapter / Kernel ABIs.
REVERT_ERRORS: dict[str, str] = {
    "0xe237d922": "ERC1155MissingApprovalForAll: 结果代币未授权给调用合约",
    "0x03dee4c5": "ERC1155InsufficientBalance: 链上份额少于要领数量",
    "0xcd7769ff": "NotApprovedForAll: 多结果适配器未获结果代币授权",
    "0x1c1f9e2e": "NotAllowedToTransfer: 合约禁止本次转移",
    "0xfc220038": "Insolvent: 收益金库流动性不足",
    "0x855bef1a": "VTokenCallFailed: 收益金库(Venus)取款失败",
    "0xe2517d3f": "AccessControlUnauthorizedAccount: 合约拒绝该调用方",
    "0x48f5c3ed": "InvalidCaller: Predict智能钱包不接受当前签名地址调用",
}


class RpcRefused(ApiError):
    def __init__(self, message: str, said: str = ""):
        super().__init__(message)
        self.said = said


class TxNotSent(ApiError):
    """Transaction never entered the network."""


class TxPending(ApiError):
    def __init__(self, message: str, tx_hash: str = ""):
        super().__init__(message)
        self.tx_hash = tx_hash


class TxReverted(ApiError):
    def __init__(self, message: str, tx_hash: str = "", fee: int | None = None):
        super().__init__(message)
        self.tx_hash = tx_hash
        self.fee = fee


class Sent(str):
    gas_price: int | None = None

    def __new__(cls, tx_hash: str, gas_price: int | None = None):
        obj = super().__new__(cls, tx_hash)
        obj.gas_price = gas_price
        return obj


class Redeemed(str):
    payout: int | None = None
    fee: int | None = None

    def __new__(cls, tx_hash: str, payout: int | None = None, fee: int | None = None):
        obj = super().__new__(cls, tx_hash)
        obj.payout = payout
        obj.fee = fee
        return obj


def bnb_text(wei: int | None) -> str:
    if wei is None:
        return "N/A"
    return f"{from_wei(wei):.7f}".rstrip("0").rstrip(".")


def _rpc_err_text(err: Any) -> str:
    if not isinstance(err, dict):
        return str(err)[:160]
    msg = str(err.get("message") or (f"code {err['code']}" if err.get("code") is not None else "?")).strip()
    data = err.get("data")
    if isinstance(data, dict):
        data = data.get("data") or data.get("message") or ""
    blob = data.strip() if isinstance(data, str) and re.fullmatch(r"0x[0-9a-fA-F]*", data.strip()) else ""
    if blob:
        msg = msg.removesuffix(": " + blob)
    else:
        m_rev = re.fullmatch(r"(execution reverted):\s*(0x[0-9a-fA-F]{8,})", msg)
        if m_rev:
            msg, blob = m_rev.group(1), m_rev.group(2)
    sel = blob[:10].lower()
    if len(sel) >= 10 and sel not in {"0x08c379a0", "0x4e487b71"}:
        decoded = REVERT_ERRORS.get(sel)
        suffix = f" ({sel} {decoded})" if decoded else f" (selector {sel})"
        return f"{msg[:120]}{suffix}"
    return (msg or blob)[:140]


def winning_index_set(market: dict[str, Any]) -> tuple[bool, int | None, bool, str]:
    status = str(market.get("status") or "").upper()
    is_settled = status in SETTLED_MARKET_STATUSES
    outcomes = [o for o in (market.get("outcomes") or []) if isinstance(o, dict)]
    won_sets: list[tuple[int, str]] = []
    for i, o in enumerate(outcomes):
        st = str(o.get("status") or "").upper()
        if st in {"WON", "WIN", "WINNER"} or o.get("won") is True:
            idx = int(o.get("indexSet") or (i + 1))
            won_sets.append((idx, str(o.get("name") or f"idx{idx}")))
    if len(won_sets) == 1:
        return is_settled, won_sets[0][0], False, won_sets[0][1]
    if len(won_sets) > 1:
        return is_settled, None, True, "/".join(n for _, n in won_sets)
    res = market.get("resolution")
    if isinstance(res, dict):
        rname = str(res.get("name") or "").strip().lower()
        ridx = res.get("indexSet")
        if ridx is not None:
            with contextlib.suppress(TypeError, ValueError):
                return is_settled, int(ridx), False, str(res.get("name") or f"idx{ridx}")
        if rname:
            for i, o in enumerate(outcomes):
                if str(o.get("name") or "").strip().lower() == rname:
                    return is_settled, int(o.get("indexSet") or (i + 1)), False, str(o.get("name") or rname)
    return is_settled, None, False, ""


class BnbChainClient:
    """Async BNB Chain JSON-RPC client for balances, 5-step approvals, and position redemption."""

    RECEIPT_POLL_SECONDS = 3.0

    def __init__(self, wallet: Wallet, rpc_url: str = ""):
        self.wallet = wallet
        self.addresses = wallet.addresses
        self.rpc_url = (rpc_url or RPC_URLS.get(wallet.chain_id, RPC_URLS[56])).strip()
        self._pool = ThreadPoolExecutor(max_workers=2, thread_name_prefix="v5e-bnb-rpc")
        self._tls = threading.local()
        self._sessions_lock = threading.Lock()
        self._sessions: list[Any] = []
        self._send_lock: tuple[Any, asyncio.Lock] | None = None

    def _get_session(self) -> Any:
        sess = getattr(self._tls, "session", None)
        if sess is None:
            sess = _make_keepalive_session(pool_connections=2, pool_maxsize=2)
            self._tls.session = sess
            if sess is not None:
                with self._sessions_lock:
                    self._sessions.append(sess)
        return sess

    def _reset_session(self) -> Any:
        old = getattr(self._tls, "session", None)
        if old is not None:
            with contextlib.suppress(Exception):
                old.close()
            with self._sessions_lock:
                with contextlib.suppress(ValueError):
                    self._sessions.remove(old)
        sess = _make_keepalive_session(pool_connections=2, pool_maxsize=2)
        self._tls.session = sess
        if sess is not None:
            with self._sessions_lock:
                self._sessions.append(sess)
        return sess

    def close(self) -> None:
        self._pool.shutdown(wait=False)
        with self._sessions_lock:
            for s in self._sessions:
                with contextlib.suppress(Exception):
                    s.close()
            self._sessions.clear()

    def _get_send_lock(self) -> asyncio.Lock:
        loop = asyncio.get_running_loop()
        if self._send_lock is None or self._send_lock[0] is not loop:
            self._send_lock = (loop, asyncio.Lock())
        return self._send_lock[1]

    async def rpc(self, method: str, params: list[Any]) -> Any:
        loop = asyncio.get_running_loop()
        payload = {"jsonrpc": "2.0", "id": 1, "method": method, "params": params}
        allow_stale_retry = (method != "eth_sendRawTransaction")
        raw = await loop.run_in_executor(
            self._pool,
            _http_sync,
            self.rpc_url,
            payload,
            RPC_TIMEOUT,
            {},
            allow_stale_retry,
            self._get_session,
            self._reset_session,
        )
        try:
            data = json.loads(raw) if raw else {}
        except json.JSONDecodeError:
            raise ApiError("BNB RPC 未返回有效 JSON") from None
        if isinstance(data, dict) and data.get("error"):
            err = data["error"]
            said = err.get("message") if isinstance(err, dict) else str(err)
            raise RpcRefused(f"RPC 错误: {_rpc_err_text(err)}", str(said or ""))
        return data.get("result") if isinstance(data, dict) else None

    @staticmethod
    def encode(signature: str, types: list[str], args: list[Any]) -> bytes:
        _, _, _, _, eth_abi, eth_utils = _eth_deps()
        return eth_utils.keccak(text=signature)[:4] + eth_abi.encode(types, args)

    async def call(self, to: str, data: bytes) -> bytes:
        res = await self.rpc("eth_call", [{"to": to, "data": "0x" + data.hex()}, "latest"])
        return bytes.fromhex(str(res or "0x").removeprefix("0x"))

    async def call_uint(self, to: str, signature: str, types: list[str], args: list[Any]) -> int:
        out = await self.call(to, self.encode(signature, types, args))
        return int.from_bytes(out[:32], "big") if len(out) >= 32 else 0

    async def usdt_balance(self, owner: str | None = None) -> int:
        return await self.call_uint(self.addresses["USDT"], "balanceOf(address)", ["address"], [owner or self.wallet.maker])

    async def bnb_balance(self, owner: str | None = None) -> int:
        raw = await self.rpc("eth_getBalance", [owner or self.wallet.signer, "latest"])
        return int(str(raw or "0x0"), 16)

    async def allowance(self, spender_key: str, owner: str | None = None) -> int:
        return await self.call_uint(
            self.addresses["USDT"], "allowance(address,address)", ["address", "address"],
            [owner or self.wallet.maker, self.addresses[spender_key]],
        )

    async def approved_for_all(self, token_key: str, operator_key: str, owner: str | None = None) -> bool:
        return bool(await self.call_uint(
            self.addresses[token_key], "isApprovedForAll(address,address)", ["address", "address"],
            [owner or self.wallet.maker, self.addresses[operator_key]],
        ))

    async def account_owner(self, predict_account: str | None = None) -> str:
        acct = predict_account or self.wallet.predict_account
        if not acct:
            return self.wallet.signer
        out = await self.call(
            self.addresses["ECDSA_VALIDATOR"],
            self.encode("ecdsaValidatorStorage(address)", ["address"], [acct]),
        )
        return "0x" + out[12:32].hex() if len(out) >= 32 else ZERO_ADDRESS

    async def outcome_balance(self, token_id: str | int, neg_risk: bool, yield_bearing: bool, owner: str | None = None) -> int | None:
        text = str(token_id).strip()
        tid = int(text, 16) if text.lower().startswith("0x") else int(text)
        out = await self.call(
            self.addresses[tokens_key(neg_risk, yield_bearing)],
            self.encode("balanceOf(address,uint256)", ["address", "uint256"], [owner or self.wallet.maker, tid]),
        )
        return int.from_bytes(out[:32], "big") if len(out) >= 32 else None

    @staticmethod
    def approval_steps(yield_bearing: bool = False) -> list[tuple[str, str, str]]:
        prefix = "YIELD_BEARING_" if yield_bearing else ""
        ct, ex, nex, adapter = (prefix + k for k in ("CONDITIONAL_TOKENS", "CTF_EXCHANGE", "NEG_RISK_CTF_EXCHANGE", "NEG_RISK_ADAPTER"))
        nct = tokens_key(True, yield_bearing)
        word = "收益型" if yield_bearing else ""
        return [
            (f"{word}结果代币(1155) -> 交易所", f"1155:{ct}", ex),
            (f"{word}结果代币(1155) -> 多结果交易所", f"1155:{nct}", nex),
            (f"{word}结果代币(1155) -> 多结果适配器", f"1155:{nct}", adapter),
            (f"{word}USDT 额度 -> 交易所", "20", ex),
            (f"{word}USDT 额度 -> 多结果交易所", "20", nex),
        ]

    async def check_approvals(self, yield_bearing: bool = False) -> list[tuple[str, bool]]:
        out: list[tuple[str, bool]] = []
        for label, kind, spender in self.approval_steps(yield_bearing):
            if kind == "20":
                ok = (await self.allowance(spender)) >= 10 ** 24
            else:
                ok = await self.approved_for_all(kind.partition(":")[2], spender)
            out.append((label, ok))
        return out

    async def set_approvals(self, yield_bearing: bool = False, log_fn: Callable[[str], None] | None = None) -> list[tuple[str, str]]:
        out: list[tuple[str, str]] = []
        for label, kind, spender in self.approval_steps(yield_bearing):
            try:
                if kind == "20":
                    if (await self.allowance(spender)) >= 10 ** 24:
                        out.append((label, "已授权"))
                        continue
                    tx = await self.send(
                        self.addresses["USDT"],
                        self.encode("approve(address,uint256)", ["address", "uint256"], [self.addresses[spender], MAX_UINT256]),
                    )
                else:
                    tok = kind.partition(":")[2]
                    if await self.approved_for_all(tok, spender):
                        out.append((label, "已授权"))
                        continue
                    tx = await self.send(
                        self.addresses[tok],
                        self.encode("setApprovalForAll(address,bool)", ["address", "bool"], [self.addresses[spender], True]),
                    )
                if log_fn:
                    log_fn(f"{label}: 已发送 {tx}，等待确认...")
                await self.wait(tx)
                out.append((label, f"已完成 {tx}"))
            except Exception as err:
                out.append((label, f"失败: {err}"))
                break
        return out

    async def send(self, to: str, data: bytes, value: int = 0, on_sent: Any = None) -> Sent:
        if self.wallet.predict_account:
            execution = bytes.fromhex(to[2:]) + value.to_bytes(32, "big") + data
            data = self.encode("execute(bytes32,bytes)", ["bytes32", "bytes"], [bytes(32), execution])
            to, value = self.wallet.predict_account, 0
        sender = self.wallet.signer
        async with self._get_send_lock():
            try:
                nonce = int(str(await self.rpc("eth_getTransactionCount", [sender, "pending"])), 16)
                gas_price = int(str(await self.rpc("eth_gasPrice", [])), 16)
                est = await self.rpc("eth_estimateGas", [{"from": sender, "to": to, "data": "0x" + data.hex(), "value": hex(value)}])
                gas = int(str(est), 16) * 125 // 100
            except ApiError as err:
                raise TxNotSent(str(err), status=err.status, retry_after=err.retry_after) from err
            except (TypeError, ValueError) as err:
                raise TxNotSent(f"RPC 预估返回非法数字: {err}") from err

            tx = {
                "chainId": self.wallet.chain_id,
                "nonce": nonce,
                "gasPrice": gas_price,
                "gas": gas,
                "to": to,
                "value": value,
                "data": "0x" + data.hex(),
            }
            raw = self.wallet.sign_transaction(tx)
            _, _, _, _, _, eth_utils = _eth_deps()
            tx_hash = Sent("0x" + eth_utils.keccak(raw).hex(), gas_price)
            if on_sent is not None:
                try:
                    await on_sent(tx_hash)
                except TxNotSent:
                    raise
                except Exception as err:
                    raise TxNotSent(f"交易落盘失败，未广播: {err}") from err
            try:
                ans = await self.rpc("eth_sendRawTransaction", ["0x" + raw.hex()])
            except RpcRefused as err:
                said = err.said.lower()
                if "already known" in said or "known transaction" in said:
                    return tx_hash
                if "nonce too low" in said:
                    if await self.rpc("eth_getTransactionByHash", [str(tx_hash)]):
                        return tx_hash
                    raise TxNotSent(str(err)) from err
                if any(w in said for w in TX_REFUSED):
                    raise TxNotSent(str(err)) from err
                raise
            return Sent(str(ans), gas_price) if ans else tx_hash

    async def receipt(self, tx_hash: str) -> dict[str, Any] | None:
        found = await self.rpc("eth_getTransactionReceipt", [str(tx_hash)])
        return found if isinstance(found, dict) and found.get("blockNumber") else None

    @staticmethod
    def receipt_fee(receipt: Any, signed_price: int | None = None) -> int | None:
        def _q(val: Any) -> int | None:
            if isinstance(val, int) and not isinstance(val, bool):
                return val if val >= 0 else None
            t = str(val or "").strip().lower()
            return int(t, 16) if re.fullmatch(r"0x[0-9a-f]{1,64}", t) else None
        if not isinstance(receipt, dict):
            return None
        used = _q(receipt.get("gasUsed"))
        price = _q(receipt.get("effectiveGasPrice"))
        if price is None:
            price = _q(signed_price)
        return (used * price) if (used is not None and price is not None) else None

    def redeem_payout(self, receipt: Any, contract: str, neg_risk: bool) -> int | None:
        try:
            _, _, _, _, eth_abi, _ = _eth_deps()
            topic = PAYOUT_ADAPTER_TOPIC if neg_risk else PAYOUT_TOKENS_TOPIC
            redeemer = "0x" + "0" * 24 + self.wallet.maker[2:].lower()
            for log in (receipt.get("logs") or []) if isinstance(receipt, dict) else []:
                topics = [str(t).lower() for t in (log.get("topics") or [])] if isinstance(log, dict) else []
                if len(topics) < 2 or topics[0] != topic or topics[1] != redeemer:
                    continue
                if str(log.get("address") or "").lower() != contract.lower():
                    continue
                types = ["uint256[]", "uint256"] if neg_risk else ["bytes32", "uint256[]", "uint256"]
                raw_data = bytes.fromhex(str(log.get("data") or "0x").removeprefix("0x"))
                return int(eth_abi.decode(types, raw_data)[-1])
        except Exception:
            return None
        return None

    async def wait(self, tx_hash: str, timeout: float = 120.0) -> dict[str, Any]:
        deadline = time.monotonic() + timeout
        last_err = ""
        while time.monotonic() < deadline:
            pause = self.RECEIPT_POLL_SECONDS
            try:
                rcpt, last_err = await self.receipt(tx_hash), ""
            except ApiError as err:
                rcpt, last_err = None, str(err)
                pause = max(pause, float(err.retry_after or 0.0))
            if isinstance(rcpt, dict) and rcpt.get("blockNumber"):
                if int(str(rcpt.get("status") or "0x0"), 16) != 1:
                    raise TxReverted(
                        f"链上交易回滚: {tx_hash}",
                        str(tx_hash),
                        self.receipt_fee(rcpt, getattr(tx_hash, "gas_price", None)),
                    )
                return rcpt
            await asyncio.sleep(min(pause, max(0.2, deadline - time.monotonic())))
        raise TxPending(f"等待链上确认超时 ({last_err or 'pending'}): {tx_hash}", str(tx_hash))

    def redeem_target(self, neg_risk: bool, yield_bearing: bool) -> str:
        return self.addresses[("YIELD_BEARING_" if yield_bearing else "") + ("NEG_RISK_ADAPTER" if neg_risk else "CONDITIONAL_TOKENS")]

    async def redeem(
        self,
        condition_id: str,
        index_set: int,
        amount: int,
        neg_risk: bool,
        yield_bearing: bool,
        on_sent: Any = None,
    ) -> Redeemed:
        cid = condition_id.strip()
        if cid.lower().startswith("0x"):
            cid = cid[2:]
        cond = bytes.fromhex(cid)
        target = self.redeem_target(neg_risk, yield_bearing)
        if neg_risk:
            amounts = [amount, 0] if index_set == 1 else [0, amount]
            calldata = self.encode("redeemPositions(bytes32,uint256[])", ["bytes32", "uint256[]"], [cond, amounts])
        else:
            calldata = self.encode(
                "redeemPositions(address,bytes32,bytes32,uint256[])",
                ["address", "bytes32", "bytes32", "uint256[]"],
                [self.addresses["USDT"], bytes(32), cond, [index_set]],
            )
        tx = await self.send(target, calldata, on_sent=on_sent)
        rcpt = await self.wait(tx)
        return Redeemed(
            str(tx),
            self.redeem_payout(rcpt, target, neg_risk),
            self.receipt_fee(rcpt, getattr(tx, "gas_price", None)),
        )


class AutoRedeemer:
    """Crash-safe periodic redeemer for settled winning Predict.fun positions."""

    FIRST_UNSENT_BACKOFF_S = 60.0
    UNSENT_BACKOFF_S = 300.0
    SENT_FAIL_BACKOFF_S = 1800.0
    MAX_MARKETS_PER_PASS = 40
    POSITIONS_MAX_PAGES = 200  # huice 1.150.0 (RDM-POSITIONS-CUT): 10,000 rows cap since losing tokens are never burned

    def __init__(
        self,
        api: PredictApi,
        chain: BnbChainClient,
        ledger: Ledger,
        *,
        min_usd: float = 1.0,
        min_bnb_wei: int = 5 * 10 ** 14,
    ):
        self.api = api
        self.chain = chain
        self.ledger = ledger
        self.min_usd = max(0.0, float(min_usd))
        self.min_bnb_wei = max(0, int(min_bnb_wei))
        self._backoff_until: dict[str, float] = {}
        self._unsent_seen: set[str] = set()
        self._lock: tuple[Any, asyncio.Lock] | None = None

    def _get_lock(self) -> asyncio.Lock:
        loop = asyncio.get_running_loop()
        if self._lock is None or self._lock[0] is not loop:
            self._lock = (loop, asyncio.Lock())
        return self._lock[1]

    async def _settle_pending_sent(self, now_ms: int) -> dict[str, str]:
        still_pending: dict[str, str] = {}
        for rec in self.ledger.list_redeem_records("sent"):
            key = str(rec["redeem_key"])
            tx_hash = str(rec["tx_hash"] or "")
            if not tx_hash:
                self.ledger.delete_redeem_record(key)
                continue
            try:
                rcpt = await self.chain.receipt(tx_hash)
            except Exception as err:
                LOG.debug("[REDEEM] 查询待确认交易 %s 失败: %s", tx_hash[:12], err)
                still_pending[key] = tx_hash
                continue
            if rcpt is None:
                age_ms = now_ms - int(rec.get("updated_ms") or 0)
                if age_ms >= 600_000:
                    try:
                        seen_tx = await self.chain.rpc("eth_getTransactionByHash", [tx_hash])
                    except Exception:
                        seen_tx = True
                    if not seen_tx:
                        self.ledger.delete_redeem_record(key)
                        LOG.warning("[LIVE 自动领奖] 交易 %s 超10分钟未进内存池，清理待确认记录以便重试", tx_hash[:14])
                        continue
                still_pending[key] = tx_hash
                continue
            status_ok = int(str(rcpt.get("status") or "0x0"), 16) == 1
            fee = self.chain.receipt_fee(rcpt, rec.get("gas_price_wei"))
            if status_ok:
                target = self.chain.redeem_target(bool(rec["neg_risk"]), bool(rec["yield_bearing"]))
                payout = self.chain.redeem_payout(rcpt, target, bool(rec["neg_risk"]))
                self.ledger.save_redeem_record(
                    key, str(rec["market_id"]), int(rec["index_set"]), "redeemed",
                    tx_hash=tx_hash, amount_wei=str(rec["amount_wei"]),
                    payout_wei=str(payout) if payout is not None else "",
                    gas_fee_wei=str(fee) if fee is not None else "",
                    neg_risk=bool(rec["neg_risk"]), yield_bearing=bool(rec["yield_bearing"]),
                    title=str(rec["title"] or ""), now_ms=now_ms,
                )
                LOG.info(
                    "[LIVE 自动领奖补确认] %s | 到账=%s U | gas=%s BNB | tx=%s",
                    rec["title"] or key,
                    f"{from_wei(payout):.2f}" if payout is not None else "?",
                    bnb_text(fee), tx_hash[:14],
                )
            else:
                self.ledger.delete_redeem_record(key)
                self._backoff_until[key] = time.monotonic() + self.SENT_FAIL_BACKOFF_S
                LOG.warning("[LIVE 自动领奖回滚] %s tx=%s (gas=%s BNB)，30分钟后重试", rec["title"] or key, tx_hash[:14], bnb_text(fee))
        return still_pending

    async def run_pass(self, now_ms: int, *, dry_run: bool = False, force: bool = False) -> dict[str, Any]:
        async with self._get_lock():
            summary: dict[str, Any] = {
                "positions": 0, "redeemed": 0, "redeemed_usd": 0.0,
                "claimable": 0, "claimable_usd": 0.0, "lost": 0,
                "open": 0, "pending_tx": 0, "small": 0, "errors": 0,
                "low_gas": False, "bnb_wei": None,
            }
            pending_sent = {} if dry_run else await self._settle_pending_sent(now_ms)
            summary["pending_tx"] = len(self.ledger.list_redeem_records("sent")) if dry_run else len(pending_sent)

            bnb_wei: int | None = None
            try:
                bnb_wei = await self.chain.bnb_balance()
                summary["bnb_wei"] = bnb_wei
            except Exception as err:
                LOG.warning("[LIVE 领奖] 读取签名钱包 BNB 余额失败: %s", err)
            low_gas = (bnb_wei is not None and bnb_wei < self.min_bnb_wei)
            summary["low_gas"] = low_gas
            if low_gas and not dry_run:
                LOG.warning(
                    "[LIVE 领奖] 签名钱包 %s BNB 不足 (%s < %s BNB)，暂停发链上领奖交易",
                    self.chain.wallet.signer, bnb_text(bnb_wei), bnb_text(self.min_bnb_wei),
                )

            rows, complete = await self.api.get_positions(max_pages=self.POSITIONS_MAX_PAGES)
            summary["positions"] = len(rows)
            if not complete:
                LOG.warning("[LIVE 领奖] /positions 返回超过 %d 页被截断 (rows=%d)", self.POSITIONS_MAX_PAGES, len(rows))

            market_cache: dict[str, dict[str, Any] | None] = {}
            seen_keys: set[str] = set()
            held_pending = False
            rate_limited = False
            mono_now = time.monotonic()

            for row in rows:
                market_obj = row.get("market") if isinstance(row.get("market"), dict) else {}
                outcome_obj = row.get("outcome") if isinstance(row.get("outcome"), dict) else {}
                mid = str(market_obj.get("id") or row.get("marketId") or "").strip()
                try:
                    amount = int(str(row.get("amount") or "0"))
                except ValueError:
                    continue
                if not mid or amount <= 0:
                    continue
                try:
                    index_set = int(outcome_obj.get("indexSet") or 0)
                except (TypeError, ValueError):
                    continue
                if index_set <= 0:
                    continue

                key = f"{mid}:{index_set}"
                # Deduplicate cursor-shifted duplicate rows within the same pass (huice 1.150.0)
                if key in seen_keys:
                    continue
                seen_keys.add(key)
                title = str(market_obj.get("title") or market_obj.get("question") or mid)
                if key in pending_sent:
                    continue
                rec = self.ledger.get_redeem_record(key)
                if rec is not None and rec["status"] in ("redeemed", "lost", "sent"):
                    if rec["status"] == "lost":
                        summary["lost"] += 1
                    continue
                if not dry_run and not force and mono_now < self._backoff_until.get(key, 0.0):
                    continue

                if mid not in market_cache:
                    if rate_limited or len(market_cache) >= self.MAX_MARKETS_PER_PASS:
                        continue
                    try:
                        market_cache[mid] = await self.api.get_market(mid)
                    except ApiError as err:
                        market_cache[mid] = None
                        if err.status == 429 or err.retry_after > 0:
                            rate_limited = True
                    except Exception:
                        market_cache[mid] = None

                mraw = market_cache.get(mid)
                if not isinstance(mraw, dict):
                    continue
                is_settled, win_idx, is_split, win_name = winning_index_set(mraw)
                if not is_settled or (win_idx is None and not is_split):
                    summary["open"] += 1
                    continue

                won = is_split or (win_idx == index_set)
                if not won:
                    summary["lost"] += 1
                    if not dry_run:
                        self.ledger.save_redeem_record(
                            key, mid, index_set, "lost",
                            amount_wei=str(amount), title=title, now_ms=now_ms,
                        )
                    continue

                est_usd = from_wei(amount) * (0.5 if is_split else 1.0)
                if self.min_usd > 0 and est_usd < self.min_usd:
                    summary["small"] += 1
                    continue

                cond_id = str(mraw.get("conditionId") or "").strip()
                neg_risk = bool(mraw.get("isNegRisk"))
                yield_bearing = bool(mraw.get("isYieldBearing"))
                if not cond_id:
                    continue

                if dry_run or low_gas or bnb_wei is None or held_pending:
                    summary["claimable"] += 1
                    summary["claimable_usd"] += est_usd
                    continue

                if neg_risk:
                    tok = outcome_obj.get("onChainId") or outcome_obj.get("tokenId")
                    if tok:
                        with contextlib.suppress(Exception):
                            chain_bal = await self.chain.outcome_balance(tok, True, yield_bearing)
                            if chain_bal is not None:
                                if chain_bal <= 0:
                                    continue
                                amount = chain_bal

                async def _on_sent(
                    tx_hash: Sent, _k: str = key, _m: str = mid, _i: int = index_set,
                    _a: int = amount, _nr: bool = neg_risk, _yb: bool = yield_bearing, _t: str = title,
                ) -> None:
                    self.ledger.save_redeem_record(
                        _k, _m, _i, "sent",
                        tx_hash=str(tx_hash), amount_wei=str(_a),
                        gas_price_wei=getattr(tx_hash, "gas_price", None),
                        neg_risk=_nr, yield_bearing=_yb, title=_t, now_ms=now_ms,
                    )

                try:
                    res = await self.chain.redeem(cond_id, index_set, amount, neg_risk, yield_bearing, on_sent=_on_sent)
                    paid_u = from_wei(res.payout) if res.payout is not None else est_usd
                    self.ledger.save_redeem_record(
                        key, mid, index_set, "redeemed",
                        tx_hash=str(res), amount_wei=str(amount),
                        payout_wei=str(res.payout) if res.payout is not None else "",
                        gas_fee_wei=str(res.fee) if res.fee is not None else "",
                        neg_risk=neg_risk, yield_bearing=yield_bearing, title=title, now_ms=now_ms,
                    )
                    summary["redeemed"] += 1
                    summary["redeemed_usd"] += paid_u
                    LOG.info(
                        "[LIVE 自动领奖成功] %s (%s) | 到账=%.2f U | gas=%s BNB | tx=%s",
                        title, win_name or f"idx{index_set}", paid_u, bnb_text(res.fee), str(res)[:14],
                    )
                except TxNotSent as err:
                    self.ledger.delete_redeem_record(key)
                    if "insufficient funds" in str(err).lower():
                        low_gas = True
                        summary["low_gas"] = True
                        summary["claimable"] += 1
                        summary["claimable_usd"] += est_usd
                        LOG.warning("[LIVE 领奖] BNB 不足，本轮暂停: %s", err)
                        continue
                    wait_s = self.UNSENT_BACKOFF_S if key in self._unsent_seen else self.FIRST_UNSENT_BACKOFF_S
                    self._unsent_seen.add(key)
                    self._backoff_until[key] = time.monotonic() + wait_s
                    summary["errors"] += 1
                    LOG.info("[LIVE 领奖暂缓/%.0fs重试] %s: %s", wait_s, title, err)
                except TxReverted as err:
                    self.ledger.delete_redeem_record(key)
                    self._backoff_until[key] = time.monotonic() + self.SENT_FAIL_BACKOFF_S
                    summary["errors"] += 1
                    LOG.warning("[LIVE 领奖上链回滚] %s tx=%s gas=%s BNB", title, err.tx_hash[:14], bnb_text(err.fee))
                except TxPending as err:
                    held_pending = True
                    summary["pending_tx"] += 1
                    LOG.warning("[LIVE 领奖待确认，本轮停止继续发送] %s tx=%s", title, err.tx_hash[:14])
                except Exception as err:
                    self._backoff_until[key] = time.monotonic() + self.SENT_FAIL_BACKOFF_S
                    summary["errors"] += 1
                    LOG.warning("[LIVE 领奖异常] %s: %s", title, err)

            return summary

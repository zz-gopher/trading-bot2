"""Persistent SQLite WAL ledger + JSONL/CSV audit trail + $50 hard stop-loss lock.

Built specifically for 1:1 live-vs-shadow comparison (`v5_e_xex_adapt`) and bulletproof live risk accounting:
- Hot-path queries (`active_orders`, `slot_risk_usd`, `market_risk_state`, `cumulative_realized_pnl`,
  `unsettled_risk_usd`) are served in O(1) from synchronized in-memory caches.
- Tracks exact place/cancel RTT, `inflight_cancel`, 5s/30s markout in cents, `HARD`/`SOFT` fill flag,
  pre-trade & cancel feature JSON snapshots, and official Predict.fun settlements.
- Provides atomic `STOP_LOSS_LOCK.json` persistence so a -$50 hard stop-loss survives restarts.
"""
from __future__ import annotations

import contextlib
import csv
import datetime as dt
import json
import os
import sqlite3
import time
from pathlib import Path
from typing import Any

from config import BEIJING

ACTIVE_ORDER_STATUSES: frozenset[str] = frozenset({"prepared", "open", "cancelling", "unknown"})
TERMINAL_ORDER_STATUSES: frozenset[str] = frozenset({"filled", "final", "cancelled", "rejected", "not_found"})
# Keep cancelled live order notional reserved for 3.5s after cancel ACK to cover Predict's ~2s BNB settlement blind spot.
PENDING_CANCEL_RESERVE_MS: int = 3_500

FILL_CSV_HEADERS = [
    "fill_id", "fill_time_bjt", "mode", "strategy", "slug", "spec_key", "asset", "tf", "side",
    "shares", "price", "notional_u", "fee_u", "order_hash", "order_id", "source",
    "place_rtt_ms", "fill_book_mid", "slip_at_fill_c", "is_hard_fill",
    "markout_5s_c", "markout_30s_c", "markout_120s_c", "outcome", "realized_pnl_u",
]


def fmt_bjt(ms: int) -> str:
    return dt.datetime.fromtimestamp(ms / 1000, BEIJING).strftime("%Y-%m-%d %H:%M:%S")


def write_stop_loss_lock(lock_path: Path, payload: dict[str, Any]) -> None:
    lock_path.parent.mkdir(parents=True, exist_ok=True)
    tmp = lock_path.with_suffix(".json.tmp")
    tmp.write_text(json.dumps(payload, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    os.replace(tmp, lock_path)


def read_stop_loss_lock(lock_path: Path) -> dict[str, Any] | None:
    if not lock_path.exists():
        return None
    try:
        raw = json.loads(lock_path.read_text(encoding="utf-8"))
        return raw if isinstance(raw, dict) else {"locked": True}
    except Exception:
        return {"locked": True, "error": "lock file unreadable"}


def clear_stop_loss_lock(lock_path: Path) -> bool:
    if not lock_path.exists():
        return False
    lock_path.unlink(missing_ok=True)
    return True


class Ledger:
    def __init__(self, data_dir: Path, synchronous: str = "NORMAL"):
        self.data_dir = Path(data_dir)
        self.data_dir.mkdir(parents=True, exist_ok=True)
        self.db_path = self.data_dir / "ledger.sqlite3"
        self.fills_csv = self.data_dir / "fills.csv"
        self.fills_jsonl = self.data_dir / "fills.jsonl"
        self.orders_jsonl = self.data_dir / "orders.jsonl"
        self.markets_jsonl = self.data_dir / "markets.jsonl"

        sync_mode = synchronous.strip().upper()
        if sync_mode not in {"NORMAL", "FULL"}:
            sync_mode = "NORMAL"

        self.conn = sqlite3.connect(str(self.db_path), timeout=30.0)
        self.conn.row_factory = sqlite3.Row
        self.conn.execute("PRAGMA journal_mode=WAL")
        self.conn.execute(f"PRAGMA synchronous={sync_mode}")
        self.conn.execute("PRAGMA temp_store=MEMORY")
        self.conn.execute("PRAGMA cache_size=-16384")
        self.conn.execute("PRAGMA mmap_size=67108864")
        # High safety-net cap (~40MB); normal 15m quiet-tail windows run manual PASSIVE checkpoint off the hot path.
        self.conn.execute("PRAGMA wal_autocheckpoint=10000")

        self._batch_depth = 0
        self._dirty_tx = False
        self._dirty_logs = False
        self._log_handles: dict[Path, Any] = {}
        self._init_schema()
        self._ensure_csv_header()

        # O(1) in-memory caches synced atomically with SQLite
        self._active_orders: dict[str, dict[str, Any]] = {}
        # Live orders staged in memory before POST /orders flies (flushed to SQLite immediately after wire dispatch)
        self._pending_order_inserts: dict[str, dict[str, Any]] = {}
        # Bounded O(1) cache of recent non-active (terminal or cancelled_pending_check) order statuses
        # so cancel hot path never needs a SQLite SELECT
        self._non_active_statuses: dict[str, str] = {}
        # Recent live `cancelled_pending_check` orders still inside the ~3.5s BNB settlement blind window
        self._pending_cancel_reserve: dict[str, dict[str, Any]] = {}
        self._market_start_ms: dict[str, int] = {}
        self._market_end_ms: dict[str, int] = {}
        self._settled_slugs: set[str] = set()
        # (mode, slug) -> {"cost_u": float, "filled_up": float, "filled_dn": float, "filled_orders": set[str], "last_fill_ms": int}
        self._slug_fills: dict[tuple[str, str], dict[str, Any]] = {}
        # mode -> cumulative realized PnL since stop_loss_anchor_ms
        self._cum_realized_pnl: dict[str, float] = {}
        self._stop_loss_anchor_ms: int = 0
        self._load_caches()

    def _init_schema(self) -> None:
        self.conn.executescript("""
        CREATE TABLE IF NOT EXISTS markets (
            slug TEXT PRIMARY KEY,
            market_id TEXT,
            spec_key TEXT,
            asset TEXT,
            tf TEXT,
            start_ms INTEGER,
            end_ms INTEGER,
            line REAL,
            line_is_oracle INTEGER DEFAULT 0,
            settle_price REAL,
            local_outcome TEXT,
            official_outcome TEXT,
            final_outcome TEXT,
            settled_ms INTEGER,
            filled_up REAL DEFAULT 0,
            filled_dn REAL DEFAULT 0,
            cost_u REAL DEFAULT 0,
            payout_u REAL DEFAULT 0,
            pnl_u REAL DEFAULT 0,
            updated_ms INTEGER
        );

        CREATE TABLE IF NOT EXISTS orders (
            order_hash TEXT PRIMARY KEY,
            order_id TEXT,
            salt INTEGER,
            mode TEXT,
            strategy TEXT,
            slug TEXT,
            market_id TEXT,
            spec_key TEXT,
            asset TEXT,
            tf TEXT,
            start_ms INTEGER,
            side TEXT,
            price REAL,
            shares REAL,
            notional_u REAL,
            created_ms INTEGER,
            place_rtt_ms INTEGER,
            active_ms INTEGER,
            cancel_sent_ms INTEGER,
            cancel_http_sent_ms INTEGER,
            cancel_rtt_ms INTEGER,
            cancelled_ms INTEGER,
            cancel_ack_type TEXT,
            cancel_source TEXT,
            cancel_reason TEXT,
            inflight_cancel INTEGER DEFAULT 0,
            ws_match_recv_ms INTEGER,
            exchange_match_ms INTEGER,
            expiry_ms INTEGER,
            status TEXT,
            filled_shares REAL DEFAULT 0,
            avg_fill_price REAL,
            model_p_at_place REAL,
            edge_at_place_c REAL,
            placed_bid REAL,
            placed_ask REAL,
            ctx_place_json TEXT,
            ctx_cancel_json TEXT,
            error TEXT,
            final_checked_ms INTEGER,
            updated_ms INTEGER
        );

        CREATE TABLE IF NOT EXISTS fills (
            fill_id INTEGER PRIMARY KEY AUTOINCREMENT,
            order_hash TEXT,
            order_id TEXT,
            mode TEXT,
            strategy TEXT,
            slug TEXT,
            spec_key TEXT,
            asset TEXT,
            tf TEXT,
            side TEXT,
            fill_ms INTEGER,
            shares REAL,
            price REAL,
            notional_u REAL,
            fee_u REAL DEFAULT 0,
            source TEXT,
            place_rtt_ms INTEGER,
            fill_book_mid REAL,
            slip_at_fill_c REAL,
            is_hard_fill INTEGER DEFAULT 0,
            markout_5s_c REAL,
            markout_30s_c REAL,
            markout_120s_c REAL,
            markout_5s_spot_mid REAL,
            markout_5s_book_mid REAL,
            outcome TEXT,
            realized_pnl_u REAL,
            ctx_json TEXT,
            ctx_fill_json TEXT,
            match_ms INTEGER,
            ws_match_recv_ms INTEGER,
            exchange_match_ms INTEGER
        );

        CREATE TABLE IF NOT EXISTS redeems (
            redeem_key TEXT PRIMARY KEY,
            market_id TEXT,
            index_set INTEGER,
            status TEXT,
            tx_hash TEXT,
            amount_wei TEXT,
            gas_price_wei INTEGER,
            payout_wei TEXT,
            gas_fee_wei TEXT,
            neg_risk INTEGER DEFAULT 0,
            yield_bearing INTEGER DEFAULT 0,
            title TEXT,
            updated_ms INTEGER
        );

        CREATE TABLE IF NOT EXISTS meta (
            k TEXT PRIMARY KEY,
            v TEXT,
            updated_ms INTEGER
        );

        CREATE INDEX IF NOT EXISTS idx_orders_mode_status ON orders(mode, status);
        CREATE INDEX IF NOT EXISTS idx_orders_slug ON orders(slug);
        CREATE INDEX IF NOT EXISTS idx_fills_mode_slug ON fills(mode, slug);
        CREATE INDEX IF NOT EXISTS idx_fills_order_hash ON fills(order_hash);
        CREATE INDEX IF NOT EXISTS idx_markets_end ON markets(end_ms);
        """)
        # Backward-compatible schema migration for existing SQLite ledgers
        ord_cols = {str(r[1]) for r in self.conn.execute("PRAGMA table_info(orders)").fetchall()}
        for col_name, col_type in (
            ("cancel_http_sent_ms", "INTEGER"),
            ("cancel_ack_type", "TEXT"),
            ("ws_match_recv_ms", "INTEGER"),
            ("exchange_match_ms", "INTEGER"),
        ):
            if col_name not in ord_cols:
                self.conn.execute(f"ALTER TABLE orders ADD COLUMN {col_name} {col_type}")
        fill_cols = {str(r[1]) for r in self.conn.execute("PRAGMA table_info(fills)").fetchall()}
        for col_name, col_type in (
            ("markout_120s_c", "REAL"),
            ("markout_5s_spot_mid", "REAL"),
            ("markout_5s_book_mid", "REAL"),
            ("ctx_fill_json", "TEXT"),
            ("match_ms", "INTEGER"),
            ("ws_match_recv_ms", "INTEGER"),
            ("exchange_match_ms", "INTEGER"),
        ):
            if col_name not in fill_cols:
                self.conn.execute(f"ALTER TABLE fills ADD COLUMN {col_name} {col_type}")
        self.conn.commit()

    def _ensure_csv_header(self) -> None:
        if not self.fills_csv.exists() or self.fills_csv.stat().st_size == 0:
            with self.fills_csv.open("w", newline="", encoding="utf-8") as fh:
                csv.writer(fh).writerow(FILL_CSV_HEADERS)

    def _append_jsonl(self, path: Path, payload: dict[str, Any]) -> None:
        fh = self._log_handles.get(path)
        if fh is None:
            fh = path.open("a", encoding="utf-8")
            self._log_handles[path] = fh
        fh.write(json.dumps(payload, ensure_ascii=False, separators=(",", ":")) + "\n")
        self._dirty_logs = True

    def _flush_logs(self) -> None:
        if not self._dirty_logs:
            return
        self._dirty_logs = False
        for fh in self._log_handles.values():
            with contextlib.suppress(Exception):
                fh.flush()

    def _commit_if_needed(self) -> None:
        if self._batch_depth > 0:
            self._dirty_tx = True
            return
        self.conn.commit()
        self._flush_logs()

    @contextlib.contextmanager
    def batch(self) -> Any:
        self._batch_depth += 1
        try:
            yield
        except BaseException:
            self._batch_depth -= 1
            if self._batch_depth == 0:
                if self._dirty_tx:
                    with contextlib.suppress(Exception):
                        self.conn.rollback()
                    self._dirty_tx = False
                    self._load_caches()
                self._flush_logs()
            raise
        else:
            self._batch_depth -= 1
            if self._batch_depth == 0:
                if self._dirty_tx:
                    self.conn.commit()
                    self._dirty_tx = False
                self._flush_logs()

    def checkpoint_wal(self, *, min_wal_bytes: int = 262_144) -> tuple[int, int, int] | None:
        """Non-blocking PASSIVE WAL checkpoint intended for quiet-tail housekeeping off the hot path."""
        if self._batch_depth > 0:
            return None
        wal_path = Path(str(self.db_path) + "-wal")
        if min_wal_bytes > 0:
            try:
                if not wal_path.exists() or wal_path.stat().st_size < min_wal_bytes:
                    return None
            except OSError:
                return None
        row = self.conn.execute("PRAGMA wal_checkpoint(PASSIVE)").fetchone()
        if row is None:
            return None
        return (int(row[0]), int(row[1]), int(row[2]))

    def close(self) -> None:
        if self._pending_order_inserts:
            with contextlib.suppress(Exception):
                self.flush_pending_order_inserts()
        if self._dirty_tx:
            with contextlib.suppress(Exception):
                self.conn.commit()
            self._dirty_tx = False
        for fh in list(self._log_handles.values()):
            with contextlib.suppress(Exception):
                fh.flush()
                fh.close()
        self._log_handles.clear()
        with contextlib.suppress(Exception):
            self.conn.execute("PRAGMA wal_checkpoint(TRUNCATE)")
        self.conn.close()

    def _load_caches(self) -> None:
        self._active_orders.clear()
        self._pending_cancel_reserve.clear()
        self._market_start_ms.clear()
        self._market_end_ms.clear()
        self._settled_slugs.clear()
        self._slug_fills.clear()
        self._cum_realized_pnl.clear()

        row_a = self.conn.execute("SELECT v FROM meta WHERE k = 'stop_loss_anchor_ms'").fetchone()
        self._stop_loss_anchor_ms = int(row_a["v"]) if (row_a and row_a["v"]) else 0

        for r in self.conn.execute("SELECT slug, start_ms, end_ms, final_outcome FROM markets"):
            sl = str(r["slug"])
            self._market_start_ms[sl] = int(r["start_ms"] or 0)
            self._market_end_ms[sl] = int(r["end_ms"] or 0)
            if r["final_outcome"]:
                self._settled_slugs.add(sl)

        ph = ",".join("?" for _ in ACTIVE_ORDER_STATUSES)
        for r in self.conn.execute(f"SELECT * FROM orders WHERE status IN ({ph})", tuple(ACTIVE_ORDER_STATUSES)):
            d = dict(r)
            self._active_orders[str(d["order_hash"]).lower()] = d

        now_ms = int(time.time() * 1000)
        for r in self.conn.execute(
            "SELECT * FROM orders WHERE mode = 'live' AND status = 'cancelled_pending_check' "
            "AND cancelled_ms IS NOT NULL AND ? - cancelled_ms < ?",
            (now_ms, PENDING_CANCEL_RESERVE_MS),
        ):
            d = dict(r)
            self._pending_cancel_reserve[str(d["order_hash"]).lower()] = d

        for r in self.conn.execute(
            "SELECT mode, slug, side, order_hash, shares, notional_u, fill_ms, outcome, realized_pnl_u FROM fills"
        ):
            m = str(r["mode"] or "paper")
            sl = str(r["slug"])
            st = self._slug_fills.setdefault(
                (m, sl),
                {"cost_u": 0.0, "filled_up": 0.0, "filled_dn": 0.0, "filled_orders": set(), "last_fill_ms": 0},
            )
            sh = float(r["shares"] or 0.0)
            notional = float(r["notional_u"] or 0.0)
            st["cost_u"] += notional
            if str(r["side"]) == "up":
                st["filled_up"] += sh
            else:
                st["filled_dn"] += sh
            if sh > 1e-6 and r["order_hash"]:
                st["filled_orders"].add(str(r["order_hash"]).lower())
            fms = int(r["fill_ms"] or 0)
            if fms > st["last_fill_ms"]:
                st["last_fill_ms"] = fms

        self._recompute_realized_pnl_cache()

    def _recompute_realized_pnl_cache(self) -> None:
        self._cum_realized_pnl.clear()
        for r in self.conn.execute(
            """
            SELECT f.mode, COALESCE(SUM(f.realized_pnl_u), 0.0) AS tot
            FROM fills f
            JOIN markets m ON m.slug = f.slug
            WHERE f.realized_pnl_u IS NOT NULL
              AND COALESCE(m.settled_ms, f.fill_ms) >= ?
            GROUP BY f.mode
            """,
            (self._stop_loss_anchor_ms,),
        ):
            self._cum_realized_pnl[str(r["mode"] or "paper")] = float(r["tot"] or 0.0)

    def reset_stop_loss_anchor(self, now_ms: int) -> None:
        self._stop_loss_anchor_ms = int(now_ms)
        self.conn.execute(
            "INSERT INTO meta (k, v, updated_ms) VALUES ('stop_loss_anchor_ms', ?, ?) "
            "ON CONFLICT(k) DO UPDATE SET v=excluded.v, updated_ms=excluded.updated_ms",
            (str(self._stop_loss_anchor_ms), now_ms),
        )
        self._commit_if_needed()
        self._recompute_realized_pnl_cache()

    def upsert_market(
        self,
        slug: str,
        market_id: str,
        spec_key: str,
        asset: str,
        tf: str,
        start_ms: int,
        end_ms: int,
        line: float | None,
        line_is_oracle: bool,
        now_ms: int,
    ) -> None:
        self._market_start_ms[slug] = int(start_ms)
        self._market_end_ms[slug] = int(end_ms)
        self.conn.execute(
            """
            INSERT INTO markets (
                slug, market_id, spec_key, asset, tf, start_ms, end_ms, line, line_is_oracle, updated_ms
            ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
            ON CONFLICT(slug) DO UPDATE SET
                market_id = CASE WHEN excluded.market_id != '' THEN excluded.market_id ELSE markets.market_id END,
                line = CASE WHEN excluded.line IS NOT NULL THEN excluded.line ELSE markets.line END,
                line_is_oracle = CASE WHEN excluded.line IS NOT NULL THEN excluded.line_is_oracle ELSE markets.line_is_oracle END,
                updated_ms = excluded.updated_ms
            """,
            (slug, market_id, spec_key, asset, tf, start_ms, end_ms, line, int(bool(line_is_oracle)), now_ms),
        )
        self._commit_if_needed()

    def _insert_prepared_order_row(self, row: dict[str, Any]) -> None:
        self.conn.execute(
            """
            INSERT OR IGNORE INTO orders (
                order_hash, order_id, salt, mode, strategy, slug, market_id, spec_key, asset, tf, start_ms,
                side, price, shares, notional_u, created_ms, expiry_ms, status, filled_shares,
                model_p_at_place, edge_at_place_c, placed_bid, placed_ask, ctx_place_json, error, updated_ms
            ) VALUES (?, '', ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, 'prepared', 0, ?, ?, ?, ?, ?, '', ?)
            """,
            (
                row["order_hash"], int(row["salt"]), row["mode"], row["strategy"], row["slug"],
                row["market_id"], row["spec_key"], row["asset"], row["tf"], int(row["start_ms"]),
                row["side"], float(row["price"]), float(row["shares"]), float(row["notional_u"]),
                int(row["created_ms"]), int(row["expiry_ms"]), float(row["model_p_at_place"]),
                float(row["edge_at_place_c"]), float(row["placed_bid"]), float(row["placed_ask"]),
                row["ctx_place_json"], int(row["created_ms"]),
            ),
        )
        self._append_jsonl(
            self.orders_jsonl,
            {
                "event": "prepared", "ts_ms": int(row["created_ms"]), "mode": row["mode"], "strategy": row["strategy"],
                "order_hash": row["order_hash"], "slug": row["slug"], "spec_key": row["spec_key"], "side": row["side"],
                "price": float(row["price"]), "shares": float(row["shares"]),
                "notional_u": round(float(row["notional_u"]), 4), "edge_c": round(float(row["edge_at_place_c"]), 2),
            },
        )

    def flush_pending_order_inserts(self, order_hashes: list[str] | None = None) -> int:
        """Persist memory-staged prepared orders to SQLite AFTER HTTP submission is already flying on the wire."""
        if not self._pending_order_inserts:
            return 0
        targets = (
            [oh.lower() for oh in order_hashes]
            if order_hashes is not None
            else list(self._pending_order_inserts.keys())
        )
        to_write: list[dict[str, Any]] = []
        for oh in targets:
            row = self._pending_order_inserts.get(oh)
            if row is not None:
                to_write.append(row)
        if not to_write:
            return 0
        with self.batch():
            for row in to_write:
                self._insert_prepared_order_row(row)
            self._dirty_tx = True
        for row in to_write:
            self._pending_order_inserts.pop(row["order_hash"], None)
        return len(to_write)

    def record_order_prepared(
        self,
        *,
        order_hash: str,
        salt: int,
        mode: str,
        strategy: str,
        slug: str,
        market_id: str,
        spec_key: str,
        asset: str,
        tf: str,
        start_ms: int,
        side: str,
        price: float,
        shares: float,
        notional_u: float,
        created_ms: int,
        expiry_ms: int,
        model_p_at_place: float,
        edge_at_place_c: float,
        placed_bid: float,
        placed_ask: float,
        ctx_place_json: str,
        defer_db: bool = False,
    ) -> dict[str, Any]:
        oh = order_hash.lower()
        row = {
            "order_hash": oh,
            "order_id": "",
            "salt": int(salt),
            "mode": mode,
            "strategy": strategy,
            "slug": slug,
            "market_id": market_id,
            "spec_key": spec_key,
            "asset": asset,
            "tf": tf,
            "start_ms": int(start_ms),
            "side": side,
            "price": float(price),
            "shares": float(shares),
            "notional_u": float(notional_u),
            "created_ms": int(created_ms),
            "place_rtt_ms": None,
            "active_ms": None,
            "cancel_sent_ms": None,
            "cancel_http_sent_ms": None,
            "cancel_rtt_ms": None,
            "cancelled_ms": None,
            "cancel_ack_type": None,
            "cancel_source": None,
            "cancel_reason": None,
            "inflight_cancel": 0,
            "ws_match_recv_ms": None,
            "exchange_match_ms": None,
            "expiry_ms": int(expiry_ms),
            "status": "prepared",
            "filled_shares": 0.0,
            "avg_fill_price": None,
            "model_p_at_place": float(model_p_at_place),
            "edge_at_place_c": float(edge_at_place_c),
            "placed_bid": float(placed_bid),
            "placed_ask": float(placed_ask),
            "ctx_place_json": ctx_place_json,
            "ctx_cancel_json": None,
            "error": "",
            "final_checked_ms": None,
            "updated_ms": int(created_ms),
        }
        self._active_orders[oh] = row
        if defer_db:
            self._pending_order_inserts[oh] = dict(row)
            return row
        self._insert_prepared_order_row(row)
        self._commit_if_needed()
        return row

    def update_order(
        self,
        order_hash: str,
        *,
        order_id: str | None = None,
        status: str | None = None,
        place_rtt_ms: int | None = None,
        active_ms: int | None = None,
        cancel_sent_ms: int | None = None,
        cancel_http_sent_ms: int | None = None,
        cancel_rtt_ms: int | None = None,
        cancelled_ms: int | None = None,
        cancel_ack_type: str | None = None,
        cancel_source: str | None = None,
        cancel_reason: str | None = None,
        inflight_cancel: int | None = None,
        ws_match_recv_ms: int | None = None,
        exchange_match_ms: int | None = None,
        filled_shares: float | None = None,
        avg_fill_price: float | None = None,
        ctx_cancel_json: str | None = None,
        error: str | None = None,
        final_checked_ms: int | None = None,
        event: str = "",
        now_ms: int | None = None,
        reserve_pending_cancel: bool = True,
    ) -> None:
        oh = order_hash.lower()
        pending_row = self._pending_order_inserts.pop(oh, None)
        if pending_row is not None:
            self._insert_prepared_order_row(pending_row)
        cur = self._active_orders.get(oh)
        existing_row: dict[str, Any] | None = cur
        if existing_row is None and (status is not None or filled_shares is not None):
            r_ex = self.conn.execute("SELECT * FROM orders WHERE order_hash = ?", (oh,)).fetchone()
            if r_ex is not None:
                existing_row = dict(r_ex)

        # Defense in depth: NEVER downgrade a terminal status (filled/final/cancelled/rejected/not_found)
        # back to a non-terminal status, and keep filled_shares monotonically non-decreasing.
        eff_status = status
        if existing_row is not None:
            cur_st = str(existing_row.get("status") or "")
            if cur_st in TERMINAL_ORDER_STATUSES and eff_status is not None and eff_status not in TERMINAL_ORDER_STATUSES:
                eff_status = None
            if filled_shares is not None:
                prev_fl = float(existing_row.get("filled_shares") or 0.0)
                if filled_shares < prev_fl:
                    filled_shares = prev_fl

        updates: dict[str, Any] = {}
        for k, v in (
            ("order_id", order_id),
            ("status", eff_status),
            ("place_rtt_ms", place_rtt_ms),
            ("active_ms", active_ms),
            ("cancel_sent_ms", cancel_sent_ms),
            ("cancel_http_sent_ms", cancel_http_sent_ms),
            ("cancel_rtt_ms", cancel_rtt_ms),
            ("cancelled_ms", cancelled_ms),
            ("cancel_ack_type", cancel_ack_type),
            ("cancel_source", cancel_source),
            ("cancel_reason", cancel_reason),
            ("inflight_cancel", inflight_cancel),
            ("ws_match_recv_ms", ws_match_recv_ms),
            ("exchange_match_ms", exchange_match_ms),
            ("filled_shares", filled_shares),
            ("avg_fill_price", avg_fill_price),
            ("ctx_cancel_json", ctx_cancel_json),
            ("error", error),
            ("final_checked_ms", final_checked_ms),
        ):
            if v is not None:
                updates[k] = v
        if now_ms is not None:
            updates["updated_ms"] = int(now_ms)
        if not updates:
            if pending_row is not None:
                self._commit_if_needed()
            return
        cols = ", ".join(f"{k} = ?" for k in updates)
        self.conn.execute(f"UPDATE orders SET {cols} WHERE order_hash = ?", (*updates.values(), oh))

        if cur is not None:
            cur.update(updates)
            if cur["status"] not in ACTIVE_ORDER_STATUSES:
                self._active_orders.pop(oh, None)
                if cur["mode"] == "live" and cur["status"] == "cancelled_pending_check" and reserve_pending_cancel:
                    self._pending_cancel_reserve[oh] = dict(cur)
                else:
                    self._pending_cancel_reserve.pop(oh, None)
            else:
                self._pending_cancel_reserve.pop(oh, None)
        elif eff_status in ACTIVE_ORDER_STATUSES:
            r = self.conn.execute("SELECT * FROM orders WHERE order_hash = ?", (oh,)).fetchone()
            if r is not None:
                self._active_orders[oh] = dict(r)
            self._pending_cancel_reserve.pop(oh, None)
        elif eff_status == "cancelled_pending_check":
            if reserve_pending_cancel:
                r = self.conn.execute("SELECT * FROM orders WHERE order_hash = ?", (oh,)).fetchone()
                if r is not None and r["mode"] == "live":
                    self._pending_cancel_reserve[oh] = dict(r)
            else:
                self._pending_cancel_reserve.pop(oh, None)
        elif eff_status in TERMINAL_ORDER_STATUSES:
            self._pending_cancel_reserve.pop(oh, None)
        elif oh in self._pending_cancel_reserve:
            self._pending_cancel_reserve[oh].update(updates)

        if eff_status in ACTIVE_ORDER_STATUSES:
            self._non_active_statuses.pop(oh, None)
        elif eff_status in (TERMINAL_ORDER_STATUSES | {"cancelled_pending_check"}):
            if len(self._non_active_statuses) >= 512:
                self._non_active_statuses.pop(next(iter(self._non_active_statuses)))
            self._non_active_statuses[oh] = str(eff_status)

        if event:
            self._append_jsonl(
                self.orders_jsonl,
                {"event": event, "ts_ms": now_ms, "order_hash": oh, **updates},
            )
        self._commit_if_needed()

    def get_active_order_fast(self, order_hash: str) -> dict[str, Any] | None:
        return self._active_orders.get(order_hash.lower())

    def non_active_status_fast(self, order_hash: str) -> str | None:
        return self._non_active_statuses.get(order_hash.lower())

    def terminal_status_fast(self, order_hash: str) -> str | None:
        st = self._non_active_statuses.get(order_hash.lower())
        return st if st in TERMINAL_ORDER_STATUSES else None

    def get_order(self, order_hash: str) -> dict[str, Any] | None:
        oh = order_hash.lower()
        if oh in self._pending_order_inserts:
            return dict(self._active_orders.get(oh) or self._pending_order_inserts[oh])
        r = self.conn.execute("SELECT * FROM orders WHERE order_hash = ?", (oh,)).fetchone()
        return dict(r) if r is not None else None

    def active_orders(self, mode: str) -> list[dict[str, Any]]:
        return [o for o in self._active_orders.values() if o["mode"] == mode]

    def pending_late_check_orders(self, now_ms: int, late_fill_ms: int, *, recent_ms: int = 6_500) -> list[dict[str, Any]]:
        rows = self.conn.execute(
            """
            SELECT * FROM orders
            WHERE mode = 'live'
              AND status = 'cancelled_pending_check'
              AND final_checked_ms IS NULL
              AND (
                (cancelled_ms IS NOT NULL AND ? - cancelled_ms >= ?)
                OR (cancelled_ms IS NOT NULL AND ? - cancelled_ms <= ?)
              )
            ORDER BY cancelled_ms ASC
            """,
            (now_ms, late_fill_ms, now_ms, recent_ms),
        ).fetchall()
        return [dict(r) for r in rows]

    def record_fill(
        self,
        *,
        order_hash: str,
        order_id: str,
        mode: str,
        strategy: str,
        slug: str,
        spec_key: str,
        asset: str,
        tf: str,
        side: str,
        fill_ms: int,
        shares: float,
        price: float,
        source: str,
        place_rtt_ms: int | None,
        fill_book_mid: float | None,
        ctx_json: str,
        fee_u: float = 0.0,
        ctx_fill_json: str | None = None,
        match_ms: int | None = None,
        ws_match_recv_ms: int | None = None,
        exchange_match_ms: int | None = None,
    ) -> int:
        oh = order_hash.lower()
        pending_row = self._pending_order_inserts.pop(oh, None)
        if pending_row is not None:
            self._insert_prepared_order_row(pending_row)
        notional_u = round(float(shares) * float(price), 6)
        slip_c = round((fill_book_mid - price) * 100.0, 3) if fill_book_mid is not None else None
        is_hard = 1 if (slip_c is not None and slip_c <= -0.5) else 0
        cur = self.conn.execute(
            """
            INSERT INTO fills (
                order_hash, order_id, mode, strategy, slug, spec_key, asset, tf, side, fill_ms,
                shares, price, notional_u, fee_u, source, place_rtt_ms, fill_book_mid, slip_at_fill_c,
                is_hard_fill, ctx_json, ctx_fill_json, match_ms, ws_match_recv_ms, exchange_match_ms
            ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
            """,
            (
                oh, order_id, mode, strategy, slug, spec_key, asset, tf, side, int(fill_ms),
                float(shares), float(price), notional_u, float(fee_u), source, place_rtt_ms,
                fill_book_mid, slip_c, is_hard, ctx_json, ctx_fill_json,
                int(match_ms) if match_ms is not None else None,
                int(ws_match_recv_ms) if ws_match_recv_ms is not None else None,
                int(exchange_match_ms) if exchange_match_ms is not None else None,
            ),
        )
        fid = int(cur.lastrowid or 0)
        st = self._slug_fills.setdefault(
            (mode, slug),
            {"cost_u": 0.0, "filled_up": 0.0, "filled_dn": 0.0, "filled_orders": set(), "last_fill_ms": 0},
        )
        st["cost_u"] += notional_u
        if side == "up":
            st["filled_up"] += float(shares)
        else:
            st["filled_dn"] += float(shares)
        st["filled_orders"].add(oh)
        if fill_ms > st["last_fill_ms"]:
            st["last_fill_ms"] = int(fill_ms)

        self.conn.execute(
            """
            UPDATE markets SET
                filled_up = filled_up + ?,
                filled_dn = filled_dn + ?,
                cost_u = cost_u + ?,
                updated_ms = ?
            WHERE slug = ?
            """,
            (float(shares) if side == "up" else 0.0, float(shares) if side == "down" else 0.0, notional_u, fill_ms, slug),
        )

        # If market already settled (extremely late reconciliation), compute realized PnL immediately.
        mkt = self.conn.execute("SELECT final_outcome, settled_ms FROM markets WHERE slug = ?", (slug,)).fetchone()
        outcome = str(mkt["final_outcome"]) if (mkt and mkt["final_outcome"]) else None
        rpnl: float | None = None
        if outcome in ("up", "down", "tie"):
            payout = float(shares) * (0.5 if outcome == "tie" else (1.0 if outcome == side else 0.0))
            rpnl = round(payout - notional_u - float(fee_u), 6)
            self.conn.execute(
                "UPDATE fills SET outcome = ?, realized_pnl_u = ? WHERE fill_id = ?",
                (outcome, rpnl, fid),
            )
            self.conn.execute(
                "UPDATE markets SET payout_u = payout_u + ?, pnl_u = pnl_u + ?, updated_ms = ? WHERE slug = ?",
                (payout, rpnl, fill_ms, slug),
            )
            if int(mkt["settled_ms"] or fill_ms) >= self._stop_loss_anchor_ms:
                self._cum_realized_pnl[mode] = self._cum_realized_pnl.get(mode, 0.0) + rpnl

        self._append_jsonl(
            self.fills_jsonl,
            {
                "fill_id": fid, "ts_ms": fill_ms, "match_ms": match_ms,
                "ws_match_recv_ms": ws_match_recv_ms, "exchange_match_ms": exchange_match_ms,
                "mode": mode, "strategy": strategy,
                "order_hash": oh, "order_id": order_id, "slug": slug, "spec_key": spec_key,
                "side": side, "shares": shares, "price": price, "notional_u": round(notional_u, 4),
                "source": source, "slip_c": slip_c, "is_hard": bool(is_hard),
            },
        )
        with self.fills_csv.open("a", newline="", encoding="utf-8") as fh:
            csv.writer(fh).writerow([
                fid, fmt_bjt(fill_ms), mode, strategy, slug, spec_key, asset, tf, side,
                f"{shares:.4f}", f"{price:.4f}", f"{notional_u:.4f}", f"{fee_u:.4f}",
                oh, order_id, source,
                "" if place_rtt_ms is None else place_rtt_ms,
                "" if fill_book_mid is None else f"{fill_book_mid:.4f}",
                "" if slip_c is None else f"{slip_c:.3f}",
                is_hard, "", "", "", outcome or "", "" if rpnl is None else f"{rpnl:.4f}",
            ])
        self._commit_if_needed()
        return fid

    def fills_needing_markout(self, now_ms: int, mode: str, slugs: list[str]) -> list[dict[str, Any]]:
        if not slugs:
            return []
        ph = ",".join("?" for _ in slugs)
        rows = self.conn.execute(
            f"""
            SELECT fill_id, slug, spec_key, side, fill_ms, match_ms, price, markout_5s_c, markout_30s_c, markout_120s_c
            FROM fills
            WHERE mode = ?
              AND slug IN ({ph})
              AND (markout_5s_c IS NULL OR markout_30s_c IS NULL OR markout_120s_c IS NULL)
              AND ? - COALESCE(match_ms, fill_ms) >= 5000
            """,
            (mode, *slugs, now_ms),
        ).fetchall()
        return [dict(r) for r in rows]

    def update_markout(
        self,
        fill_id: int,
        horizon_s: int,
        mo_c: float,
        *,
        spot_mid: float | None = None,
        book_mid: float | None = None,
    ) -> None:
        if horizon_s == 5:
            if spot_mid is not None or book_mid is not None:
                self.conn.execute(
                    "UPDATE fills SET markout_5s_c = ?, markout_5s_spot_mid = COALESCE(?, markout_5s_spot_mid), "
                    "markout_5s_book_mid = COALESCE(?, markout_5s_book_mid) WHERE fill_id = ?",
                    (
                        round(float(mo_c), 3),
                        round(float(spot_mid), 6) if spot_mid is not None else None,
                        round(float(book_mid), 4) if book_mid is not None else None,
                        int(fill_id),
                    ),
                )
                self._commit_if_needed()
                return
            col = "markout_5s_c"
        elif horizon_s == 30:
            col = "markout_30s_c"
        elif horizon_s == 120:
            col = "markout_120s_c"
        else:
            raise ValueError(f"Unsupported markout horizon_s={horizon_s}")
        self.conn.execute(f"UPDATE fills SET {col} = ? WHERE fill_id = ?", (round(float(mo_c), 3), int(fill_id)))
        self._commit_if_needed()

    def unsettled_markets(self, now_ms: int) -> list[dict[str, Any]]:
        rows = self.conn.execute(
            """
            SELECT * FROM markets
            WHERE end_ms <= ?
              AND (official_outcome IS NULL OR official_outcome = '')
            ORDER BY end_ms ASC
            """,
            (now_ms,),
        ).fetchall()
        return [dict(r) for r in rows]

    def settle_market(
        self,
        slug: str,
        outcome: str,
        settle_price: float | None,
        *,
        official: bool,
        now_ms: int,
    ) -> dict[str, Any] | None:
        if outcome not in ("up", "down", "tie"):
            return None
        row = self.conn.execute("SELECT * FROM markets WHERE slug = ?", (slug,)).fetchone()
        if row is None:
            return None
        prev_final = row["final_outcome"]
        if official:
            self.conn.execute(
                "UPDATE markets SET official_outcome = ?, final_outcome = ?, settle_price = COALESCE(?, settle_price), "
                "settled_ms = COALESCE(settled_ms, ?), updated_ms = ? WHERE slug = ?",
                (outcome, outcome, settle_price, now_ms, now_ms, slug),
            )
        else:
            if row["official_outcome"]:
                return None
            self.conn.execute(
                "UPDATE markets SET local_outcome = ?, final_outcome = COALESCE(official_outcome, ?), "
                "settle_price = COALESCE(?, settle_price), settled_ms = COALESCE(settled_ms, ?), updated_ms = ? WHERE slug = ?",
                (outcome, outcome, settle_price, now_ms, now_ms, slug),
            )

        fills = self.conn.execute(
            "SELECT fill_id, mode, side, shares, notional_u, fee_u FROM fills WHERE slug = ?", (slug,)
        ).fetchall()
        tot_cost = tot_pay = tot_pnl = 0.0
        for fl in fills:
            sh = float(fl["shares"] or 0.0)
            cost = float(fl["notional_u"] or 0.0)
            fee = float(fl["fee_u"] or 0.0)
            pay = sh * (0.5 if outcome == "tie" else (1.0 if outcome == str(fl["side"]) else 0.0))
            pnl = round(pay - cost - fee, 6)
            tot_cost += cost
            tot_pay += pay
            tot_pnl += pnl
            self.conn.execute(
                "UPDATE fills SET outcome = ?, realized_pnl_u = ? WHERE fill_id = ?",
                (outcome, pnl, int(fl["fill_id"])),
            )

        self.conn.execute(
            "UPDATE markets SET cost_u = ?, payout_u = ?, pnl_u = ?, updated_ms = ? WHERE slug = ?",
            (round(tot_cost, 6), round(tot_pay, 6), round(tot_pnl, 6), now_ms, slug),
        )
        self._settled_slugs.add(slug)
        self._recompute_realized_pnl_cache()
        if prev_final != outcome or official:
            self._append_jsonl(
                self.markets_jsonl,
                {
                    "event": "settled_official" if official else "settled_local",
                    "ts_ms": now_ms, "slug": slug, "spec_key": row["spec_key"],
                    "outcome": outcome, "cost_u": round(tot_cost, 4),
                    "payout_u": round(tot_pay, 4), "pnl_u": round(tot_pnl, 4),
                },
            )
        self._commit_if_needed()
        return {
            "slug": slug,
            "outcome": outcome,
            "cost_u": tot_cost,
            "payout_u": tot_pay,
            "pnl_u": tot_pnl,
            "n_fills": len(fills),
        }

    # --- O(1) Risk Accounting Queries ---
    def _remaining_order_notional(self, o: dict[str, Any]) -> float:
        sh = float(o.get("shares") or 0.0)
        fl = float(o.get("filled_shares") or 0.0)
        rem = max(0.0, sh - fl)
        return rem * float(o.get("price") or 0.0)

    def _active_pending_cancel_reserves(self, mode: str, now_ms: int | None = None) -> list[dict[str, Any]]:
        if mode != "live" or not self._pending_cancel_reserve:
            return []
        t_ms = int(time.time() * 1000) if now_ms is None else int(now_ms)
        live_res: list[dict[str, Any]] = []
        expired: list[str] = []
        for oh, o in self._pending_cancel_reserve.items():
            if oh in self._active_orders or o.get("status") != "cancelled_pending_check":
                expired.append(oh)
                continue
            c_ms = int(o.get("cancelled_ms") or o.get("updated_ms") or 0)
            if c_ms > 0 and (t_ms - c_ms) >= PENDING_CANCEL_RESERVE_MS:
                expired.append(oh)
                continue
            if o.get("mode") == mode:
                live_res.append(o)
        for oh in expired:
            self._pending_cancel_reserve.pop(oh, None)
        return live_res

    def market_fill_count(self, slug: str, mode: str) -> int:
        st = self._slug_fills.get((mode, slug))
        return len(st["filled_orders"]) if st else 0

    def market_last_fill_ms(self, slug: str, mode: str) -> int:
        st = self._slug_fills.get((mode, slug))
        return int(st["last_fill_ms"]) if st else 0

    def market_risk_usd(self, slug: str, mode: str, now_ms: int | None = None) -> float:
        st = self._slug_fills.get((mode, slug))
        filled_cost = float(st["cost_u"]) if st else 0.0
        resting_u = sum(
            self._remaining_order_notional(o)
            for o in self._active_orders.values()
            if o["mode"] == mode and o["slug"] == slug
        )
        reserve_u = sum(
            self._remaining_order_notional(o)
            for o in self._active_pending_cancel_reserves(mode, now_ms)
            if o["slug"] == slug
        )
        return filled_cost + resting_u + reserve_u

    def slot_risk_usd(self, start_ms: int, mode: str, now_ms: int | None = None) -> float:
        """Total worst-case loss (filled cost + active/unknown/blind-window notional) across ALL markets in same 15m slot."""
        s_ms = int(start_ms)
        total = 0.0
        for (m, slug), st in self._slug_fills.items():
            if m == mode and self._market_start_ms.get(slug) == s_ms:
                total += float(st["cost_u"])
        for o in self._active_orders.values():
            if o["mode"] == mode and int(o.get("start_ms") or self._market_start_ms.get(o["slug"], 0)) == s_ms:
                total += self._remaining_order_notional(o)
        for o in self._active_pending_cancel_reserves(mode, now_ms):
            if int(o.get("start_ms") or self._market_start_ms.get(o["slug"], 0)) == s_ms:
                total += self._remaining_order_notional(o)
        return total

    def unsettled_risk_usd(self, mode: str, now_ms: int | None = None) -> float:
        """Total unsettled filled cost + active/unknown/blind-window notional across all open markets."""
        total = 0.0
        for (m, slug), st in self._slug_fills.items():
            if m == mode and slug not in self._settled_slugs:
                total += float(st["cost_u"])
        for o in self._active_orders.values():
            if o["mode"] == mode:
                total += self._remaining_order_notional(o)
        for o in self._active_pending_cancel_reserves(mode, now_ms):
            total += self._remaining_order_notional(o)
        return total

    def cumulative_realized_pnl(self, mode: str) -> float:
        return float(self._cum_realized_pnl.get(mode, 0.0))

    # --- AutoRedeemer Persistence ---
    def get_redeem_record(self, redeem_key: str) -> dict[str, Any] | None:
        r = self.conn.execute("SELECT * FROM redeems WHERE redeem_key = ?", (redeem_key,)).fetchone()
        return dict(r) if r is not None else None

    def list_redeem_records(self, status: str) -> list[dict[str, Any]]:
        rows = self.conn.execute("SELECT * FROM redeems WHERE status = ?", (status,)).fetchall()
        return [dict(r) for r in rows]

    def save_redeem_record(
        self,
        redeem_key: str,
        market_id: str,
        index_set: int,
        status: str,
        *,
        tx_hash: str = "",
        amount_wei: str = "",
        gas_price_wei: int | None = None,
        payout_wei: str = "",
        gas_fee_wei: str = "",
        neg_risk: bool = False,
        yield_bearing: bool = False,
        title: str = "",
        now_ms: int = 0,
    ) -> None:
        self.conn.execute(
            """
            INSERT INTO redeems (
                redeem_key, market_id, index_set, status, tx_hash, amount_wei, gas_price_wei,
                payout_wei, gas_fee_wei, neg_risk, yield_bearing, title, updated_ms
            ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
            ON CONFLICT(redeem_key) DO UPDATE SET
                status = excluded.status,
                tx_hash = CASE WHEN excluded.tx_hash != '' THEN excluded.tx_hash ELSE redeems.tx_hash END,
                amount_wei = CASE WHEN excluded.amount_wei != '' THEN excluded.amount_wei ELSE redeems.amount_wei END,
                gas_price_wei = COALESCE(excluded.gas_price_wei, redeems.gas_price_wei),
                payout_wei = CASE WHEN excluded.payout_wei != '' THEN excluded.payout_wei ELSE redeems.payout_wei END,
                gas_fee_wei = CASE WHEN excluded.gas_fee_wei != '' THEN excluded.gas_fee_wei ELSE redeems.gas_fee_wei END,
                updated_ms = excluded.updated_ms
            """,
            (
                redeem_key, market_id, int(index_set), status, tx_hash, amount_wei, gas_price_wei,
                payout_wei, gas_fee_wei, int(bool(neg_risk)), int(bool(yield_bearing)), title, int(now_ms),
            ),
        )
        self._commit_if_needed()

    def delete_redeem_record(self, redeem_key: str) -> None:
        self.conn.execute("DELETE FROM redeems WHERE redeem_key = ?", (redeem_key,))
        self._commit_if_needed()

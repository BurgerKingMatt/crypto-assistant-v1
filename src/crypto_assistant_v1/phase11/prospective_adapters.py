"""Phase 11 Section 8: Isolated Prospective Paper Adapters & Immutable SHA-256 Paper Ledger.

Only activates external open-source challengers that genuinely achieved `HISTORICAL_VALIDATION_PASS`
and license compliance in `CRYPTO_PHASE11_STRATEGY_SELECTION.json`. Freezes exact parameters and
pinned upstream commit SHA prior to prospective execution, enforces SQLite append-only triggers
(`BEFORE UPDATE` / `BEFORE DELETE` ABORT) + full-column SHA-256 hash chaining (including
`upstream_commit` and `recorded_at_utc`), enforces fail-closed basket freshness, supports causal
settlement recording, and keeps isolated 10,000 USDT / 1x portfolios strictly separate from V1/Phase 10/10B.
"""

from __future__ import annotations

import hashlib
import json
import sqlite3
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from crypto_assistant_v1.config import AppConfig, format_beijing, load_config, utc_now_iso
from crypto_assistant_v1.safety import PROJECT_ROOT, assert_safety_contract, assert_workspace_path


class Phase11ProspectiveLedger:
    """Append-only SHA-256 hash-chained SQLite paper ledger with DB-level immutability triggers."""

    def __init__(self, phase11_dir: Path, read_only: bool = False) -> None:
        assert_safety_contract()
        self.phase11_dir = assert_workspace_path(phase11_dir)
        self.read_only = bool(read_only)
        self.db_path = self.phase11_dir / "phase11_paper_ledger.db"
        if not self.read_only:
            self.phase11_dir.mkdir(parents=True, exist_ok=True)
            self._init_db()

    def _connect(self) -> sqlite3.Connection:
        if self.read_only and self.db_path.exists():
            def _open_qo() -> sqlite3.Connection:
                c = sqlite3.connect(str(self.db_path), timeout=15.0)
                c.execute("PRAGMA query_only = ON;")
                return c

            for opener in (
                lambda: sqlite3.connect(f"file:{self.db_path}?mode=ro", uri=True, timeout=15.0),
                _open_qo,
                lambda: sqlite3.connect(f"file:{self.db_path}?mode=ro&immutable=1", uri=True, timeout=15.0),
            ):
                cand = None
                try:
                    cand = opener()
                    # Probe immediately because SQLite opens WAL mode=ro lazily and only fails on first read!
                    cand.execute("SELECT 1 FROM sqlite_master LIMIT 1").fetchone()
                    return cand
                except sqlite3.OperationalError:
                    if cand is not None:
                        cand.close()
            raise sqlite3.OperationalError(f"Unable to open {self.db_path} read-only")
        con = sqlite3.connect(str(self.db_path), timeout=15.0)
        con.execute("PRAGMA journal_mode=WAL;")
        con.execute("PRAGMA busy_timeout=15000;")
        return con

    def _init_db(self) -> None:
        con = self._connect()
        try:
            con.execute(
                """
                CREATE TABLE IF NOT EXISTS phase11_events (
                    seq_id INTEGER PRIMARY KEY AUTOINCREMENT,
                    event_id TEXT NOT NULL UNIQUE,
                    strategy_id TEXT NOT NULL,
                    upstream_commit TEXT NOT NULL,
                    event_type TEXT NOT NULL,
                    bar_close_utc TEXT NOT NULL,
                    recorded_at_utc TEXT NOT NULL,
                    recorded_at_beijing TEXT NOT NULL,
                    payload_json TEXT NOT NULL,
                    prev_hash TEXT NOT NULL,
                    record_hash TEXT NOT NULL
                )
                """
            )
            con.execute(
                "CREATE INDEX IF NOT EXISTS idx_p11_strat_bar ON phase11_events(strategy_id, bar_close_utc, event_type)"
            )
            # Enforce DB-level append-only immutability matching V1 / Phase 10 / Phase 10B ledgers!
            con.execute(
                """
                CREATE TRIGGER IF NOT EXISTS trg_phase11_events_no_update
                BEFORE UPDATE ON phase11_events
                BEGIN
                    SELECT RAISE(ABORT, 'phase11_events is append-only immutable');
                END;
                """
            )
            con.execute(
                """
                CREATE TRIGGER IF NOT EXISTS trg_phase11_events_no_delete
                BEFORE DELETE ON phase11_events
                BEGIN
                    SELECT RAISE(ABORT, 'phase11_events is append-only immutable');
                END;
                """
            )
            con.commit()
        finally:
            con.close()

    @staticmethod
    def _compute_hash(
        prev_hash: str,
        event_id: str,
        strategy_id: str,
        upstream_commit: str,
        event_type: str,
        bar_close_utc: str,
        recorded_at_utc: str,
        payload_json: str,
    ) -> str:
        raw = f"{prev_hash}|{event_id}|{strategy_id}|{upstream_commit}|{event_type}|{bar_close_utc}|{recorded_at_utc}|{payload_json}"
        return hashlib.sha256(raw.encode("utf-8")).hexdigest()

    def append_event(
        self,
        *,
        event_id: str,
        strategy_id: str,
        upstream_commit: str,
        event_type: str,
        bar_close_utc: str,
        payload: dict[str, Any],
    ) -> dict[str, Any]:
        if self.read_only:
            raise RuntimeError("Cannot append to read-only Phase11ProspectiveLedger")
        payload_json = json.dumps(payload, sort_keys=True, ensure_ascii=False)
        now_utc = utc_now_iso()
        now_bj = format_beijing(now_utc)

        con = self._connect()
        try:
            con.execute("BEGIN IMMEDIATE;")
            existing = con.execute("SELECT seq_id, record_hash FROM phase11_events WHERE event_id = ?", (event_id,)).fetchone()
            if existing:
                con.rollback()
                return {"status": "DUPLICATE_IGNORED", "seq_id": int(existing[0]), "record_hash": str(existing[1])}
            last = con.execute("SELECT record_hash FROM phase11_events ORDER BY seq_id DESC LIMIT 1").fetchone()
            prev_hash = str(last[0]) if last else "GENESIS_PHASE11"
            rec_hash = self._compute_hash(
                prev_hash, event_id, strategy_id, upstream_commit, event_type, bar_close_utc, now_utc, payload_json
            )
            cur = con.execute(
                """
                INSERT INTO phase11_events (
                    event_id, strategy_id, upstream_commit, event_type, bar_close_utc,
                    recorded_at_utc, recorded_at_beijing, payload_json, prev_hash, record_hash
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    event_id,
                    strategy_id,
                    upstream_commit,
                    event_type,
                    bar_close_utc,
                    now_utc,
                    now_bj,
                    payload_json,
                    prev_hash,
                    rec_hash,
                ),
            )
            seq_id = int(cur.lastrowid)
            con.commit()
            return {"status": "APPENDED", "seq_id": seq_id, "record_hash": rec_hash}
        finally:
            con.close()

    def record_prospective_settlement(
        self,
        *,
        trade_id: str,
        strategy_id: str,
        upstream_commit: str,
        bar_close_utc: str,
        entry_price: float,
        exit_price: float,
        notional_usdt: float,
        gross_pnl_usdt: float,
        fees_usdt: float,
        slippage_usdt: float,
        funding_pnl_usdt: float = 0.0,
        exit_reason: str = "signal_exit",
    ) -> dict[str, Any]:
        """Append an immutable causal settlement record for an isolated 10,000 USDT / 1x challenger trade."""
        net_pnl = float(gross_pnl_usdt - fees_usdt - slippage_usdt + funding_pnl_usdt)
        return self.append_event(
            event_id=f"{strategy_id}:SETTLEMENT:{trade_id}",
            strategy_id=strategy_id,
            upstream_commit=upstream_commit,
            event_type="PROSPECTIVE_TRADE_SETTLED",
            bar_close_utc=bar_close_utc,
            payload={
                "trade_id": trade_id,
                "entry_price": round(float(entry_price), 6),
                "exit_price": round(float(exit_price), 6),
                "notional_usdt": round(float(notional_usdt), 4),
                "gross_pnl_usdt": round(float(gross_pnl_usdt), 4),
                "fees_usdt": round(float(fees_usdt), 4),
                "slippage_usdt": round(float(slippage_usdt), 4),
                "funding_pnl_usdt": round(float(funding_pnl_usdt), 4),
                "net_pnl_usdt": round(net_pnl, 4),
                "exit_reason": exit_reason,
                "safety_mode": "PAPER_RESEARCH_ONLY",
            },
        )

    def verify_integrity(self) -> dict[str, Any]:
        if not self.db_path.is_file():
            return {"status": "PASS", "events_checked": 0, "immutability_triggers_verified": False, "note": "ledger_not_yet_initialized"}
        con = self._connect()
        try:
            triggers = {
                str(r[0])
                for r in con.execute("SELECT name FROM sqlite_master WHERE type='trigger' AND tbl_name='phase11_events'").fetchall()
            }
            triggers_ok = {"trg_phase11_events_no_update", "trg_phase11_events_no_delete"}.issubset(triggers)
            rows = con.execute(
                """
                SELECT seq_id, event_id, strategy_id, upstream_commit, event_type, bar_close_utc,
                       recorded_at_utc, payload_json, prev_hash, record_hash
                FROM phase11_events ORDER BY seq_id ASC
                """
            ).fetchall()
        finally:
            con.close()

        expected_prev = "GENESIS_PHASE11"
        for seq_id, ev_id, strat_id, up_commit, ev_type, bar_utc, rec_utc, payload_json, prev_h, rec_h in rows:
            if prev_h != expected_prev:
                return {"status": "FAIL", "failed_seq_id": int(seq_id), "reason": "prev_hash_mismatch"}
            calc = self._compute_hash(prev_h, ev_id, strat_id, up_commit, ev_type, bar_utc, rec_utc, payload_json)
            if calc != rec_h:
                return {"status": "FAIL", "failed_seq_id": int(seq_id), "reason": "record_hash_mismatch"}
            expected_prev = rec_h
        return {
            "status": "PASS" if triggers_ok else "FAIL",
            "events_checked": len(rows),
            "immutability_triggers_verified": triggers_ok,
            "tip_hash": expected_prev,
        }

    def list_events(self, strategy_id: str | None = None) -> list[dict[str, Any]]:
        if not self.db_path.is_file():
            return []
        con = self._connect()
        try:
            if strategy_id:
                rows = con.execute(
                    "SELECT seq_id, event_id, strategy_id, upstream_commit, event_type, bar_close_utc, recorded_at_utc, payload_json, record_hash FROM phase11_events WHERE strategy_id = ? ORDER BY seq_id ASC",
                    (strategy_id,),
                ).fetchall()
            else:
                rows = con.execute(
                    "SELECT seq_id, event_id, strategy_id, upstream_commit, event_type, bar_close_utc, recorded_at_utc, payload_json, record_hash FROM phase11_events ORDER BY seq_id ASC"
                ).fetchall()
        finally:
            con.close()
        out: list[dict[str, Any]] = []
        for r in rows:
            out.append(
                {
                    "seq_id": int(r[0]),
                    "event_id": str(r[1]),
                    "strategy_id": str(r[2]),
                    "upstream_commit": str(r[3]),
                    "event_type": str(r[4]),
                    "bar_close_utc": str(r[5]),
                    "recorded_at_utc": str(r[6]),
                    "payload": json.loads(r[7]),
                    "record_hash": str(r[8]),
                }
            )
        return out


# ---------------------------------------------------------------------------
# Deterministic Causal Live Signal Adapters (strictly 1x, fail-closed freshness)
# ---------------------------------------------------------------------------

def evaluate_quattro_4h_live_signal(
    df_4h: pd.DataFrame,
    df_1d: pd.DataFrame,
    params: dict[str, Any],
    now_utc: datetime | None = None,
) -> dict[str, Any]:
    """Compute strictly causal latest CONFIRMED CLOSED 4H Quattro Donchian signal (bar_close_utc <= now_utc)."""
    entry_len = int(params.get("entry_len", 20))
    exit_len = int(params.get("exit_len", 10))
    now_ts = pd.Timestamp(now_utc or datetime.now(timezone.utc))
    if now_ts.tzinfo is None:
        now_ts = now_ts.tz_localize("UTC")

    df = df_4h.copy()
    df["timestamp"] = pd.to_datetime(df["timestamp"], utc=True)
    df = df[(df["timestamp"] + pd.Timedelta(hours=4)) <= now_ts]
    df = df.sort_values("timestamp").drop_duplicates("timestamp").set_index("timestamp")
    dfd = df_1d.copy()
    dfd["timestamp"] = pd.to_datetime(dfd["timestamp"], utc=True)
    dfd = dfd[(dfd["timestamp"] + pd.Timedelta(days=1)) <= now_ts]
    dfd = dfd.sort_values("timestamp").drop_duplicates("timestamp").set_index("timestamp")
    dfd["ema200"] = dfd["close"].ewm(span=200, adjust=False).mean()
    d_avail = dfd[["ema200"]].copy()
    d_avail.index = d_avail.index + pd.Timedelta(days=1)
    df["d_ema200"] = d_avail.reindex(df.index, method="ffill")["ema200"]

    tr = pd.concat(
        [df["high"] - df["low"], (df["high"] - df["close"].shift(1)).abs(), (df["low"] - df["close"].shift(1)).abs()],
        axis=1,
    ).max(axis=1)
    df["atr14"] = tr.ewm(alpha=1.0 / 14.0, adjust=False).mean()
    df["dhigh"] = df["high"].rolling(entry_len).max().shift(1)
    df["dlow"] = df["low"].rolling(exit_len).min().shift(1)
    last = df.iloc[-1]
    bar_ts = df.index[-1]
    close_px = float(last["close"])
    dhigh = float(last["dhigh"])
    dlow = float(last["dlow"])
    atr14 = float(last["atr14"])
    d_ema200 = float(last["d_ema200"])
    regime_up = bool(np.isfinite(d_ema200) and close_px > d_ema200)

    if np.isfinite(dhigh) and close_px > dhigh and regime_up:
        action = "ENTRY_LONG_SIGNAL"
    elif np.isfinite(dlow) and close_px < dlow:
        action = "EXIT_FLAT_SIGNAL"
    else:
        action = "HOLD_OR_WAIT"
    return {
        "bar_close_utc": (bar_ts + pd.Timedelta(hours=4)).isoformat(),
        "bar_open_utc": bar_ts.isoformat(),
        "observed_close": round(close_px, 4),
        "donchian_high_20": round(dhigh, 4) if np.isfinite(dhigh) else None,
        "donchian_low_10": round(dlow, 4) if np.isfinite(dlow) else None,
        "daily_ema200_causal": round(d_ema200, 4) if np.isfinite(d_ema200) else None,
        "regime_up": regime_up,
        "atr14": round(atr14, 4) if np.isfinite(atr14) else None,
        "signal_action": action,
        "target_exposure_x": 1.0 if action == "ENTRY_LONG_SIGNAL" else 0.0,
    }


def evaluate_tradelab_tsmom_live_signal(
    asset_1d_frames: dict[str, pd.DataFrame],
    params: dict[str, Any],
    now_utc: datetime | None = None,
    one_way_rebalance_cost: float = 0.00145,
) -> dict[str, Any]:
    """Compute strictly causal confirmed closed-bar Trade-Lab TSMOM(28,60) + SMA(200) signal.

    Drifts & renormalizes constituent weights daily between month-start (`MS`) rebalances (matching
    backtest & upstream `trade_lab`) and FAILS CLOSED if any required constituent lacks a confirmed
    closed bar at the latest target date (preventing silent 7->3 basket shrinkage).
    """
    lookbacks = tuple(int(x) for x in params.get("lookbacks", (28, 60)))
    sma_period = int(params.get("sma_period", 200))
    required_assets = list(params.get("assets", sorted(asset_1d_frames.keys())))
    now_ts = pd.Timestamp(now_utc or datetime.now(timezone.utc))
    if now_ts.tzinfo is None:
        now_ts = now_ts.tz_localize("UTC")

    close_cols: dict[str, pd.Series] = {}
    for sym in required_assets:
        df = asset_1d_frames.get(sym, pd.DataFrame())
        if df.empty:
            continue
        t = df.copy()
        t["timestamp"] = pd.to_datetime(t["timestamp"], utc=True).dt.normalize()
        t = t[(t["timestamp"] + pd.Timedelta(days=1)) <= now_ts]
        t = t.sort_values("timestamp").drop_duplicates("timestamp").set_index("timestamp")
        if not t.empty:
            close_cols[sym] = t["close"].astype(float)

    if not close_cols:
        raise ValueError("FAIL_CLOSED_NO_CONFIRMED_CLOSED_BARS")

    prices = pd.DataFrame(close_cols).sort_index()
    latest_dt = prices.index[-1]
    # Fail-closed check: EVERY required constituent must have a finite price on latest_dt!
    missing_latest = [s for s in required_assets if (s not in prices.columns) or (not np.isfinite(prices.loc[latest_dt, s]))]
    if missing_latest:
        raise ValueError(f"FAIL_CLOSED_STALE_OR_MISSING_CONSTITUENTS at {latest_dt.date()}: {missing_latest}")

    dates = prices.index.to_list()
    syms = list(prices.columns)
    idx_vals = np.full(len(dates), np.nan, dtype=np.float64)
    val = 100.0
    weights: dict[str, float] = {}
    prev_active: set[str] = set()
    prev_ym: tuple[int, int] | None = None
    final_active: list[str] = []

    for i, dt in enumerate(dates):
        row = prices.iloc[i]
        active = {s for s in syms if np.isfinite(row[s]) and row[s] > 0}
        if i > 0 and weights:
            prev_row = prices.iloc[i - 1]
            grown: dict[str, float] = {}
            day_ret = 0.0
            for s, w in weights.items():
                p0, p1 = prev_row[s], row[s]
                if np.isfinite(p0) and p0 > 0 and np.isfinite(p1) and p1 > 0:
                    r_s = (p1 / p0) - 1.0
                    day_ret += w * r_s
                    grown[s] = max(0.0, w * (1.0 + r_s))
            val *= max(0.01, 1.0 + day_ret)
            tot_g = sum(grown.values())
            if tot_g > 1e-12:
                weights = {s: v / tot_g for s, v in grown.items() if v > 0.0}
        cur_ym = (dt.year, dt.month)
        if active and ((not weights) or (cur_ym != prev_ym) or (active != prev_active)):
            target_w = {s: 1.0 / len(active) for s in active}
            if weights:
                all_s = set(weights.keys()) | active
                turnover = 0.5 * sum(abs(target_w.get(s, 0.0) - weights.get(s, 0.0)) for s in all_s)
                val *= max(0.01, 1.0 - turnover * one_way_rebalance_cost * 2.0)
            weights = target_w
            prev_active = active
            prev_ym = cur_ym
        idx_vals[i] = val
        if i == len(dates) - 1:
            final_active = sorted(active)

    idx_close = pd.Series(idx_vals, index=prices.index)
    sma = idx_close.rolling(sma_period).mean()
    parts = [(idx_close.pct_change(L) > 0).astype(float) for L in lookbacks]
    raw_sig = sum(parts) / max(len(parts), 1)
    regime_open = bool(np.isfinite(sma.iloc[-1]) and idx_close.iloc[-1] > sma.iloc[-1])
    target = float(raw_sig.iloc[-1]) if regime_open else 0.0
    bar_ts = idx_close.index[-1]
    action = "TARGET_LONG_EXPOSURE" if target > 0 else "TARGET_CASH_FLAT"
    return {
        "bar_close_utc": (bar_ts + pd.Timedelta(days=1)).isoformat(),
        "bar_open_utc": bar_ts.isoformat(),
        "active_assets": final_active,
        "basket_index_close": round(float(idx_close.iloc[-1]), 4),
        "basket_sma200": round(float(sma.iloc[-1]), 4) if np.isfinite(sma.iloc[-1]) else None,
        "regime_open": regime_open,
        "lookback_votes": {str(L): float(p.iloc[-1]) for L, p in zip(lookbacks, parts)},
        "signal_action": action,
        "target_exposure_x": round(target, 4),
    }


def freeze_eligible_challengers(
    selection_report: dict[str, Any],
    cfg: AppConfig | None = None,
) -> dict[str, Any]:
    """Freeze parameters & pinned upstream commits ONLY for license-compliant HISTORICAL_VALIDATION_PASS strategies."""
    safety = assert_safety_contract()
    cfg = cfg or load_config()
    p11_dir = assert_workspace_path(cfg.artifacts_dir / "phase11")
    p11_dir.mkdir(parents=True, exist_ok=True)

    eligible: list[dict[str, Any]] = []
    for cand in selection_report.get("candidates", []):
        if cand.get("selection_status") != "HISTORICAL_VALIDATION_PASS":
            continue
        if not cand.get("license_integration_allowed", False):
            continue
        eligible.append(
            {
                "strategy_id": cand["strategy_id"],
                "adapter_type": cand["adapter_type"],
                "upstream_repo": cand["repo_id"],
                "upstream_commit": cand["pinned_commit_sha"],
                "license": cand["license_type"],
                "portfolio_type": cand["portfolio_type"],
                "isolated_capital_usdt": 10_000.0,
                "max_exposure_x": 1.0,
                "frozen_parameters": cand["frozen_parameters"],
                "frozen_at_utc": utc_now_iso(),
                "status": "PROSPECTIVE_OBSERVING_PAPER_ONLY",
                "prospective_started_at_utc": utc_now_iso(),
            }
        )

    manifest = {
        "phase": "PHASE_11_FROZEN_PROSPECTIVE_CHALLENGERS",
        "generated_at_utc": utc_now_iso(),
        "safety_contract": safety,
        "eligible_count": len(eligible),
        "capital_isolation_guarantee": "Each Phase 11 challenger receives its own isolated 10,000 USDT / 1x paper portfolio in phase11_paper_ledger.db; zero capital sharing or PnL mixing with V1, Phase 10, or Phase 10B.",
        "challengers": eligible,
    }
    manifest_json = json.dumps(manifest, indent=2, ensure_ascii=False)
    manifest["freeze_sha256"] = hashlib.sha256(manifest_json.encode("utf-8")).hexdigest()
    (p11_dir / "phase11_frozen_challengers.json").write_text(
        json.dumps(manifest, indent=2, ensure_ascii=False), encoding="utf-8"
    )
    return manifest


def run_phase11_prospective_paper_cycle(
    cfg: AppConfig | None = None,
    data_phase11_dir: Path | None = None,
) -> dict[str, Any]:
    """Run one idempotent causal prospective paper cycle for all frozen HISTORICAL_VALIDATION_PASS challengers."""
    safety = assert_safety_contract()
    cfg = cfg or load_config()
    p11_dir = assert_workspace_path(cfg.artifacts_dir / "phase11")
    frozen_path = p11_dir / "phase11_frozen_challengers.json"
    ledger = Phase11ProspectiveLedger(p11_dir, read_only=False)
    integ = ledger.verify_integrity()

    if not frozen_path.is_file():
        return {"status": "NO_FROZEN_CHALLENGERS", "ledger_integrity": integ, "challengers": [], "new_signals": []}

    frozen = json.loads(frozen_path.read_text(encoding="utf-8"))
    challengers = list(frozen.get("challengers", []))
    if not challengers:
        out = {
            "phase": "PHASE_11_PROSPECTIVE_PAPER_STATUS",
            "status": "NO_ELIGIBLE_CHALLENGERS_PASSING_PREREGISTERED_GATES",
            "updated_at_utc": utc_now_iso(),
            "updated_at_beijing": format_beijing(utc_now_iso()),
            "safety_contract": safety,
            "ledger_integrity": integ,
            "new_signals_frozen_this_cycle": 0,
            "new_signals": [],
            "challengers": [],
        }
        (p11_dir / "phase11_prospective_status.json").write_text(
            json.dumps(out, indent=2, ensure_ascii=False), encoding="utf-8"
        )
        return out

    data_root = data_phase11_dir or (PROJECT_ROOT / "data" / "phase11")
    core_ohlcv = cfg.data_dir / "core" / "ohlcv"

    def _load_best_okx(base: str, mkt: str, tf: str) -> pd.DataFrame:
        frames = []
        p1 = data_root / "okx" / f"{base}_{mkt}_{tf}.parquet"
        p2 = core_ohlcv / f"{base}_{mkt}_{tf}.parquet"
        for p in (p1, p2):
            if p.is_file():
                d = pd.read_parquet(p)
                if "timestamp" in d.columns and not d.empty:
                    d["timestamp"] = pd.to_datetime(d["timestamp"], utc=True)
                    frames.append(d[["timestamp", "open", "high", "low", "close", "volume"]])
        if not frames:
            return pd.DataFrame()
        return pd.concat(frames, ignore_index=True).drop_duplicates("timestamp").sort_values("timestamp").reset_index(drop=True)

    status_rows: list[dict[str, Any]] = []
    new_signals: list[dict[str, Any]] = []

    for ch in challengers:
        sid = str(ch["strategy_id"])
        atype = str(ch["adapter_type"])
        commit = str(ch["upstream_commit"])
        params = dict(ch.get("frozen_parameters") or {})
        sig: dict[str, Any] | None = None
        fail_closed_reason: str | None = None

        prior_evs = ledger.list_events(sid)
        prior_sigs = [e for e in prior_evs if e["event_type"] == "PROSPECTIVE_SIGNAL_FROZEN"]
        prev_action = str(prior_sigs[-1]["payload"].get("signal_action", "NONE")) if prior_sigs else "NONE"

        try:
            if atype == "quattro_donchian_4h":
                sym = str(params.get("symbol", "BTC"))
                df4 = _load_best_okx(sym, "swap", "4h")
                df1 = _load_best_okx(sym, "swap", "1d")
                if len(df4) >= 30 and len(df1) >= 210:
                    sig = evaluate_quattro_4h_live_signal(df4, df1, params)
            elif atype == "quattro_donchian_4h_multi":
                syms = list(params.get("symbols", ["BTC", "ETH", "SOL"]))
                per_sym: dict[str, Any] = {}
                latest_bar = None
                for sym in syms:
                    df4 = _load_best_okx(sym, "swap", "4h")
                    df1 = _load_best_okx(sym, "swap", "1d")
                    if len(df4) >= 30 and len(df1) >= 210:
                        s_one = evaluate_quattro_4h_live_signal(df4, df1, params)
                        per_sym[sym] = s_one
                        latest_bar = s_one["bar_close_utc"]
                if len(per_sym) == len(syms) and latest_bar is not None:
                    active_longs = [k for k, v in per_sym.items() if v["signal_action"] == "ENTRY_LONG_SIGNAL"]
                    sig = {
                        "bar_close_utc": latest_bar,
                        "per_symbol": per_sym,
                        "active_entry_symbols": active_longs,
                        "signal_action": "MULTI_ASSET_ENTRY_LONG" if active_longs else "HOLD_OR_WAIT",
                        "target_exposure_x": round(len(active_longs) / max(len(syms), 1), 4),
                    }
            elif atype == "tradelab_tsmom_1d":
                assets = list(params.get("assets", ["BTC", "ETH", "BNB", "SOL", "ADA", "XRP", "DOGE"]))
                frames = {}
                for a in assets:
                    d = _load_best_okx(a, "spot", "1d")
                    if d.empty:
                        bp = data_root / "binance" / f"{a}_spot_1d.parquet"
                        if bp.is_file():
                            d = pd.read_parquet(bp)
                            d["timestamp"] = pd.to_datetime(d["timestamp"], utc=True)
                    if not d.empty:
                        frames[a] = d
                sig = evaluate_tradelab_tsmom_live_signal(frames, params)
        except ValueError as exc:
            fail_closed_reason = str(exc)

        if sig is not None:
            ev_id = f"{sid}:SIGNAL:{sig['bar_close_utc']}"
            app = ledger.append_event(
                event_id=ev_id,
                strategy_id=sid,
                upstream_commit=commit,
                event_type="PROSPECTIVE_SIGNAL_FROZEN",
                bar_close_utc=sig["bar_close_utc"],
                payload={
                    **sig,
                    "isolated_capital_usdt": 10_000.0,
                    "max_exposure_x": 1.0,
                    "safety_mode": "PAPER_RESEARCH_ONLY",
                },
            )
            if app["status"] == "APPENDED":
                cur_act = str(sig.get("signal_action", ""))
                new_signals.append(
                    {
                        "strategy_id": sid,
                        "event_id": ev_id,
                        "previous_action": prev_action,
                        "state_changed": cur_act != prev_action,
                        "signal": sig,
                    }
                )

        evs = ledger.list_events(sid)
        sig_evs = [e for e in evs if e["event_type"] == "PROSPECTIVE_SIGNAL_FROZEN"]
        settle_evs = [e for e in evs if e["event_type"] == "PROSPECTIVE_TRADE_SETTLED"]
        net_pnl = sum(float(e["payload"].get("net_pnl_usdt", 0.0)) for e in settle_evs)
        status_rows.append(
            {
                "strategy_id": sid,
                "upstream_commit": commit,
                "portfolio_type": ch.get("portfolio_type"),
                "isolated_capital_usdt": 10_000.0,
                "max_exposure_x": 1.0,
                "frozen_signals": len(sig_evs),
                "settled_trades": len(settle_evs),
                "prospective_net_pnl_10k_usdt": round(net_pnl, 4),
                "latest_signal": sig_evs[-1]["payload"] if sig_evs else None,
                "fail_closed_reason": fail_closed_reason,
                "status": "FAIL_CLOSED_STALE_INPUTS" if fail_closed_reason else ("PROSPECTIVE_OBSERVING_INSUFFICIENT_SAMPLE" if len(settle_evs) < 30 else "PROSPECTIVE_OBSERVING"),
            }
        )

    integ = ledger.verify_integrity()
    out = {
        "phase": "PHASE_11_PROSPECTIVE_PAPER_STATUS",
        "status": "OK",
        "updated_at_utc": utc_now_iso(),
        "updated_at_beijing": format_beijing(utc_now_iso()),
        "safety_contract": safety,
        "ledger_integrity": integ,
        "new_signals_frozen_this_cycle": len(new_signals),
        "new_signals": new_signals,
        "challengers": status_rows,
    }
    (p11_dir / "phase11_prospective_status.json").write_text(
        json.dumps(out, indent=2, ensure_ascii=False), encoding="utf-8"
    )
    return out

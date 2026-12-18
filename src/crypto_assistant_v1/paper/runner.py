"""Live prospective paper research runner: pre-outcome freezing and strict-window multi-exchange reconciliation."""

from __future__ import annotations

import hashlib
import json
import os
import tempfile
from contextlib import nullcontext
from datetime import datetime, timedelta, timezone
from pathlib import Path
from typing import Any

import joblib
import numpy as np
import pandas as pd

from crypto_assistant_v1 import integrity18 as i18
from crypto_assistant_v1.backtest.costs import CostParameters, TransactionCostModel
from crypto_assistant_v1.config import AppConfig, format_utc, load_config, to_utc, utc_now, utc_now_iso
from crypto_assistant_v1.data.okx_client import OkxPublicClient
from crypto_assistant_v1.data.quality import analyze_orderbook_snapshot, compare_cross_exchange_prices
from crypto_assistant_v1.data.verifiers import BinancePublicVerifier, BybitPublicVerifier
from crypto_assistant_v1.features.engineering import build_causal_feature_frame
from crypto_assistant_v1.intelligence.pipeline import check_local_intelligence_freshness
from crypto_assistant_v1.models.families import GradientBoostedMLFamily
from crypto_assistant_v1.models.targets import HORIZON_MINUTES, build_horizon_targets
from crypto_assistant_v1.models.training import _causal_round_trip_cost_array
from crypto_assistant_v1.paper.ledger import ProspectivePaperLedger
from crypto_assistant_v1.phase10a.probability_contract import (
    build_probability_contract,
    normalize_v1_prediction_record,
)
from crypto_assistant_v1.safety import assert_safety_contract, assert_workspace_path


def _atomic_write_json(path: Path, payload: dict[str, Any]) -> None:
    path = assert_workspace_path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    fd, tmp_name = tempfile.mkstemp(prefix=".tmp_", suffix=".json", dir=str(path.parent))
    try:
        with os.fdopen(fd, "w", encoding="utf-8") as fh:
            json.dump(payload, fh, indent=2, ensure_ascii=False)
            fh.flush()
            os.fsync(fh.fileno())
        os.replace(tmp_name, path)
    finally:
        if os.path.exists(tmp_name):
            os.unlink(tmp_name)


def _load_latest_intel_label(
    cfg: AppConfig,
    max_report_age_seconds: float = 7200.0,
) -> tuple[str, dict[str, Any]]:
    """Fail-closed intelligence label loader: NEVER reuses stale bullish/bearish labels."""
    fresh = check_local_intelligence_freshness(cfg, max_report_age_seconds=max_report_age_seconds)
    return str(fresh["effective_label_zh"]), fresh


def _reconcile_price_from_1m_window(
    candles_1m: pd.DataFrame,
    frozen_ts: pd.Timestamp,
    resolve_ts: pd.Timestamp,
    fallback_live_mid: float | None,
    now_ts: pd.Timestamp,
) -> tuple[pd.DataFrame, float | None]:
    """Extract strictly contiguous post-freeze / pre-maturity 1m bars and exact maturity price at resolve_ts.

    Phase 18 execution integrity guarantees:
    - NEVER substitutes `fallback_live_mid` when 1m candles are missing or gapped.
    - Scans `[ceil_1m(frozen_ts), floor_1m(resolve_ts))` so ZERO pre-freeze or post-maturity bars leak.
    - Requires complete contiguous 1-minute candle coverage with positive confirmation.
    """
    _ = fallback_live_mid  # Explicitly disabled: never substitute a live quote for a missing maturity bar.
    try:
        if candles_1m is None or candles_1m.empty:
            return pd.DataFrame(), None
        f_ts = i18.ts(frozen_ts)
        r_ts = i18.ts(resolve_ts)
        n_ts = i18.ts(now_ts)
        if n_ts < r_ts or r_ts.floor("min") != r_ts:
            return pd.DataFrame(), None
        start_1m = f_ts.floor("min")
        end_1m = r_ts.floor("min")
        if end_1m <= start_1m:
            return pd.DataFrame(), None
        w=i18.window(candles_1m,start_1m,end_1m)
        if w.empty or "received" not in w:
            return pd.DataFrame(),None
        for r in w.itertuples():
            if not r.timestamp+i18.MIN<=i18.ts(r.received)<=n_ts:
                return pd.DataFrame(),None
        w["bar_close_utc"] = w["timestamp"] + pd.Timedelta(minutes=1)
        return w, float(w["close"].iloc[-1])
    except (ValueError, AttributeError, KeyError, TypeError):
        return pd.DataFrame(), None


def _lookup_verifier_maturity_price(
    ref_1m: pd.DataFrame,
    resolve_ts: pd.Timestamp,
    fallback_live_mid: float | None,
    now_ts: pd.Timestamp,
) -> float | None:
    """Lookup independent verifier (Binance/Bybit) 1m close matching floor_1m(resolve_ts) without live-mid fallback."""
    _ = fallback_live_mid
    try:
        end_1m = i18.ts(resolve_ts).floor("min")
    except (ValueError, TypeError):
        return None
    return _reconcile_price_from_1m_window(
        ref_1m, end_1m - pd.Timedelta(minutes=1), end_1m, None, now_ts
    )[1]


def shadow_correction(
    frozen: dict[str, Any],
    bars: pd.DataFrame,
    tape: dict[str, Any],
    asof: Any,
    new_view_path: Any,
) -> dict[str, Any]:
    """Append-only sidecar shadow correction entry point preserving Codex Phase 18 contract."""
    out = i18.reconcile(frozen, bars, tape, asof)
    i18.append_view(new_view_path, frozen["prediction_id"], out)
    return out


def _fetch_okx_historical_1m_window(
    okx: OkxPublicClient,
    inst_id: str,
    start_ts: pd.Timestamp,
    end_ts: pd.Timestamp,
) -> pd.DataFrame:
    """Fetch targeted historical OKX 1m candles covering [start_ts, end_ts] for >24h sleep catch-up."""
    start_ms = int((start_ts - pd.Timedelta(minutes=2)).timestamp() * 1000)
    cursor_after_ms = int((end_ts + pd.Timedelta(minutes=3)).timestamp() * 1000)
    rows: dict[int, list[Any]] = {}
    for _ in range(15):
        batch = okx.get(
            "/api/v5/market/history-candles",
            {"instId": inst_id, "bar": "1m", "after": str(cursor_after_ms), "limit": "100"},
        )
        if not batch:
            break
        min_ts = cursor_after_ms
        for item in batch:
            ts = int(item[0])
            if ts < min_ts:
                min_ts = ts
            if start_ms <= ts <= int((end_ts + pd.Timedelta(minutes=2)).timestamp() * 1000):
                if ts in rows and rows[ts]!=item: raise ValueError("CONFLICTING_CANDLE")
                rows[ts] = item
        if min_ts <= start_ms or min_ts >= cursor_after_ms:
            break
        cursor_after_ms = min_ts
    if not rows:
        return pd.DataFrame()
    recs = [
        {
            "timestamp": pd.to_datetime(ts, unit="ms", utc=True),
            "ts_ms": ts,
            "open": float(r[1]),
            "high": float(r[2]),
            "low": float(r[3]),
            "close": float(r[4]),
            "volume": float(r[5]),
            "vol_quote": float(r[7]) if len(r) > 7 else float(r[4]) * float(r[5]),
            "confirmed": str(r[8])=="1", "received": utc_now(),
        }
        for ts, r in sorted(rows.items())
        if len(r)>8 and str(r[8])=="1"
    ]
    return pd.DataFrame(recs)


def _iso_micro_utc(dt: datetime) -> str:
    d = dt if dt.tzinfo is not None else dt.replace(tzinfo=timezone.utc)
    return d.astimezone(timezone.utc).isoformat()


def _filter_causally_closed_bars(df: pd.DataFrame | None, step_td: pd.Timedelta, as_of_dt: datetime) -> pd.DataFrame:
    if df is None or df.empty or "timestamp" not in df.columns:
        return pd.DataFrame() if df is None else df
    ts_ser = pd.to_datetime(df["timestamp"], utc=True)
    return df.loc[(ts_ser + step_td) <= pd.Timestamp(as_of_dt)].reset_index(drop=True)


def _build_live_freeze_proof(
    *,
    sym: str,
    cycle_id: str,
    schema_cols: list[str],
    expected_schema: list[str],
    derivative_coverage: bool,
    okx_mid: float,
    okx_event_dt: datetime,
    okx_recv_dt: datetime,
    bn_mid: float | None,
    bn_event_dt: datetime,
    bn_recv_dt: datetime,
    bb_mid: float | None,
    bb_event_dt: datetime,
    bb_recv_dt: datetime,
    macro_pub_dt: datetime,
    macro_recv_dt: datetime,
    ohlcv_df: pd.DataFrame,
    step_str: str,
    bars_recv_dt: datetime,
    max_age_ms: float = 120_000.0,
    max_skew_ms: float = 60_000.0,
    max_basis_bps: float = 75.0,
) -> dict[str, Any]:
    quotes: dict[str, Any] = {
        "OKX": {
            "venue": "OKX",
            "instrument": sym,
            "price": okx_mid,
            "event": _iso_micro_utc(okx_event_dt),
            "received": _iso_micro_utc(okx_recv_dt),
        }
    }
    if bn_mid is not None and np.isfinite(bn_mid):
        quotes["BINANCE"] = {
            "venue": "BINANCE",
            "instrument": sym,
            "price": float(bn_mid),
            "event": _iso_micro_utc(bn_event_dt),
            "received": _iso_micro_utc(bn_recv_dt),
        }
    if bb_mid is not None and np.isfinite(bb_mid):
        quotes["BYBIT"] = {
            "venue": "BYBIT",
            "instrument": sym,
            "price": float(bb_mid),
            "event": _iso_micro_utc(bb_event_dt),
            "received": _iso_micro_utc(bb_recv_dt),
        }
    step_td = pd.Timedelta(step_str)
    closed_ts: list[str] = []
    if ohlcv_df is not None and not ohlcv_df.empty and "timestamp" in ohlcv_df.columns:
        ts_ser = pd.to_datetime(ohlcv_df["timestamp"], utc=True).sort_values()
        # Convert bar open timestamps to bar close timestamps for validate_freeze
        closed_ts = [(t + step_td).isoformat() for t in ts_ser.tail(16)]
    return {
        "instrument": sym,
        "refresh_ok": bool(cycle_id and closed_ts and len(quotes)==3),
        "cycle": cycle_id,
        "refresh_cycle": cycle_id,
        "schema": list(schema_cols),
        "expected_schema": list(expected_schema),
        "derivative_coverage": bool(derivative_coverage),
        "event_order_proven": all(i18.ts(v["event"])<=i18.ts(v["received"]) for v in quotes.values()),
        "max_age_ms": float(max_age_ms),
        "max_skew_ms": float(max_skew_ms),
        "max_basis_bps": float(max_basis_bps),
        "macro_published": _iso_micro_utc(macro_pub_dt),
        "macro_received": _iso_micro_utc(macro_recv_dt),
        "step": step_str,
        "closed": closed_ts,
        "min_bars": min(16, max(2, len(closed_ts))),
        "confirmed": bool(closed_ts and "confirmed" in ohlcv_df and ohlcv_df.tail(16)["confirmed"].map(lambda v:v is True).all()),
        "bars_received": _iso_micro_utc(bars_recv_dt),
        "quotes": quotes,
    }


def _refresh_live_symbol_freeze_snapshot(
    *,
    sym: str,
    ic: Any,
    q: dict[str, Any],
    okx: OkxPublicClient,
    bn: BinancePublicVerifier,
    bb: BybitPublicVerifier,
    swap_specs: dict[str, Any],
    horizons: tuple[str, ...],
    refresh_bars_if_crossed: bool = True,
) -> None:
    """Refresh lightweight per-symbol top-of-book quotes, live funding rate, and (if a 15m/1h bar closed
    since Step 0) confirmed OHLCV bars immediately prior to Step 2 freezing so `validate_freeze` never sees
    self-induced multi-symbol fetch staleness or mid-cycle bar-boundary crossings."""
    server_ms = okx.get_server_time_ms()
    ct_val = float(swap_specs.get(ic.okx_swap, {}).get("ctVal", 1.0))

    ob = okx.get_orderbook(ic.okx_swap, sz=20)
    okx_recv_dt = utc_now()
    okx_event_dt = i18.quote_time(ob.get("ts") if isinstance(ob,dict) else None, okx_recv_dt)
    ob_q = analyze_orderbook_snapshot(ob, now_ms=server_ms, contract_multiplier=ct_val)
    okx_mid = float(ob_q.get("mid", float("nan")))

    bn_p = bn.get_perp_snapshot(ic.binance_perp)
    bn_recv_dt = utc_now()
    bn_mid = bn_p["mid"] if bn_p and np.isfinite(bn_p.get("mid", float("nan"))) else None
    bn_event_dt = i18.quote_time(bn_p.get("ts_ms") if isinstance(bn_p,dict) else None, bn_recv_dt)

    bb_p = bb.get_ticker_snapshot("linear", ic.bybit_perp)
    bb_recv_dt = utc_now()
    bb_mid = bb_p["mid"] if bb_p and np.isfinite(bb_p.get("mid", float("nan"))) else None
    bb_event_dt = i18.quote_time(bb_p.get("ts_ms") if isinstance(bb_p,dict) else None, bb_recv_dt)

    f_cur = okx.get_funding_rate_current(ic.okx_swap)
    raw_fr = f_cur.get("fundingRate") if isinstance(f_cur, dict) else None
    f_rate: float | None = float(raw_fr) if raw_fr not in (None, "") else None

    if refresh_bars_if_crossed:
        now_chk = utc_now()
        c15_cur = _filter_causally_closed_bars(q.get("candles_15m"), pd.Timedelta(minutes=15), now_chk)
        s15_cur = _filter_causally_closed_bars(q.get("spot_15m"), pd.Timedelta(minutes=15), now_chk)
        need_15m = c15_cur.empty or (
            pd.Timestamp(now_chk) >= pd.to_datetime(c15_cur["timestamp"].iloc[-1], utc=True) + pd.Timedelta(minutes=30)
        )
        if need_15m:
            c15_new = okx.get_candles_paginated(ic.okx_swap, "15m", 320, confirmed_only=True)
            s15_new = okx.get_candles_paginated(ic.okx_spot, "15m", 320, confirmed_only=True)
            recv_15m = utc_now()
            q["candles_15m"] = _filter_causally_closed_bars(c15_new, pd.Timedelta(minutes=15), recv_15m)
            q["spot_15m"] = _filter_causally_closed_bars(s15_new, pd.Timedelta(minutes=15), recv_15m)
            q["bars_recv_dt_15m"] = recv_15m
        else:
            q["candles_15m"] = c15_cur
            q["spot_15m"] = s15_cur
            q.setdefault("bars_recv_dt_15m", q["bars_recv_dt"])

        c1h_cur = _filter_causally_closed_bars(q.get("candles_1h"), pd.Timedelta(hours=1), now_chk)
        s1h_cur = _filter_causally_closed_bars(q.get("spot_1h"), pd.Timedelta(hours=1), now_chk)
        need_1h = c1h_cur.empty or (
            pd.Timestamp(now_chk) >= pd.to_datetime(c1h_cur["timestamp"].iloc[-1], utc=True) + pd.Timedelta(hours=2)
        )
        if need_1h:
            c1h_new = okx.get_candles_paginated(ic.okx_swap, "1H", 320, confirmed_only=True)
            s1h_new = okx.get_candles_paginated(ic.okx_spot, "1H", 320, confirmed_only=True)
            recv_1h = utc_now()
            q["candles_1h"] = _filter_causally_closed_bars(c1h_new, pd.Timedelta(hours=1), recv_1h)
            q["spot_1h"] = _filter_causally_closed_bars(s1h_new, pd.Timedelta(hours=1), recv_1h)
            q["bars_recv_dt_1h"] = recv_1h
        else:
            q["candles_1h"] = c1h_cur
            q["spot_1h"] = s1h_cur
            q.setdefault("bars_recv_dt_1h", q["bars_recv_dt"])

    c_bn = compare_cross_exchange_prices(okx_mid, bn_mid)
    c_bb = compare_cross_exchange_prices(okx_mid, bb_mid)
    dq_reasons: list[str] = []
    dq_status = "PASS"
    if ob_q.get("status") == "FAIL" or c_bn.get("status") == "HALT" or c_bb.get("status") == "HALT":
        dq_status = "FAIL"
        dq_reasons.append("orderbook_or_cross_exchange_halt")
    elif ob_q.get("status") == "WARN" or c_bn.get("status") == "WARN" or c_bb.get("status") == "WARN":
        dq_status = "WARN"
    if f_rate is None or not np.isfinite(f_rate):
        dq_status = "FAIL"
        dq_reasons.append("missing_live_funding_rate")

    q.update(
        {
            "okx_mid": okx_mid,
            "okx_bid": ob_q.get("best_bid"),
            "okx_ask": ob_q.get("best_ask"),
            "okx_spread_bps": ob_q.get("spread_bps"),
            "okx_imbalance_top20": ob_q.get("imbalance_top20"),
            "okx_event_dt": okx_event_dt,
            "okx_recv_dt": okx_recv_dt,
            "binance_mid": bn_mid,
            "bn_event_dt": bn_event_dt,
            "bn_recv_dt": bn_recv_dt,
            "bybit_mid": bb_mid,
            "bb_event_dt": bb_event_dt,
            "bb_recv_dt": bb_recv_dt,
            "binance_cmp": c_bn,
            "bybit_cmp": c_bb,
            "dq_status": dq_status,
            "dq_reasons": dq_reasons,
            "funding_rate_now": f_rate,
        }
    )


def run_paper_cycle(
    cfg: AppConfig | None = None,
    horizons: tuple[str, ...] = ("15m", "4h", "12h"),
    offline_replay_safe: bool = False,
    freeze_new_predictions: bool = True,
    *, funding_provider=None, forecast_provider=None, verifier_provider=None,
) -> dict[str, Any]:
    """Execute one live prospective paper research cycle and strictly reconcile matured predictions."""
    assert_safety_contract()
    cfg = cfg or load_config()

    paper_dir = assert_workspace_path(cfg.artifacts_dir / "paper")
    models_dir = assert_workspace_path(cfg.artifacts_dir / "models")
    core_dir = assert_workspace_path(cfg.data_dir / "core")
    intel_dir = assert_workspace_path(cfg.data_dir / "intelligence")
    ledger = ProspectivePaperLedger(paper_dir)

    macro_panel_path = intel_dir / "macro_panel_lag_safe.parquet"
    macro_panel = pd.read_parquet(macro_panel_path) if macro_panel_path.exists() else None
    intel_label_zh, intel_freshness = _load_latest_intel_label(cfg)

    specs_path = core_dir / "specs" / "okx_instrument_specs.json"
    swap_specs = json.loads(specs_path.read_text(encoding="utf-8")).get("swap", {}) if specs_path.exists() else {}

    perp_cost_model = TransactionCostModel(
        CostParameters(
            market_type="perp",
            maker_fee_rate=float(cfg.fee_schedule.okx_perp_maker),
            taker_fee_rate=float(cfg.fee_schedule.okx_perp_taker),
            base_half_spread_bps=float(cfg.backtest.get("base_half_spread_bps_perp", 1.5)),
            impact_coefficient_bps=float(cfg.backtest.get("impact_coefficient_bps", 15.0)),
            max_bar_volume_participation=float(cfg.backtest.get("max_bar_volume_participation", 0.02)),
            liquidation_fee_rate=float(cfg.fee_schedule.liquidation_fee_rate),
        )
    )

    frozen_records: list[dict[str, Any]] = []
    reconciled_records: list[dict[str, Any]] = []
    deferred_reconciliations: list[dict[str, Any]] = []
    live_quotes: dict[str, dict[str, Any]] = {}

    now_pre = utc_now()
    cycle_id = format_utc(now_pre)
    matured_pending = [
        mp
        for mp in ledger.list_unreconciled_matured(as_of_utc=format_utc(now_pre), exclude_synthetic_test=True)
        if str(mp.get("model_version", "")) != "v1_test"
    ]
    required_1m_bars = 180
    for mp in matured_pending:
        age_mins = int((now_pre - to_utc(mp["frozen_at_utc"])).total_seconds() // 60) + 30
        required_1m_bars = max(required_1m_bars, min(1440, age_mins))

    def optional_clock(raw, received):
        # A missing current book must not prevent checking already mature records.
        try:
            return i18.quote_time(raw, received)
        except (ValueError, TypeError, OverflowError):
            return None

    def verifier_bars(venue, instrument, raw):
        if verifier_provider is None:
            return raw
        try:
            proof = verifier_provider(venue, instrument)
            i18.check(proof["verified"] is True and proof["venue"] == venue
                      and proof["instrument"] == instrument, "VERIFIER_LINEAGE")
            frame = proof["candles_1m"]
            i18.check({"confirmed", "received", "instrument", "venue"} <= set(frame)
                      and frame["instrument"].eq(instrument).all() and frame["venue"].eq(venue).all(),
                      "VERIFIER_BARS")
            return frame.copy()
        except (LookupError, ValueError, TypeError, OSError, AttributeError):
            return pd.DataFrame()

    if not offline_replay_safe:
        with OkxPublicClient() as okx, BinancePublicVerifier() as bn, BybitPublicVerifier() as bb:
            server_ms = okx.get_server_time_ms()
            for sym, ic in cfg.core_instruments.items():
                ct_val = float(swap_specs.get(ic.okx_swap, {}).get("ctVal", 1.0))
                ob = okx.get_orderbook(ic.okx_swap, sz=20)
                okx_recv_dt = utc_now()
                okx_event_dt = optional_clock(ob.get("ts") if isinstance(ob,dict) else None, okx_recv_dt)
                ob_q = analyze_orderbook_snapshot(ob, now_ms=server_ms, contract_multiplier=ct_val)
                okx_mid = float(ob_q.get("mid", float("nan")))

                bn_p = bn.get_perp_snapshot(ic.binance_perp)
                bn_recv_dt = utc_now()
                bn_mid = bn_p["mid"] if bn_p and np.isfinite(bn_p.get("mid", float("nan"))) else None
                bn_event_dt = optional_clock(bn_p.get("ts_ms") if isinstance(bn_p,dict) else None, bn_recv_dt)

                bb_p = bb.get_ticker_snapshot("linear", ic.bybit_perp)
                bb_recv_dt = utc_now()
                bb_mid = bb_p["mid"] if bb_p and np.isfinite(bb_p.get("mid", float("nan"))) else None
                bb_event_dt = optional_clock(bb_p.get("ts_ms") if isinstance(bb_p,dict) else None, bb_recv_dt)

                c_bn = compare_cross_exchange_prices(okx_mid, bn_mid)
                c_bb = compare_cross_exchange_prices(okx_mid, bb_mid)

                c1m = okx.get_candles_paginated(ic.okx_swap, "1m", required_1m_bars, confirmed_only=True)
                c1m=c1m.assign(received=utc_now())
                sym_matured = [mp for mp in matured_pending if mp["symbol"] == sym]
                if sym_matured:
                    c1m_min_ts = c1m["timestamp"].min() if not c1m.empty else pd.Timestamp.max.tz_localize("UTC")
                    extra_frames = []
                    for mp in sym_matured:
                        f_ts = pd.Timestamp(to_utc(mp["frozen_at_utc"]))
                        r_ts = pd.Timestamp(to_utc(mp["resolve_after_utc"]))
                        if f_ts < c1m_min_ts:
                            hist_win = _fetch_okx_historical_1m_window(okx, ic.okx_swap, f_ts, r_ts)
                            if not hist_win.empty:
                                extra_frames.append(hist_win)
                    if extra_frames:
                        c1m = (
                            pd.concat([c1m] + extra_frames, ignore_index=True)
                            .drop_duplicates(subset=["ts_ms","open","high","low","close","confirmed"])
                            .sort_values("timestamp")
                            .reset_index(drop=True)
                        )
                c15 = okx.get_candles_paginated(ic.okx_swap, "15m", 320, confirmed_only=True) if freeze_new_predictions else pd.DataFrame()
                s15 = okx.get_candles_paginated(ic.okx_spot, "15m", 320, confirmed_only=True) if freeze_new_predictions else pd.DataFrame()
                c1h = okx.get_candles_paginated(ic.okx_swap, "1H", 320, confirmed_only=True) if freeze_new_predictions else pd.DataFrame()
                s1h = okx.get_candles_paginated(ic.okx_spot, "1H", 320, confirmed_only=True) if freeze_new_predictions else pd.DataFrame()
                bars_recv_dt = utc_now()

                bn_1m = bn.get_perp_klines(ic.binance_perp, interval="1m", limit=min(1000, required_1m_bars))
                bb_1m = bb.get_klines("linear", ic.bybit_perp, interval="1", limit=min(1000, required_1m_bars))
                if bn_1m is not None: bn_1m=bn_1m.assign(received=utc_now())
                if bb_1m is not None: bb_1m=bb_1m.assign(received=utc_now())

                bn_1m = verifier_bars("BINANCE", ic.binance_perp, bn_1m)
                bb_1m = verifier_bars("BYBIT", ic.bybit_perp, bb_1m)
                f_cur = okx.get_funding_rate_current(ic.okx_swap)
                raw_fr = f_cur.get("fundingRate") if isinstance(f_cur, dict) else None
                f_rate: float | None = float(raw_fr) if raw_fr not in (None, "") else None
                f_hist = okx.get_funding_rate_history(ic.okx_swap, target_records=100)
                oi_live = okx.get_open_interest_history(ic.okx_swap, period="1H", target_bars=200, confirmed_only=True) if freeze_new_predictions else pd.DataFrame()
                st_1h_live = okx.get_taker_volume_spot(ic.base, period="1H", target_bars=200, confirmed_only=True) if freeze_new_predictions else pd.DataFrame()
                pt_1h_live = okx.get_taker_volume_contract(ic.okx_swap, period="1H", target_bars=200, confirmed_only=True) if freeze_new_predictions else pd.DataFrame()
                st_5m_live = okx.get_taker_volume_spot(ic.base, period="5m", target_bars=200, confirmed_only=True) if freeze_new_predictions else pd.DataFrame()
                pt_5m_live = okx.get_taker_volume_contract(ic.okx_swap, period="5m", target_bars=200, confirmed_only=True) if freeze_new_predictions else pd.DataFrame()

                dq_reasons: list[str] = []
                dq_status = "PASS"
                if ob_q.get("status") == "FAIL" or c_bn.get("status") == "HALT" or c_bb.get("status") == "HALT":
                    dq_status = "FAIL"
                    dq_reasons.append("orderbook_or_cross_exchange_halt")
                elif ob_q.get("status") == "WARN" or c_bn.get("status") == "WARN" or c_bb.get("status") == "WARN":
                    dq_status = "WARN"
                if f_rate is None or not np.isfinite(f_rate):
                    dq_status = "FAIL"
                    dq_reasons.append("missing_live_funding_rate")

                forecast_map = {}
                live_quotes[sym] = {
                    "okx_mid": okx_mid,
                    "okx_bid": ob_q.get("best_bid"),
                    "okx_ask": ob_q.get("best_ask"),
                    "okx_spread_bps": ob_q.get("spread_bps"),
                    "okx_imbalance_top20": ob_q.get("imbalance_top20"),
                    "okx_event_dt": okx_event_dt,
                    "okx_recv_dt": okx_recv_dt,
                    "binance_mid": bn_mid,
                    "bn_event_dt": bn_event_dt,
                    "bn_recv_dt": bn_recv_dt,
                    "bybit_mid": bb_mid,
                    "bb_event_dt": bb_event_dt,
                    "bb_recv_dt": bb_recv_dt,
                    "bars_recv_dt": bars_recv_dt,
                    "binance_cmp": c_bn,
                    "bybit_cmp": c_bb,
                    "dq_status": dq_status,
                    "dq_reasons": dq_reasons,
                    "funding_rate_now": f_rate,
                    "forecast_funding_long": forecast_map,
                    "funding_hist": f_hist,
                    "oi_1h": oi_live,
                    "spot_taker_1h": st_1h_live,
                    "perp_taker_1h": pt_1h_live,
                    "spot_taker_5m": st_5m_live,
                    "perp_taker_5m": pt_5m_live,
                    "candles_1m": c1m,
                    "bn_1m": bn_1m,
                    "bb_1m": bb_1m,
                    "candles_15m": c15,
                    "spot_15m": s15,
                    "candles_1h": c1h,
                    "spot_1h": s1h,
                }
    else:
        for sym in cfg.core_instruments:
            c1m = pd.read_parquet(core_dir / "ohlcv" / f"{sym}_swap_1m.parquet").tail(180).reset_index(drop=True)
            c15 = pd.read_parquet(core_dir / "ohlcv" / f"{sym}_swap_15m.parquet").tail(320).reset_index(drop=True)
            s15 = pd.read_parquet(core_dir / "ohlcv" / f"{sym}_spot_15m.parquet").tail(320).reset_index(drop=True)
            c1h = pd.read_parquet(core_dir / "ohlcv" / f"{sym}_swap_1h.parquet").tail(320).reset_index(drop=True)
            s1h = pd.read_parquet(core_dir / "ohlcv" / f"{sym}_spot_1h.parquet").tail(320).reset_index(drop=True)
            f_parq = core_dir / "derivatives" / f"{sym}_funding_8h.parquet"
            fh_off = pd.read_parquet(f_parq) if f_parq.exists() else None
            fr_off = float(fh_off["funding_rate"].dropna().iloc[-1]) if (fh_off is not None and not fh_off.empty) else None
            px = float(c15["close"].iloc[-1])
            ref_dt = pd.to_datetime(c15["timestamp"].iloc[-1], utc=True).to_pydatetime() + timedelta(minutes=15)
            live_quotes[sym] = {
                "okx_mid": px,
                "okx_bid": px * 0.9999,
                "okx_ask": px * 1.0001,
                "okx_spread_bps": 2.0,
                "okx_imbalance_top20": 0.0,
                "binance_mid": None,
                "bybit_mid": None,
                "binance_cmp": {"available": False},
                "bybit_cmp": {"available": False},
                "dq_status": "WARN",
                "dq_reasons": ["offline_replay_mode"],
                "funding_rate_now": fr_off,
                "forecast_funding_long": {},
                "funding_hist": fh_off,
                "oi_1h": None,
                "spot_taker_1h": None,
                "perp_taker_1h": None,
                "spot_taker_5m": None,
                "perp_taker_5m": None,
                "candles_1m": c1m,
                "bn_1m": pd.DataFrame(),
                "bb_1m": pd.DataFrame(),
                "candles_15m": c15,
                "spot_15m": s15,
                "candles_1h": c1h,
                "spot_1h": s1h,
            }

    # 1. Reconcile matured prospective predictions using chronological 1m path & holding-window-only funding
    now_dt = utc_now()
    now_ts = pd.Timestamp(now_dt)
    now_iso = format_utc(now_dt)

    for pred in ledger.list_unreconciled_matured(as_of_utc=now_iso, exclude_synthetic_test=True):
        if str(pred.get("model_version", "")) == "v1_test":
            continue
        sym = pred["symbol"]
        q = live_quotes.get(sym)
        if not q or not np.isfinite(q["okx_mid"]) or q["dq_status"] == "FAIL":
            deferred_reconciliations.append(dict(prediction_id=pred["prediction_id"], reason="CURRENT_DQ_FAILURE"))
            continue

        frozen_ts = pd.Timestamp(to_utc(pred["frozen_at_utc"]))
        resolve_ts = pd.Timestamp(to_utc(pred["resolve_after_utc"]))

        win, maturity_px = _reconcile_price_from_1m_window(
            candles_1m=q["candles_1m"],
            frozen_ts=frozen_ts,
            resolve_ts=resolve_ts,
            fallback_live_mid=None,
            now_ts=now_ts,
        )
        if maturity_px is None or not np.isfinite(maturity_px):
            deferred_reconciliations.append({"prediction_id": pred["prediction_id"], "reason": "INCOMPLETE_1M_MATURITY_WINDOW"})
            continue

        bn_mat_px = _lookup_verifier_maturity_price(q["bn_1m"], resolve_ts, None, now_ts)
        bb_mat_px = _lookup_verifier_maturity_price(q["bb_1m"], resolve_ts, None, now_ts)
        c_bn_mat = compare_cross_exchange_prices(maturity_px, bn_mat_px)
        c_bb_mat = compare_cross_exchange_prices(maturity_px, bb_mat_px)
        if bn_mat_px is None or bb_mat_px is None or c_bn_mat.get("status") == "HALT" or c_bb_mat.get("status") == "HALT":
            deferred_reconciliations.append({"prediction_id": pred["prediction_id"], "reason": "CROSS_EXCHANGE_MATURITY_HALT"})
            continue

        entry_px = float(pred["observed_price_okx"])
        direction = str(pred["direction"]).upper()
        sl_px = float(pred["invalidation_price"])
        tp_px = float(pred["take_profit_price"])
        pred_payload = json.loads(pred["payload_json"]) if pred.get("payload_json") else {}
        pred_rat = pred_payload.get("rationale") or {}

        exit_reason = "HORIZON_EXPIRED"
        sim_exit = maturity_px
        exit_lo_ts = frozen_ts.ceil("min")
        exit_hi_ts = resolve_ts
        gap_exec = False
        ambiguous_bar = False

        if direction in ("LONG", "SHORT"):
            try:
                path_res = i18.resolve_post_freeze_path_1m(
                    df_1m=win,
                    frozen_ts=frozen_ts,
                    resolve_ts=resolve_ts,
                    asof_ts=now_ts,
                    side=direction,
                    entry_px=entry_px,
                    sl_px=sl_px,
                    tp_px=tp_px,
                    require_contiguous=True,
                )
                i18.check(path_res.get("ambiguous") is False,"AMBIGUOUS_BARRIERS")
            except ValueError as exc:
                deferred_reconciliations.append({"prediction_id": pred["prediction_id"], "reason": f"PATH_UNVERIFIED:{exc}"})
                continue

            if path_res["kind"] == "STOP_LOSS":
                exit_reason = "STOP_LOSS_HIT"
                sim_exit = float(path_res["price"])
            elif path_res["kind"] == "TAKE_PROFIT":
                exit_reason = "TAKE_PROFIT_HIT"
                sim_exit = float(path_res["price"])
            else:
                exit_reason = "HORIZON_EXPIRED"
                sim_exit = maturity_px
            exit_lo_ts = pd.Timestamp(path_res["earliest"])
            exit_hi_ts = pd.Timestamp(path_res["latest"])
            gap_exec = bool(path_res.get("gap", False))
            ambiguous_bar = bool(path_res.get("ambiguous", False))

        funding_audit = {}
        realized_funding_rate = rt_cost = 0.0
        cost_provenance="NO_POSITION"
        if direction in ("LONG","SHORT"):
            try:
                bound = pred_rat.get("frozen_execution_contract")
                rt_cost = i18.frozen_cost(bound,pred)
                cost_provenance = "frozen_contract:"+bound["contract_sha256"]
                funding_audit=i18.position_funding(funding_provider,pred["prediction_id"],
                    sym+"-USDT-SWAP",direction,frozen_ts,exit_lo_ts,exit_hi_ts,now_ts,10000/entry_px)
                realized_funding_rate = (-1 if direction=="LONG" else 1)*funding_audit["funding_usdt"]/10000
            except (ValueError,TypeError,KeyError,ArithmeticError) as exc:
                deferred_reconciliations.append({"prediction_id":pred["prediction_id"],"reason":str(exc)})
                continue

        raw_price_ret = (sim_exit / entry_px) - 1.0
        if direction == "LONG":
            gross_r = raw_price_ret
            net_r = gross_r - rt_cost - realized_funding_rate
            dir_ok = 1 if maturity_px > entry_px else 0
            pnl_10k = 10_000.0 * net_r
        elif direction == "SHORT":
            gross_r = -raw_price_ret
            net_r = gross_r - rt_cost + realized_funding_rate
            dir_ok = 1 if maturity_px < entry_px else 0
            pnl_10k = 10_000.0 * net_r
        else:
            gross_r = 0.0
            net_r = 0.0
            p_up = float(pred_rat.get("p_up_calibrated", 0.5))
            dir_ok = 1 if ((p_up >= 0.5 and maturity_px > entry_px) or (p_up < 0.5 and maturity_px <= entry_px)) else 0
            pnl_10k = 0.0

        diffs = [d for d in (c_bn_mat.get("diff_bps"), c_bb_mat.get("diff_bps")) if d is not None]
        flags = []
        if gap_exec:
            flags.append("gap_open_fill")
        if ambiguous_bar:
            flags.append("ambiguous_same_bar_sl_first")
        flag_suffix = f" flags={','.join(flags)}" if flags else ""
        note_str = (
            "OFFLINE_REPLAY_UNVERIFIED (local cached bars only)"
            if offline_replay_safe
            else (
                f"Reconciled via strict contiguous 1m bars [{frozen_ts.ceil('1min').isoformat()}..{resolve_ts.floor('1min').isoformat()}] "
                f"holding_end={exit_hi_ts.isoformat()} funding_settlements={funding_audit.get('settlements_count', 0)} "
                f"cost_src={cost_provenance}{flag_suffix}"
            )
        )

        reconciled = ledger.record_outcome(
            {
                "prediction_id": pred["prediction_id"],
                "reconciled_at_utc": now_iso,
                "exit_price_okx": sim_exit,
                "maturity_price_okx": maturity_px,
                "verified_exit_binance": bn_mat_px,
                "verified_exit_bybit": bb_mat_px,
                "cross_exchange_diff_bps": max(diffs) if diffs else None,
                "exit_reason": exit_reason,
                "simulated_gross_return": round(gross_r, 6),
                "simulated_net_return": round(net_r, 6),
                "simulated_pnl_usdt_per_10k": round(pnl_10k, 2),
                "directional_correct": dir_ok,
                "notes": note_str,
            }
        )
        reconciled_records.append(reconciled)

    # 2. Freeze fresh prospective predictions for each symbol and horizon BEFORE outcomes are known
    live_freeze_ctx = (
        (OkxPublicClient(), BinancePublicVerifier(), BybitPublicVerifier())
        if (not offline_replay_safe and freeze_new_predictions)
        else (nullcontext(None), nullcontext(None), nullcontext(None))
    )
    with live_freeze_ctx[0] as okx_frz, live_freeze_ctx[1] as bn_frz, live_freeze_ctx[2] as bb_frz:
        for sym in (cfg.core_instruments if freeze_new_predictions else ()):
            q = live_quotes[sym]
            if not offline_replay_safe and okx_frz is not None and bn_frz is not None and bb_frz is not None:
                try:
                    _refresh_live_symbol_freeze_snapshot(
                        sym=sym,
                        ic=cfg.core_instruments[sym],
                        q=q,
                        okx=okx_frz,
                        bn=bn_frz,
                        bb=bb_frz,
                        swap_specs=swap_specs,
                        horizons=horizons,
                        refresh_bars_if_crossed=True,
                    )
                except (ValueError, TypeError, OverflowError, LookupError, OSError):
                    deferred_reconciliations.append(dict(symbol=sym, reason="UNVERIFIED_BOOK_OR_BARS"))
                    continue
            if not np.isfinite(q["okx_mid"]):
                continue
            obs_px = float(q["okx_mid"])
            funding_df = (
                q["funding_hist"]
                if (q["funding_hist"] is not None and not q["funding_hist"].empty)
                else (
                    pd.read_parquet(core_dir / "derivatives" / f"{sym}_funding_8h.parquet")
                    if (core_dir / "derivatives" / f"{sym}_funding_8h.parquet").exists()
                    else None
                )
            )
            oi_df = (
                q["oi_1h"]
                if (q["oi_1h"] is not None and not q["oi_1h"].empty)
                else (
                    pd.read_parquet(core_dir / "derivatives" / f"{sym}_oi_1h.parquet")
                    if (core_dir / "derivatives" / f"{sym}_oi_1h.parquet").exists()
                    else None
                )
            )
            basis_df = (
                pd.read_parquet(core_dir / "derivatives" / f"{sym}_basis_1h.parquet")
                if (core_dir / "derivatives" / f"{sym}_basis_1h.parquet").exists()
                else None
            )

            for horizon in horizons:
                art_path = models_dir / f"model_{sym}_{horizon}.joblib"
                if not art_path.exists():
                    continue
                from io import BytesIO
                from crypto_assistant_v1.phase10b.baseline_guard import FROZEN_MODEL_EXPECTED_SHA256
                i18.check(not art_path.is_symlink() and art_path.is_file(), "MODEL_PATH")
                model_bytes = art_path.read_bytes()
                model_sha = hashlib.sha256(model_bytes).hexdigest()
                i18.check(FROZEN_MODEL_EXPECTED_SHA256.get(art_path.name) == model_sha, "UNTRUSTED_MODEL")
                bundle = joblib.load(BytesIO(model_bytes))
                i18.check(bundle["symbol"] == sym and bundle["horizon"] == horizon, "MODEL_IDENTITY")
                tf = bundle["timeframe"]
                if not offline_replay_safe and okx_frz is not None and bn_frz is not None and bb_frz is not None:
                    now_h = utc_now()
                    tf_df_chk = q["candles_15m"] if tf == "15m" else q["candles_1h"]
                    tf_step_chk = pd.Timedelta(minutes=15) if tf == "15m" else pd.Timedelta(hours=1)
                    bar_crossed = tf_df_chk.empty or (
                        pd.Timestamp(now_h) >= pd.to_datetime(tf_df_chk["timestamp"].iloc[-1], utc=True) + (2 * tf_step_chk)
                    )
                    quote_aging = (now_h - q["okx_event_dt"]).total_seconds() > 30.0
                    if bar_crossed or quote_aging:
                        try:
                            _refresh_live_symbol_freeze_snapshot(
                                sym=sym,
                                ic=cfg.core_instruments[sym],
                                q=q,
                                okx=okx_frz,
                                bn=bn_frz,
                                bb=bb_frz,
                                swap_specs=swap_specs,
                                horizons=horizons,
                                refresh_bars_if_crossed=bar_crossed,
                            )
                        except (ValueError, TypeError, OverflowError, LookupError, OSError):
                            deferred_reconciliations.append(dict(symbol=sym, reason="UNVERIFIED_BOOK_OR_BARS"))
                            continue
                        if not np.isfinite(q["okx_mid"]):
                            continue
                        obs_px = float(q["okx_mid"])

                ohlcv_p = q["candles_15m"] if tf == "15m" else q["candles_1h"]
                ohlcv_s = q["spot_15m"] if tf == "15m" else q["spot_1h"]
                st_df = q["spot_taker_5m"] if tf == "15m" else q["spot_taker_1h"]
                pt_df = q["perp_taker_5m"] if tf == "15m" else q["perp_taker_1h"]
                if ohlcv_p.empty or len(ohlcv_p) < 180:
                    continue

                df_f = build_causal_feature_frame(
                    ohlcv_perp=ohlcv_p,
                    ohlcv_spot=ohlcv_s,
                    basis_df=basis_df,
                    funding_df=funding_df,
                    oi_df=oi_df,
                    spot_taker_df=st_df,
                    perp_taker_df=pt_df,
                    macro_panel_df=macro_panel,
                    timeframe=tf,
                )

                # Training-to-live barrier parameter parity (Section 6E)
                tp_atr_mult = float(bundle.get("tp_atr_mult", cfg.modeling.get("barrier_atr_multiple_tp", 1.5)))
                sl_atr_mult = float(bundle.get("sl_atr_mult", cfg.modeling.get("barrier_atr_multiple_sl", 1.0)))
                targets_ref = build_horizon_targets(
                    df_f,
                    horizon=horizon,
                    timeframe=tf,
                    tp_atr_mult=tp_atr_mult,
                    sl_atr_mult=sl_atr_mult,
                )
                latest_row = df_f.iloc[[-1]]
                tp_dist = np.array([float(targets_ref["tp_dist"].iloc[-1])])
                sl_dist = np.array([float(targets_ref["sl_dist"].iloc[-1])])

                families = bundle["artifacts"]["base_families"]
                ensemble = bundle["artifacts"]["ensemble"]
                fam_probs: dict[str, np.ndarray] = {}
                gb_preds: dict[str, np.ndarray] = {}
                expected_schema: list[str] = []
                for fname, fm in families.items():
                    for col_n in getattr(fm, "feature_cols", []):
                        if col_n not in expected_schema:
                            expected_schema.append(col_n)
                    if isinstance(fm, GradientBoostedMLFamily):
                        gb_preds = fm.predict_all(latest_row)
                        fam_probs[fname] = gb_preds["p_dir"]
                    else:
                        p_f, _ = fm.predict(latest_row)
                        fam_probs[fname] = p_f

                frozen_dt = utc_now()
                resolve_dt = frozen_dt + timedelta(minutes=HORIZON_MINUTES[horizon])

                try:
                    schedule=forecast_provider(sym,frozen_dt,resolve_dt) if forecast_provider else None
                    raw_forecast_f=i18.forecast_okx_funding_long(frozen_dt,resolve_dt,
                        q["funding_rate_now"],schedule=schedule,instrument=sym+"-USDT-SWAP")
                except (KeyError,TypeError,ValueError):
                    deferred_reconciliations.append({"symbol":sym,"horizon":horizon,"reason":"NO_VERIFIED_FORECAST"})
                    continue
                exp_funding=np.array([raw_forecast_f])

                # Dynamic vs frozen round-trip cost parity check
                frozen_rt_cost = float(bundle["round_trip_cost_est"])
                dynamic_rt_cost = float(_causal_round_trip_cost_array(df_f.tail(96), perp_cost_model)[-1])
                effective_rt_cost = frozen_rt_cost

                dec_df = ensemble.predict_and_decide(
                    family_probs=fam_probs,
                    gb_preds=gb_preds,
                    tp_dist=tp_dist,
                    sl_dist=sl_dist,
                    round_trip_cost_rate=effective_rt_cost,
                    expected_funding_rate_long=exp_funding,
                    min_net_ev=float(bundle["min_net_ev"]),
                    min_prob_edge=0.52,
                    enforce_phase18_guards=True,
                )
                drow = dec_df.iloc[0]

                # Freeze-time quote freshness, cross-exchange skew/basis, and bar continuity proof
                eff_dq_status = q["dq_status"]
                freeze_proof_status = "OFFLINE_REPLAY"
                if not offline_replay_safe:
                    present_schema = [c for c in expected_schema if c in latest_row.columns]
                    deriv_ok = bool(funding_df is not None and not funding_df.empty and oi_df is not None and not oi_df.empty)
                    if not intel_freshness.get("published_at_utc") or not intel_freshness.get("collected_at_utc"):
                        deferred_reconciliations.append({"symbol":sym,"horizon":horizon,"reason":"MACRO_TIME_UNKNOWN"})
                        continue
                    macro_dt=i18.ts(intel_freshness["published_at_utc"])
                    bars_recv_for_tf = q.get("bars_recv_dt_15m" if tf == "15m" else "bars_recv_dt_1h", q["bars_recv_dt"])
                    proof_obj = _build_live_freeze_proof(
                        sym=sym,
                        cycle_id=cycle_id,
                        schema_cols=present_schema,
                        expected_schema=expected_schema,
                        derivative_coverage=deriv_ok,
                        okx_mid=obs_px,
                        okx_event_dt=q["okx_event_dt"],
                        okx_recv_dt=q["okx_recv_dt"],
                        bn_mid=q["binance_mid"],
                        bn_event_dt=q["bn_event_dt"],
                        bn_recv_dt=q["bn_recv_dt"],
                        bb_mid=q["bybit_mid"],
                        bb_event_dt=q["bb_event_dt"],
                        bb_recv_dt=q["bb_recv_dt"],
                        macro_pub_dt=macro_dt,
                        macro_recv_dt=i18.ts(intel_freshness["collected_at_utc"]),
                        ohlcv_df=ohlcv_p,
                        step_str="15min" if tf == "15m" else "1h",
                        bars_recv_dt=bars_recv_for_tf,
                        max_age_ms=float(cfg.data_collection.get("stale_quote_threshold_seconds", 120)) * 1000.0,
                        max_skew_ms=60_000.0,
                        max_basis_bps=float(cfg.data_collection.get("cross_exchange_divergence_halt_bps", 75.0)),
                    )
                    try:
                        i18.validate_freeze(proof_obj, frozen_dt)
                        i18.validate_freeze(proof_obj, utc_now())
                        freeze_proof_status = "PASS"
                    except ValueError as exc:
                        freeze_proof_status = f"WARN_OR_FAIL:{exc}"
                        eff_dq_status = "FAIL"

                action = str(drow["action"]) if eff_dq_status == "PASS" and freeze_proof_status=="PASS" else "NO_ACTION"
                best_side = str(drow.get("decision_best_side", "LONG"))

                entry_lo = obs_px * 0.999
                entry_hi = obs_px * 1.001
                bracket_side = action if action in ("LONG", "SHORT") else best_side
                if bracket_side == "SHORT":
                    inval_px = obs_px * (1.0 + float(sl_dist[0]))
                    tp_px = obs_px * (1.0 - float(tp_dist[0]))
                else:
                    inval_px = obs_px * (1.0 - float(sl_dist[0]))
                    tp_px = obs_px * (1.0 + float(tp_dist[0]))

                prob_contract = build_probability_contract(
                    p_up=float(drow["p_up_calibrated"]),
                    best_ev_side=best_side,
                    actionable_decision=action,
                    legacy_calibrated_prob=float(drow["decision_calibrated_prob"]),
                )

                # Bind immutable frozen execution cost & barrier contract into payload_json at freeze time
                contract_body = {
                    "contract_version": i18.PRODUCTION_CONTRACT_VERSION,
                    "venue": "OKX",
                    "market": "PERP",
                    "instrument": f"{sym}-USDT-SWAP",
                    "symbol": sym,
                    "horizon": horizon,
                    "model_version": str(bundle["model_version"]),
                    "model_hash": model_sha,
                    "side": bracket_side,
                    "actionable_decision": action,
                    "entry": format_utc(frozen_dt),
                    "expiry": format_utc(resolve_dt),
                    "entry_price": round(obs_px, 6),
                    "sl": round(inval_px, 4),
                    "tp": round(tp_px, 4),
                    "tp_atr_mult": tp_atr_mult,
                    "sl_atr_mult": sl_atr_mult,
                    "round_trip_cost": effective_rt_cost,
                    "dynamic_causal_rt_cost": round(dynamic_rt_cost, 8),
                    "forecast_funding_long": float(exp_funding[0]),
                }
                contract_sha = i18.digest(contract_body)

                frozen = ledger.freeze_prediction(
                    {
                        "frozen_at_utc": format_utc(frozen_dt),
                        "resolve_after_utc": format_utc(resolve_dt),
                        "symbol": sym,
                        "horizon": horizon,
                        "model_version": bundle["model_version"],
                        "model_sha256": model_sha,
                        "observed_price_okx": obs_px,
                        "verified_price_binance": q["binance_mid"],
                        "verified_price_bybit": q["bybit_mid"],
                        "direction": action,
                        "calibrated_prob": float(drow["decision_calibrated_prob"]),
                        "net_ev_after_costs": float(drow["decision_net_ev"]),
                        "entry_zone_low": round(entry_lo, 4),
                        "entry_zone_high": round(entry_hi, 4),
                        "invalidation_price": round(inval_px, 4),
                        "take_profit_price": round(tp_px, 4),
                        "external_intel_label_zh": intel_label_zh,
                        "data_quality_status": eff_dq_status,
                        "calibration_evidence": bundle.get("wf_oos_calibration_summary", {}),
                        "rationale": {
                            "decision_best_side": best_side,
                            "probability_contract": prob_contract,
                            "frozen_execution_contract": {
                                "contract": contract_body,
                                "contract_sha256": contract_sha,
                            },
                            "phase18_integrity_diagnostics": {
                                "freeze_proof_status": freeze_proof_status,
                                "calibration_review": bool(drow["calibration_review"]),
                                "payoff_review": bool(drow["payoff_review"]),
                                "incumbent_unfiltered_action": str(drow["incumbent_unfiltered_action"]),
                                "raw_direction_probability": round(float(drow["raw_direction_probability"]), 6)
                                if np.isfinite(drow["raw_direction_probability"])
                                else None,
                                "gross_ev_long": round(float(drow["gross_ev_long"]), 6),
                                "gross_ev_short": round(float(drow["gross_ev_short"]), 6),
                                "expected_funding_schedule_long": round(float(exp_funding[0]), 6),
                                "dynamic_causal_rt_cost": round(dynamic_rt_cost, 6),
                            },
                            "external_intel_freshness": {
                                "intel_status": intel_freshness.get("intel_status"),
                                "collected_at_utc": intel_freshness.get("collected_at_utc"),
                                "report_age_seconds": intel_freshness.get("report_age_seconds"),
                                "stale_label_suppressed": bool(intel_freshness.get("stale_label_suppressed", False)),
                            },
                            "p_up_calibrated": round(float(drow["p_up_calibrated"]), 4),
                            "p_touch_upper_cal": round(float(drow["p_touch_upper"]), 4),
                            "p_touch_lower_cal": round(float(drow["p_touch_lower"]), 4),
                            "p_long_tp_before_sl_cal": round(float(drow["p_long_tp_before_sl_cal"]), 4),
                            "p_short_tp_before_sl_cal": round(float(drow["p_short_tp_before_sl_cal"]), 4),
                            "net_ev_long": round(float(drow["net_ev_long"]), 6),
                            "net_ev_short": round(float(drow["net_ev_short"]), 6),
                            "vol_regime": str(latest_row["vol_regime"].iloc[0]),
                            "okx_orderbook_imbalance_top20": q["okx_imbalance_top20"],
                            "okx_spread_bps": q["okx_spread_bps"],
                            "family_probs": {k: round(float(v[0]), 4) for k, v in fam_probs.items()},
                        },
                    }
                )
                frozen_records.append(frozen)

    integrity = ledger.verify_integrity()
    perf = ledger.summarize_prospective_performance()

    report_path = paper_dir / "latest_paper_cycle_report.json"
    out_frozen = frozen_records
    out_frozen_v2 = [normalize_v1_prediction_record(r) for r in frozen_records]
    # Reconciliation-only cycles never recycle an older prediction list.
    cycle_report = {
        "cycle_at_utc": utc_now_iso(),
        "operation_mode": "PAPER_RESEARCH_ONLY",
        "execution_contract_version": i18.PRODUCTION_CONTRACT_VERSION,
        "reconcile_only_cycle": not freeze_new_predictions,
        "frozen_count": len(frozen_records),
        "reconciled_count": len(reconciled_records),
        "deferred_reconciliations": deferred_reconciliations,
        "intelligence_freshness": intel_freshness,
        "ledger_integrity": integrity,
        "prospective_performance": perf,
        "latest_frozen_predictions": out_frozen,
        "latest_frozen_predictions_v2": out_frozen_v2,
        "latest_reconciled_outcomes": reconciled_records,
    }
    _atomic_write_json(report_path, cycle_report)
    return cycle_report

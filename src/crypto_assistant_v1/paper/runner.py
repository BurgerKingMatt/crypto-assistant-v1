"""Live prospective paper research runner: pre-outcome freezing and strict-window multi-exchange reconciliation."""

from __future__ import annotations

import hashlib
import json
import os
import tempfile
from datetime import timedelta
from pathlib import Path
from typing import Any

import joblib
import numpy as np
import pandas as pd

from crypto_assistant_v1.config import AppConfig, format_utc, load_config, to_utc, utc_now, utc_now_iso
from crypto_assistant_v1.data.okx_client import OkxPublicClient
from crypto_assistant_v1.data.quality import analyze_orderbook_snapshot, compare_cross_exchange_prices
from crypto_assistant_v1.data.verifiers import BinancePublicVerifier, BybitPublicVerifier
from crypto_assistant_v1.features.engineering import build_causal_feature_frame
from crypto_assistant_v1.intelligence.pipeline import check_local_intelligence_freshness
from crypto_assistant_v1.models.families import GradientBoostedMLFamily
from crypto_assistant_v1.models.targets import HORIZON_MINUTES, build_horizon_targets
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
    """Extract strictly post-freeze / pre-maturity 1m bars and exact maturity price at resolve_ts.

    Strict window guarantee:
    - Every scanned 1m bar has `bar_open >= ceil_1m(frozen_ts)` (ZERO pre-freeze leakage!)
    - Every scanned 1m bar has `bar_close = bar_open + 1m <= resolve_ts` (ZERO post-maturity leakage!)
    - `maturity_price` is the close of the last confirmed 1m bar ending at/before `resolve_ts`
      (falling back to live mid ONLY if `abs(now_ts - resolve_ts) <= 90s`).
    """
    if candles_1m is None or candles_1m.empty:
        if fallback_live_mid is not None and abs((now_ts - resolve_ts).total_seconds()) <= 90.0:
            return pd.DataFrame(), float(fallback_live_mid)
        return pd.DataFrame(), None

    c = candles_1m.copy()
    c["timestamp"] = pd.to_datetime(c["timestamp"], utc=True)
    c["bar_close_utc"] = c["timestamp"] + pd.Timedelta(minutes=1)
    first_post_freeze_open = frozen_ts.ceil("1min")

    win = c[(c["timestamp"] >= first_post_freeze_open) & (c["bar_close_utc"] <= resolve_ts)].sort_values("timestamp")
    if not win.empty:
        # Ensure the maturity candle is within 2 minutes of resolve_ts so we don't grade on stale history
        last_close_ts = win["bar_close_utc"].iloc[-1]
        if abs((resolve_ts - last_close_ts).total_seconds()) <= 180.0:
            return win, float(win["close"].iloc[-1])

    if fallback_live_mid is not None and abs((now_ts - resolve_ts).total_seconds()) <= 90.0:
        return win, float(fallback_live_mid)
    return win, None


def _lookup_verifier_maturity_price(
    ref_1m: pd.DataFrame,
    resolve_ts: pd.Timestamp,
    fallback_live_mid: float | None,
    now_ts: pd.Timestamp,
) -> float | None:
    """Lookup independent verifier (Binance/Bybit) 1m close matching resolve_ts."""
    if ref_1m is not None and not ref_1m.empty:
        r = ref_1m.copy()
        r["timestamp"] = pd.to_datetime(r["timestamp"], utc=True)
        r["bar_close_utc"] = r["timestamp"] + pd.Timedelta(minutes=1)
        cand = r[r["bar_close_utc"] <= resolve_ts].sort_values("bar_close_utc")
        if not cand.empty and abs((resolve_ts - cand["bar_close_utc"].iloc[-1]).total_seconds()) <= 180.0:
            return float(cand["close"].iloc[-1])
    if fallback_live_mid is not None and abs((now_ts - resolve_ts).total_seconds()) <= 90.0:
        return float(fallback_live_mid)
    return None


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
        }
        for ts, r in sorted(rows.items())
        if (int(r[8]) if len(r) > 8 else 1) == 1
    ]
    return pd.DataFrame(recs)


def run_paper_cycle(
    cfg: AppConfig | None = None,
    horizons: tuple[str, ...] = ("15m", "4h", "12h"),
    offline_replay_safe: bool = False,
    freeze_new_predictions: bool = True,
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

    # Load OKX swap ctVal specs for accurate orderbook depth checks
    specs_path = core_dir / "specs" / "okx_instrument_specs.json"
    swap_specs = json.loads(specs_path.read_text(encoding="utf-8")).get("swap", {}) if specs_path.exists() else {}

    frozen_records: list[dict[str, Any]] = []
    reconciled_records: list[dict[str, Any]] = []
    live_quotes: dict[str, dict[str, Any]] = {}

    # Dynamically compute 1m candle lookback required to cover full SL/TP path of oldest live matured prediction
    now_pre = utc_now()
    matured_pending = [
        mp
        for mp in ledger.list_unreconciled_matured(as_of_utc=format_utc(now_pre), exclude_synthetic_test=True)
        if str(mp.get("model_version", "")) != "v1_test"
    ]
    required_1m_bars = 180
    for mp in matured_pending:
        age_mins = int((now_pre - to_utc(mp["frozen_at_utc"])).total_seconds() // 60) + 30
        required_1m_bars = max(required_1m_bars, min(1440, age_mins))

    if not offline_replay_safe:
        with OkxPublicClient() as okx, BinancePublicVerifier() as bn, BybitPublicVerifier() as bb:
            server_ms = okx.get_server_time_ms()
            for sym, ic in cfg.core_instruments.items():
                ct_val = float(swap_specs.get(ic.okx_swap, {}).get("ctVal", 1.0))
                ob = okx.get_orderbook(ic.okx_swap, sz=20)
                ob_q = analyze_orderbook_snapshot(ob, now_ms=server_ms, contract_multiplier=ct_val)
                okx_mid = float(ob_q.get("mid", float("nan")))
                bn_p = bn.get_perp_snapshot(ic.binance_perp)
                bb_p = bb.get_ticker_snapshot("linear", ic.bybit_perp)
                bn_mid = bn_p["mid"] if bn_p and np.isfinite(bn_p.get("mid", float("nan"))) else None
                bb_mid = bb_p["mid"] if bb_p and np.isfinite(bb_p.get("mid", float("nan"))) else None

                c_bn = compare_cross_exchange_prices(okx_mid, bn_mid)
                c_bb = compare_cross_exchange_prices(okx_mid, bb_mid)

                # Fetch fresh confirmed 1m (dynamically sized for 15m/4h/12h full SL/TP paths), 15m, and 1h candles
                c1m = okx.get_candles_paginated(ic.okx_swap, "1m", required_1m_bars, confirmed_only=True)
                # Sleep/restart catch-up: if any matured pending prediction predates recent c1m window (>24h gap),
                # fetch its targeted historical OKX 1m window so matured rows are NEVER permanently orphaned.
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
                            .drop_duplicates(subset=["ts_ms"])
                            .sort_values("timestamp")
                            .reset_index(drop=True)
                        )
                c15 = okx.get_candles_paginated(ic.okx_swap, "15m", 320, confirmed_only=True) if freeze_new_predictions else pd.DataFrame()
                s15 = okx.get_candles_paginated(ic.okx_spot, "15m", 320, confirmed_only=True) if freeze_new_predictions else pd.DataFrame()
                c1h = okx.get_candles_paginated(ic.okx_swap, "1H", 320, confirmed_only=True) if freeze_new_predictions else pd.DataFrame()
                s1h = okx.get_candles_paginated(ic.okx_spot, "1H", 320, confirmed_only=True) if freeze_new_predictions else pd.DataFrame()

                # Fetch independent 1m verifier klines for exact maturity cross-check
                bn_1m = bn.get_perp_klines(ic.binance_perp, interval="1m", limit=min(1000, required_1m_bars))
                bb_1m = bb.get_klines("linear", ic.bybit_perp, interval="1", limit=min(1000, required_1m_bars))

                # Live refresh of confirmed derivatives feeds so daemon cycles NEVER go stale or skew 15m features
                f_cur = okx.get_funding_rate_current(ic.okx_swap)
                f_rate = float(f_cur["fundingRate"]) if f_cur.get("fundingRate") else 0.0
                f_hist = okx.get_funding_rate_history(ic.okx_swap, target_records=100)
                oi_live = okx.get_open_interest_history(ic.okx_swap, period="1H", target_bars=200, confirmed_only=True) if freeze_new_predictions else pd.DataFrame()
                st_1h_live = okx.get_taker_volume_spot(ic.base, period="1H", target_bars=200, confirmed_only=True) if freeze_new_predictions else pd.DataFrame()
                pt_1h_live = okx.get_taker_volume_contract(ic.okx_swap, period="1H", target_bars=200, confirmed_only=True) if freeze_new_predictions else pd.DataFrame()
                st_5m_live = okx.get_taker_volume_spot(ic.base, period="5m", target_bars=200, confirmed_only=True) if freeze_new_predictions else pd.DataFrame()
                pt_5m_live = okx.get_taker_volume_contract(ic.okx_swap, period="5m", target_bars=200, confirmed_only=True) if freeze_new_predictions else pd.DataFrame()

                dq_status = "PASS"
                if ob_q.get("status") == "FAIL" or c_bn.get("status") == "HALT" or c_bb.get("status") == "HALT":
                    dq_status = "FAIL"
                elif ob_q.get("status") == "WARN" or c_bn.get("status") == "WARN" or c_bb.get("status") == "WARN":
                    dq_status = "WARN"

                live_quotes[sym] = {
                    "okx_mid": okx_mid,
                    "okx_bid": ob_q.get("best_bid"),
                    "okx_ask": ob_q.get("best_ask"),
                    "okx_spread_bps": ob_q.get("spread_bps"),
                    "okx_imbalance_top20": ob_q.get("imbalance_top20"),
                    "binance_mid": bn_mid,
                    "bybit_mid": bb_mid,
                    "binance_cmp": c_bn,
                    "bybit_cmp": c_bb,
                    "dq_status": dq_status,
                    "funding_rate_now": f_rate,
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
            px = float(c15["close"].iloc[-1])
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
                "funding_rate_now": 0.0,
                "funding_hist": None,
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

    # 1. Reconcile matured prospective predictions using STRICT [ceil_1m(frozen), resolve_after_utc] 1m bars
    now_dt = utc_now()
    now_ts = pd.Timestamp(now_dt)
    now_iso = format_utc(now_dt)

    for pred in ledger.list_unreconciled_matured(as_of_utc=now_iso, exclude_synthetic_test=True):
        if str(pred.get("model_version", "")) == "v1_test":
            # Never reconcile synthetic test-contamination rows annotated for exclusion
            continue
        sym = pred["symbol"]
        q = live_quotes.get(sym)
        # Refuse to write immutable outcome if live data quality is FAIL
        if not q or not np.isfinite(q["okx_mid"]) or q["dq_status"] == "FAIL":
            continue

        frozen_ts = pd.Timestamp(to_utc(pred["frozen_at_utc"]))
        resolve_ts = pd.Timestamp(to_utc(pred["resolve_after_utc"]))

        win, maturity_px = _reconcile_price_from_1m_window(
            candles_1m=q["candles_1m"],
            frozen_ts=frozen_ts,
            resolve_ts=resolve_ts,
            fallback_live_mid=float(q["okx_mid"]) if not offline_replay_safe else None,
            now_ts=now_ts,
        )
        if maturity_px is None or not np.isfinite(maturity_px):
            # Do not reconcile with delayed/stale prices if maturity candle is outside our 1m fetch window
            continue

        bn_mat_px = _lookup_verifier_maturity_price(q["bn_1m"], resolve_ts, q["binance_mid"], now_ts)
        bb_mat_px = _lookup_verifier_maturity_price(q["bb_1m"], resolve_ts, q["bybit_mid"], now_ts)
        c_bn_mat = compare_cross_exchange_prices(maturity_px, bn_mat_px)
        c_bb_mat = compare_cross_exchange_prices(maturity_px, bb_mat_px)
        if c_bn_mat.get("status") == "HALT" or c_bb_mat.get("status") == "HALT":
            continue

        entry_px = float(pred["observed_price_okx"])
        direction = pred["direction"]
        exit_reason = "HORIZON_EXPIRED"
        sim_exit = maturity_px
        sl_px = float(pred["invalidation_price"])
        tp_px = float(pred["take_profit_price"])

        if direction in ("LONG", "SHORT"):
            # Require full path coverage from ceil_1m(frozen_ts) for actionable SL/TP path checks
            if win.empty or win["timestamp"].min() > (frozen_ts.ceil("1min") + pd.Timedelta(minutes=2)):
                continue
            for _, r in win.iterrows():
                hi, lo = float(r["high"]), float(r["low"])
                if direction == "LONG":
                    if lo <= sl_px:
                        exit_reason = "STOP_LOSS_HIT"
                        sim_exit = sl_px
                        break
                    if hi >= tp_px:
                        exit_reason = "TAKE_PROFIT_HIT"
                        sim_exit = tp_px
                        break
                else:
                    if hi >= sl_px:
                        exit_reason = "STOP_LOSS_HIT"
                        sim_exit = sl_px
                        break
                    if lo <= tp_px:
                        exit_reason = "TAKE_PROFIT_HIT"
                        sim_exit = tp_px
                        break

        # Compute funding realized during (frozen_ts, resolve_ts]
        realized_funding_rate = 0.0
        fh = q.get("funding_hist")
        if fh is not None and not fh.empty:
            f_win = fh[(fh["timestamp"] > frozen_ts) & (fh["timestamp"] <= resolve_ts)]
            if not f_win.empty:
                realized_funding_rate = float(f_win["funding_rate"].sum())

        # Load model's configured round-trip cost estimate cleanly
        art_p = models_dir / f"model_{sym}_{pred['horizon']}.joblib"
        rt_cost = 0.0014
        if art_p.exists():
            try:
                rt_cost = float(joblib.load(art_p).get("round_trip_cost_est", 0.0014))
            except Exception:
                pass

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
            p_up = float(json.loads(pred["payload_json"]).get("rationale", {}).get("p_up_calibrated", 0.5))
            dir_ok = 1 if ((p_up >= 0.5 and maturity_px > entry_px) or (p_up < 0.5 and maturity_px <= entry_px)) else 0
            pnl_10k = 0.0

        diffs = [d for d in (c_bn_mat.get("diff_bps"), c_bb_mat.get("diff_bps")) if d is not None]
        note_str = (
            "OFFLINE_REPLAY_UNVERIFIED (local cached bars only)"
            if offline_replay_safe
            else f"Reconciled via strict confirmed 1m bars [{frozen_ts.ceil('1min').isoformat()}..{resolve_ts.isoformat()}] on OKX + Binance/Bybit"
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
    for sym in (cfg.core_instruments if freeze_new_predictions else ()):
        q = live_quotes[sym]
        if not np.isfinite(q["okx_mid"]):
            continue
        obs_px = float(q["okx_mid"])
        funding_df = q["funding_hist"] if (q["funding_hist"] is not None and not q["funding_hist"].empty) else (
            pd.read_parquet(core_dir / "derivatives" / f"{sym}_funding_8h.parquet")
            if (core_dir / "derivatives" / f"{sym}_funding_8h.parquet").exists()
            else None
        )
        oi_df = q["oi_1h"] if (q["oi_1h"] is not None and not q["oi_1h"].empty) else (
            pd.read_parquet(core_dir / "derivatives" / f"{sym}_oi_1h.parquet")
            if (core_dir / "derivatives" / f"{sym}_oi_1h.parquet").exists()
            else None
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
            model_sha = hashlib.sha256(art_path.read_bytes()).hexdigest()
            bundle = joblib.load(art_path)
            tf = bundle["timeframe"]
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
            targets_ref = build_horizon_targets(df_f, horizon=horizon, timeframe=tf)
            latest_row = df_f.iloc[[-1]]
            tp_dist = np.array([float(targets_ref["tp_dist"].iloc[-1])])
            sl_dist = np.array([float(targets_ref["sl_dist"].iloc[-1])])

            families = bundle["artifacts"]["base_families"]
            ensemble = bundle["artifacts"]["ensemble"]
            fam_probs: dict[str, np.ndarray] = {}
            gb_preds: dict[str, np.ndarray] = {}
            for fname, fm in families.items():
                if isinstance(fm, GradientBoostedMLFamily):
                    gb_preds = fm.predict_all(latest_row)
                    fam_probs[fname] = gb_preds["p_dir"]
                else:
                    p_f, _ = fm.predict(latest_row)
                    fam_probs[fname] = p_f

            h_hours = HORIZON_MINUTES[horizon] / 60.0
            exp_funding = np.array([q["funding_rate_now"] * (h_hours / 8.0)])
            dec_df = ensemble.predict_and_decide(
                family_probs=fam_probs,
                gb_preds=gb_preds,
                tp_dist=tp_dist,
                sl_dist=sl_dist,
                round_trip_cost_rate=float(bundle["round_trip_cost_est"]),
                expected_funding_rate_long=exp_funding,
                min_net_ev=float(bundle["min_net_ev"]),
                min_prob_edge=0.52,
            )
            drow = dec_df.iloc[0]
            action = str(drow["action"]) if q["dq_status"] != "FAIL" else "NO_ACTION"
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

            frozen_dt = utc_now()
            resolve_dt = frozen_dt + timedelta(minutes=HORIZON_MINUTES[horizon])
            prob_contract = build_probability_contract(
                p_up=float(drow["p_up_calibrated"]),
                best_ev_side=best_side,
                actionable_decision=action,
                legacy_calibrated_prob=float(drow["decision_calibrated_prob"]),
            )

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
                    "data_quality_status": q["dq_status"],
                    "calibration_evidence": bundle.get("wf_oos_calibration_summary", {}),
                    "rationale": {
                        "decision_best_side": best_side,
                        "probability_contract": prob_contract,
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

    # On reconcile-only cycles, preserve prior latest live forecasts so notification consumers do not lose them
    report_path = paper_dir / "latest_paper_cycle_report.json"
    out_frozen = frozen_records
    out_frozen_v2 = [normalize_v1_prediction_record(r) for r in frozen_records]
    if not freeze_new_predictions and not out_frozen and report_path.is_file():
        try:
            prev_rep = json.loads(report_path.read_text(encoding="utf-8"))
            ann_excl_ids = ledger._load_annotation_excluded_ids()
            out_frozen = [
                r
                for r in prev_rep.get("latest_frozen_predictions", [])
                if str(r.get("model_version", "")) != "v1_test" and str(r.get("prediction_id", "")) not in ann_excl_ids
            ]
            out_frozen_v2 = [normalize_v1_prediction_record(r) for r in out_frozen]
        except Exception:
            pass

    cycle_report = {
        "cycle_at_utc": utc_now_iso(),
        "operation_mode": "PAPER_RESEARCH_ONLY",
        "reconcile_only_cycle": not freeze_new_predictions,
        "frozen_count": len(frozen_records),
        "reconciled_count": len(reconciled_records),
        "intelligence_freshness": intel_freshness,
        "ledger_integrity": integrity,
        "prospective_performance": perf,
        "latest_frozen_predictions": out_frozen,
        "latest_frozen_predictions_v2": out_frozen_v2,
        "latest_reconciled_outcomes": reconciled_records,
    }
    _atomic_write_json(report_path, cycle_report)
    return cycle_report

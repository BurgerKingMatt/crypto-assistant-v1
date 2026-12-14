"""Phase 1 full market data ingestion orchestrator (OKX primary + Binance/Bybit verifiers)."""

from __future__ import annotations

import json
import time
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from crypto_assistant_v1.config import AppConfig, format_beijing, load_config, utc_now_iso
from crypto_assistant_v1.data.okx_client import OkxPublicClient
from crypto_assistant_v1.data.quality import (
    analyze_orderbook_snapshot,
    compare_cross_exchange_prices,
    compare_kline_series,
    validate_ohlcv,
)
from crypto_assistant_v1.data.verifiers import BinancePublicVerifier, BybitPublicVerifier
from crypto_assistant_v1.safety import assert_safety_contract, assert_workspace_path


def compute_realized_volatility_summary(df_1h: pd.DataFrame) -> dict[str, Any]:
    """Compute genuine historical realized volatility (Close-to-Close and Garman-Klass)."""
    if df_1h.empty or len(df_1h) < 48:
        return {"available": False}
    close = df_1h["close"].astype(float)
    log_ret = np.log(close / close.shift(1)).dropna()

    # Annualization for 1h crypto bars (24 * 365 = 8760 hours/year)
    ann = np.sqrt(8760.0)
    rv_24h = float(log_ret.iloc[-24:].std(ddof=1) * ann) if len(log_ret) >= 24 else float("nan")
    rv_7d = float(log_ret.iloc[-168:].std(ddof=1) * ann) if len(log_ret) >= 168 else float("nan")
    rv_30d = float(log_ret.iloc[-720:].std(ddof=1) * ann) if len(log_ret) >= 720 else float("nan")

    # Garman-Klass hourly estimator
    hl = np.log(df_1h["high"] / df_1h["low"])
    co = np.log(df_1h["close"] / df_1h["open"])
    gk_var = 0.5 * (hl ** 2) - (2.0 * np.log(2.0) - 1.0) * (co ** 2)
    gk_30d = float(np.sqrt(np.maximum(gk_var.iloc[-720:].mean(), 0.0)) * ann) if len(gk_var) >= 720 else float("nan")

    return {
        "available": True,
        "rv_24h_ann": round(rv_24h, 6),
        "rv_7d_ann": round(rv_7d, 6),
        "rv_30d_ann": round(rv_30d, 6),
        "garman_klass_30d_ann": round(gk_30d, 6),
    }


def summarize_options_iv(opt_rows: list[dict[str, Any]], spot_price: float) -> dict[str, Any]:
    """Extract genuine implied volatility metrics from OKX live options summary."""
    if not opt_rows or not np.isfinite(spot_price) or spot_price <= 0:
        return {
            "available": False,
            "reason": "no_okx_options_listed_for_underlying",
            "fabricated": False,
        }

    mark_vols: list[float] = []
    atm_vols: list[float] = []
    call_vols: list[float] = []
    put_vols: list[float] = []

    for r in opt_rows:
        mv_str = r.get("markVol")
        if not mv_str:
            continue
        mv = float(mv_str)
        if mv <= 0 or mv > 5.0:
            continue
        mark_vols.append(mv)
        inst_id = str(r.get("instId", ""))
        parts = inst_id.split("-")
        # Format: BTC-USD-261225-90000-C
        if len(parts) >= 5:
            try:
                strike = float(parts[3])
                opt_type = parts[4].upper()
                moneyness = abs(strike - spot_price) / spot_price
                if moneyness <= 0.05:
                    atm_vols.append(mv)
                if opt_type == "C":
                    call_vols.append(mv)
                elif opt_type == "P":
                    put_vols.append(mv)
            except ValueError:
                pass

    if not mark_vols:
        return {"available": False, "reason": "no_valid_markVol_quotes", "fabricated": False}

    return {
        "available": True,
        "fabricated": False,
        "contracts_quoted": len(mark_vols),
        "median_mark_iv": round(float(np.median(mark_vols)), 6),
        "atm_median_iv": round(float(np.median(atm_vols)), 6) if atm_vols else None,
        "call_median_iv": round(float(np.median(call_vols)), 6) if call_vols else None,
        "put_median_iv": round(float(np.median(put_vols)), 6) if put_vols else None,
        "put_call_iv_skew": (
            round(float(np.median(put_vols) - np.median(call_vols)), 6)
            if put_vols and call_vols
            else None
        ),
    }


def run_phase1_ingestion(cfg: AppConfig | None = None) -> dict[str, Any]:
    """Execute complete Phase 1 public market data collection and multi-exchange verification."""
    assert_safety_contract()
    cfg = cfg or load_config()

    core_dir = assert_workspace_path(cfg.data_dir / "core")
    ohlcv_dir = core_dir / "ohlcv"
    deriv_dir = core_dir / "derivatives"
    ob_dir = core_dir / "orderbooks"
    spec_dir = core_dir / "specs"
    verif_dir = core_dir / "verification"
    for d in (ohlcv_dir, deriv_dir, ob_dir, spec_dir, verif_dir):
        d.mkdir(parents=True, exist_ok=True)

    tf_cfg = cfg.data_collection["timeframes"]
    ob_depth = int(cfg.data_collection.get("orderbook_depth", 50))
    stale_sec = float(cfg.data_collection.get("stale_quote_threshold_seconds", 120))
    warn_bps = float(cfg.data_collection.get("cross_exchange_divergence_warn_bps", 25.0))
    halt_bps = float(cfg.data_collection.get("cross_exchange_divergence_halt_bps", 75.0))

    summary: dict[str, Any] = {
        "phase": "PHASE_1_MARKET_DATA",
        "ingested_at_utc": utc_now_iso(),
        "ingested_at_beijing": format_beijing(utc_now_iso()),
        "primary_exchange": "okx",
        "verification_exchanges": ["binance", "bybit"],
        "no_fabricated_orderbook_or_heatmap": True,
        "fee_schedule": cfg.fee_schedule.model_dump(),
        "instruments": {},
        "cross_exchange_verification": {},
        "quality_summary": {},
    }

    with (
        OkxPublicClient(
            timeout_seconds=float(cfg.data_collection.get("request_timeout_seconds", 20.0)),
            min_interval_seconds=float(cfg.data_collection.get("min_request_interval_seconds", 0.12)),
        ) as okx,
        BinancePublicVerifier() as binance,
        BybitPublicVerifier() as bybit,
    ):
        server_time_ms = okx.get_server_time_ms()
        clock_offset_ms = server_time_ms - int(time.time() * 1000)

        def _now_exchange_ms() -> int:
            return int(time.time() * 1000) + clock_offset_ms

        summary["okx_server_time_ms"] = server_time_ms
        summary["okx_clock_offset_ms"] = clock_offset_ms
        summary["okx_server_time_utc"] = pd.to_datetime(server_time_ms, unit="ms", utc=True).isoformat()

        # 1. Official OKX instrument specifications & position tiers (exact maintenance margin schedules)
        spot_specs = okx.get_instruments("SPOT")
        swap_specs = okx.get_instruments("SWAP")
        wanted_spot = {ic.okx_spot for ic in cfg.core_instruments.values()}
        wanted_swap = {ic.okx_swap for ic in cfg.core_instruments.values()}

        filtered_specs = {
            "spot": {s["instId"]: s for s in spot_specs if s.get("instId") in wanted_spot},
            "swap": {s["instId"]: s for s in swap_specs if s.get("instId") in wanted_swap},
            "position_tiers": {},
            "fee_schedule": cfg.fee_schedule.model_dump(),
        }
        for sym, ic in cfg.core_instruments.items():
            tiers_iso = okx.get_position_tiers("SWAP", "isolated", ic.okx_uly)
            tiers_cross = okx.get_position_tiers("SWAP", "cross", ic.okx_uly)
            filtered_specs["position_tiers"][sym] = {
                "isolated": tiers_iso,
                "cross": tiers_cross,
            }
        (spec_dir / "okx_instrument_specs.json").write_text(
            json.dumps(filtered_specs, indent=2, ensure_ascii=False), encoding="utf-8"
        )

        # 2. Per-asset ingestion (BTC, ETH, SOL — Spot + Perpetual)
        for sym, ic in cfg.core_instruments.items():
            asset_report: dict[str, Any] = {
                "okx_spot": ic.okx_spot,
                "okx_swap": ic.okx_swap,
                "ohlcv": {},
                "orderbooks": {},
                "derivatives": {},
                "volatility": {},
            }

            # 2a. OHLCV across all 6 timeframes (1m, 5m, 15m, 1h, 4h, 1d) for Spot & Swap
            df_spot_1h = pd.DataFrame()
            df_swap_1h = pd.DataFrame()
            for tf_name, tf_spec in tf_cfg.items():
                okx_bar = tf_spec["okx_bar"]
                target_bars = int(tf_spec["target_bars"])
                for market_kind, inst_id in (("spot", ic.okx_spot), ("swap", ic.okx_swap)):
                    df = okx.get_candles_paginated(inst_id, okx_bar, target_bars, confirmed_only=True)
                    out_pq = ohlcv_dir / f"{sym}_{market_kind}_{tf_name}.parquet"
                    df.to_parquet(out_pq, index=False)
                    q = validate_ohlcv(df, tf_name, server_time_ms=_now_exchange_ms())
                    asset_report["ohlcv"][f"{market_kind}_{tf_name}"] = q
                    if tf_name == "1h" and market_kind == "spot":
                        df_spot_1h = df
                    elif tf_name == "1h" and market_kind == "swap":
                        df_swap_1h = df

            # 2b. Mark price & Index price 1h candles (for genuine basis & mark-index divergence)
            mark_1h = okx.get_mark_or_index_candles_paginated(ic.okx_swap, "1H", int(tf_cfg["1h"]["target_bars"]), kind="mark")
            index_1h = okx.get_mark_or_index_candles_paginated(ic.okx_uly, "1H", int(tf_cfg["1h"]["target_bars"]), kind="index")
            if not mark_1h.empty:
                mark_1h.to_parquet(deriv_dir / f"{sym}_mark_1h.parquet", index=False)
            if not index_1h.empty:
                index_1h.to_parquet(deriv_dir / f"{sym}_index_1h.parquet", index=False)

            # Build genuine basis & mark/index divergence table on 1h
            basis_df = pd.DataFrame()
            if not df_spot_1h.empty and not df_swap_1h.empty:
                basis_df = pd.merge(
                    df_spot_1h[["timestamp", "ts_ms", "close"]].rename(columns={"close": "spot_close"}),
                    df_swap_1h[["ts_ms", "close"]].rename(columns={"close": "perp_close"}),
                    on="ts_ms",
                    how="inner",
                )
                if not mark_1h.empty:
                    basis_df = basis_df.merge(mark_1h[["ts_ms", "mark_close"]], on="ts_ms", how="left")
                if not index_1h.empty:
                    basis_df = basis_df.merge(index_1h[["ts_ms", "index_close"]], on="ts_ms", how="left")
                basis_df["perp_spot_basis_bps"] = (
                    (basis_df["perp_close"] - basis_df["spot_close"]) / basis_df["spot_close"] * 10000.0
                )
                if "mark_close" in basis_df.columns and "index_close" in basis_df.columns:
                    basis_df["mark_index_div_bps"] = (
                        (basis_df["mark_close"] - basis_df["index_close"]) / basis_df["index_close"] * 10000.0
                    )
                basis_df.to_parquet(deriv_dir / f"{sym}_basis_1h.parquet", index=False)
                asset_report["derivatives"]["basis_1h"] = {
                    "rows": int(len(basis_df)),
                    "latest_perp_spot_basis_bps": round(float(basis_df["perp_spot_basis_bps"].iloc[-1]), 4),
                    "latest_mark_index_div_bps": (
                        round(float(basis_df["mark_index_div_bps"].dropna().iloc[-1]), 4)
                        if "mark_index_div_bps" in basis_df.columns and basis_df["mark_index_div_bps"].notna().any()
                        else None
                    ),
                }

            # 2c. Live Order Book snapshots & Order Book Imbalance (Spot & Swap — NEVER invent historical books)
            spot_ob = okx.get_orderbook(ic.okx_spot, sz=ob_depth)
            spot_ob_now_ms = _now_exchange_ms()
            swap_ob = okx.get_orderbook(ic.okx_swap, sz=ob_depth)
            swap_ob_now_ms = _now_exchange_ms()
            swap_ct_val = float(filtered_specs["swap"].get(ic.okx_swap, {}).get("ctVal", 1.0))
            spot_ob_q = analyze_orderbook_snapshot(
                spot_ob, now_ms=spot_ob_now_ms, stale_threshold_seconds=stale_sec, contract_multiplier=1.0
            )
            swap_ob_q = analyze_orderbook_snapshot(
                swap_ob, now_ms=swap_ob_now_ms, stale_threshold_seconds=stale_sec, contract_multiplier=swap_ct_val
            )
            asset_report["orderbooks"]["spot"] = spot_ob_q
            asset_report["orderbooks"]["swap"] = swap_ob_q
            (ob_dir / f"{sym}_orderbook_snapshot.json").write_text(
                json.dumps(
                    {
                        "captured_at_utc": utc_now_iso(),
                        "historical_orderbook_fabricated": False,
                        "spot_raw": spot_ob,
                        "swap_raw": swap_ob,
                        "spot_metrics": spot_ob_q,
                        "swap_metrics": swap_ob_q,
                    },
                    indent=2,
                ),
                encoding="utf-8",
            )

            # 2d. Genuine Taker Buy/Sell Volume & Cumulative Volume Delta (Spot + Swap)
            spot_taker_1h = okx.get_taker_volume_spot(ic.base, period="1H", target_bars=2500)
            perp_taker_1h = okx.get_taker_volume_contract(ic.okx_swap, period="1H", target_bars=2500)
            spot_taker_15m = okx.get_taker_volume_spot(ic.base, period="5m", target_bars=1500)
            perp_taker_15m = okx.get_taker_volume_contract(ic.okx_swap, period="5m", target_bars=1500)

            if not spot_taker_1h.empty:
                spot_taker_1h.to_parquet(deriv_dir / f"{sym}_spot_taker_1h.parquet", index=False)
            if not perp_taker_1h.empty:
                perp_taker_1h.to_parquet(deriv_dir / f"{sym}_perp_taker_1h.parquet", index=False)
            if not spot_taker_15m.empty:
                spot_taker_15m.to_parquet(deriv_dir / f"{sym}_spot_taker_5m.parquet", index=False)
            if not perp_taker_15m.empty:
                perp_taker_15m.to_parquet(deriv_dir / f"{sym}_perp_taker_5m.parquet", index=False)

            # Recent raw trades snapshot (for live CVD microstructure verification)
            recent_spot_trades = okx.get_recent_trades(ic.okx_spot, limit=500)
            recent_swap_trades = okx.get_recent_trades(ic.okx_swap, limit=500)
            (deriv_dir / f"{sym}_recent_trades.json").write_text(
                json.dumps(
                    {
                        "captured_at_utc": utc_now_iso(),
                        "spot_count": len(recent_spot_trades),
                        "swap_count": len(recent_swap_trades),
                        "spot_trades_sample": recent_spot_trades[:100],
                        "swap_trades_sample": recent_swap_trades[:100],
                    },
                    indent=2,
                ),
                encoding="utf-8",
            )

            asset_report["derivatives"]["taker_volume_cvd"] = {
                "spot_1h_rows": int(len(spot_taker_1h)),
                "perp_1h_rows": int(len(perp_taker_1h)),
                "spot_5m_rows": int(len(spot_taker_15m)),
                "perp_5m_rows": int(len(perp_taker_15m)),
                "recent_spot_trades": len(recent_spot_trades),
                "recent_swap_trades": len(recent_swap_trades),
            }

            # 2e. Open Interest (snapshot + history)
            oi_snap = okx.get_open_interest_snapshot("SWAP", ic.okx_swap)
            oi_hist_1h = okx.get_open_interest_history(ic.okx_swap, period="1H", target_bars=2500)
            if not oi_hist_1h.empty:
                oi_hist_1h.to_parquet(deriv_dir / f"{sym}_oi_1h.parquet", index=False)
            asset_report["derivatives"]["open_interest"] = {
                "snapshot": oi_snap,
                "history_1h_rows": int(len(oi_hist_1h)),
            }

            # 2f. Funding Rates (current + full 1+ year 8h history)
            funding_cur = okx.get_funding_rate_current(ic.okx_swap)
            funding_hist = okx.get_funding_rate_history(ic.okx_swap, target_records=1200)
            if not funding_hist.empty:
                funding_hist.to_parquet(deriv_dir / f"{sym}_funding_8h.parquet", index=False)
            asset_report["derivatives"]["funding_rate"] = {
                "current": funding_cur,
                "history_rows": int(len(funding_hist)),
                "history_start_utc": funding_hist["timestamp"].iloc[0].isoformat() if not funding_hist.empty else None,
                "history_end_utc": funding_hist["timestamp"].iloc[-1].isoformat() if not funding_hist.empty else None,
            }

            # 2g. Actual Executed Liquidation Records (NEVER invent liquidation heatmaps)
            liq_df = okx.get_liquidation_orders("SWAP", ic.okx_uly, max_pages=4)
            if not liq_df.empty:
                liq_df.to_parquet(deriv_dir / f"{sym}_liquidations.parquet", index=False)
            asset_report["derivatives"]["actual_liquidations"] = {
                "records_collected": int(len(liq_df)),
                "heatmap_fabricated": False,
            }

            # 2h. Historical Volatility & Options Implied Volatility
            hv = compute_realized_volatility_summary(df_spot_1h)
            opt_raw = okx.get_options_summary(ic.okx_opt_uly)
            spot_px = float(df_spot_1h["close"].iloc[-1]) if not df_spot_1h.empty else float("nan")
            iv = summarize_options_iv(opt_raw, spot_px)
            asset_report["volatility"] = {"historical_volatility": hv, "implied_volatility": iv}
            (deriv_dir / f"{sym}_volatility.json").write_text(
                json.dumps(asset_report["volatility"], indent=2), encoding="utf-8"
            )

            summary["instruments"][sym] = asset_report

            # 3. Independent Multi-Exchange Verification (Binance & Bybit)
            okx_spot_mid = float(spot_ob_q.get("mid", float("nan")))
            okx_swap_mid = float(swap_ob_q.get("mid", float("nan")))

            bn_spot = binance.get_spot_snapshot(ic.binance_spot)
            bn_perp = binance.get_perp_snapshot(ic.binance_perp)
            bn_spot_1h = binance.get_spot_klines(ic.binance_spot, interval="1h", limit=500)
            bn_perp_1h = binance.get_perp_klines(ic.binance_perp, interval="1h", limit=500)
            if not bn_spot_1h.empty:
                bn_spot_1h.to_parquet(verif_dir / f"{sym}_binance_spot_1h.parquet", index=False)
            if not bn_perp_1h.empty:
                bn_perp_1h.to_parquet(verif_dir / f"{sym}_binance_perp_1h.parquet", index=False)

            bb_spot = bybit.get_ticker_snapshot("spot", ic.bybit_spot)
            bb_perp = bybit.get_ticker_snapshot("linear", ic.bybit_perp)
            bb_spot_1h = bybit.get_klines("spot", ic.bybit_spot, interval="60", limit=500)
            bb_perp_1h = bybit.get_klines("linear", ic.bybit_perp, interval="60", limit=500)
            if not bb_spot_1h.empty:
                bb_spot_1h.to_parquet(verif_dir / f"{sym}_bybit_spot_1h.parquet", index=False)
            if not bb_perp_1h.empty:
                bb_perp_1h.to_parquet(verif_dir / f"{sym}_bybit_perp_1h.parquet", index=False)

            summary["cross_exchange_verification"][sym] = {
                "okx_spot_mid": okx_spot_mid,
                "okx_swap_mid": okx_swap_mid,
                "binance_spot_live": compare_cross_exchange_prices(
                    okx_spot_mid, bn_spot["mid"] if bn_spot else None, warn_bps, halt_bps
                ),
                "binance_perp_live": compare_cross_exchange_prices(
                    okx_swap_mid, bn_perp["mid"] if bn_perp else None, warn_bps, halt_bps
                ),
                "bybit_spot_live": compare_cross_exchange_prices(
                    okx_spot_mid, bb_spot["mid"] if bb_spot else None, warn_bps, halt_bps
                ),
                "bybit_perp_live": compare_cross_exchange_prices(
                    okx_swap_mid, bb_perp["mid"] if bb_perp else None, warn_bps, halt_bps
                ),
                "binance_spot_1h_history": compare_kline_series(df_spot_1h, bn_spot_1h, warn_bps),
                "binance_perp_1h_history": compare_kline_series(df_swap_1h, bn_perp_1h, warn_bps),
                "bybit_spot_1h_history": compare_kline_series(df_spot_1h, bb_spot_1h, warn_bps),
                "bybit_perp_1h_history": compare_kline_series(df_swap_1h, bb_perp_1h, warn_bps),
                "binance_perp_funding": bn_perp.get("funding_rate") if bn_perp else None,
                "bybit_perp_funding": bb_perp.get("funding_rate") if bb_perp else None,
                "okx_perp_funding": float(funding_cur["fundingRate"]) if funding_cur.get("fundingRate") else None,
            }

        # Aggregate API call audit log
        api_stats = {
            "okx_total_calls": len(okx.audit_log),
            "okx_errors": sum(1 for r in okx.audit_log if r.error is not None),
            "binance_total_calls": len(binance.status_log),
            "binance_ok_calls": sum(1 for r in binance.status_log if r.get("ok")),
            "bybit_total_calls": len(bybit.status_log),
            "bybit_ok_calls": sum(1 for r in bybit.status_log if r.get("ok")),
        }
        summary["api_audit_stats"] = api_stats

        # Save detailed API call logs for Phase 8 provenance audit
        (core_dir / "api_audit_log.json").write_text(
            json.dumps(
                {
                    "okx": [r.__dict__ for r in okx.audit_log],
                    "binance": binance.status_log,
                    "bybit": bybit.status_log,
                },
                indent=2,
            ),
            encoding="utf-8",
        )

    # Overall quality verdict
    ohlcv_statuses = [
        q["status"]
        for sym_rep in summary["instruments"].values()
        for q in sym_rep["ohlcv"].values()
    ]
    ob_statuses = [
        q["status"]
        for sym_rep in summary["instruments"].values()
        for q in sym_rep["orderbooks"].values()
    ]
    summary["quality_summary"] = {
        "ohlcv_tables_total": len(ohlcv_statuses),
        "ohlcv_pass": ohlcv_statuses.count("PASS"),
        "ohlcv_warn": ohlcv_statuses.count("WARN"),
        "ohlcv_fail": ohlcv_statuses.count("FAIL"),
        "orderbooks_total": len(ob_statuses),
        "orderbooks_pass": ob_statuses.count("PASS"),
        "orderbooks_fail": ob_statuses.count("FAIL"),
        "overall_status": "FAIL" if ("FAIL" in ohlcv_statuses or "FAIL" in ob_statuses) else "PASS",
    }

    (core_dir / "quality_report.json").write_text(
        json.dumps(summary, indent=2, ensure_ascii=False), encoding="utf-8"
    )
    return summary

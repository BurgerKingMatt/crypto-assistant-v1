#!/usr/bin/env python3
"""Clean Phase 1 artifacts (ctVal orderbooks, confirmed-only rubik bars) and supplement pre-95d funding via Binance."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from crypto_assistant_v1.config import load_config, to_utc
from crypto_assistant_v1.data.quality import analyze_orderbook_snapshot, validate_ohlcv
from crypto_assistant_v1.data.verifiers import BinancePublicVerifier
from crypto_assistant_v1.safety import assert_safety_contract


def main() -> None:
    assert_safety_contract()
    cfg = load_config()
    core = cfg.data_dir / "core"
    deriv = core / "derivatives"
    specs = json.loads((core / "specs" / "okx_instrument_specs.json").read_text(encoding="utf-8"))
    rep = json.loads((core / "quality_report.json").read_text(encoding="utf-8"))
    log = json.loads((core / "api_audit_log.json").read_text(encoding="utf-8"))
    end_utc_ms = int(to_utc(log["okx"][-1]["timestamp_utc"]).timestamp() * 1000)

    # 1. Re-validate all 36 OHLCV tables with tightened confirmed-bar check & fix SWAP orderbook ctVal depths
    for sym, ic in cfg.core_instruments.items():
        d = rep["instruments"][sym]
        for k in list(d["ohlcv"].keys()):
            market, tf = k.split("_")
            df = pd.read_parquet(core / "ohlcv" / f"{sym}_{market}_{tf}.parquet")
            d["ohlcv"][k] = validate_ohlcv(df, tf, server_time_ms=end_utc_ms)

        ob_path = core / "orderbooks" / f"{sym}_orderbook_snapshot.json"
        ob_doc = json.loads(ob_path.read_text(encoding="utf-8"))
        cap_ms = int(to_utc(ob_doc["captured_at_utc"]).timestamp() * 1000)
        swap_ct_val = float(specs["swap"].get(ic.okx_swap, {}).get("ctVal", 1.0))
        d["orderbooks"]["spot"] = analyze_orderbook_snapshot(
            ob_doc["spot_raw"], now_ms=cap_ms, contract_multiplier=1.0
        )
        d["orderbooks"]["swap"] = analyze_orderbook_snapshot(
            ob_doc["swap_raw"], now_ms=cap_ms, contract_multiplier=swap_ct_val
        )
        ob_doc["spot_metrics"] = d["orderbooks"]["spot"]
        ob_doc["swap_metrics"] = d["orderbooks"]["swap"]
        ob_doc["swap_ct_val_applied"] = swap_ct_val
        ob_path.write_text(json.dumps(ob_doc, indent=2), encoding="utf-8")

        # 2. Strip any ongoing unconfirmed trailing rubik bars (`ts_ms + period_ms > end_utc_ms`)
        for fname, period_ms in (
            (f"{sym}_oi_1h.parquet", 3_600_000),
            (f"{sym}_spot_taker_1h.parquet", 3_600_000),
            (f"{sym}_perp_taker_1h.parquet", 3_600_000),
            (f"{sym}_spot_taker_5m.parquet", 300_000),
            (f"{sym}_perp_taker_5m.parquet", 300_000),
        ):
            p = deriv / fname
            if not p.exists():
                continue
            df_r = pd.read_parquet(p)
            if "ts_ms" in df_r.columns and not df_r.empty:
                before = len(df_r)
                df_r = df_r[(df_r["ts_ms"] + period_ms) <= end_utc_ms].reset_index(drop=True)
                if "spot_taker_delta" in df_r.columns:
                    df_r["spot_cvd"] = df_r["spot_taker_delta"].cumsum()
                if "perp_taker_delta" in df_r.columns:
                    df_r["perp_cvd"] = df_r["perp_taker_delta"].cumsum()
                if len(df_r) != before:
                    df_r.to_parquet(p, index=False)

    # 3. Supplement OKX 95-day funding history with verified public Binance Futures 8h funding back to 365 days ago
    funding_backfill_report: dict[str, Any] = {}
    with BinancePublicVerifier() as bn:
        for sym, ic in cfg.core_instruments.items():
            okx_f = pd.read_parquet(deriv / f"{sym}_funding_8h.parquet")
            okx_f["funding_source"] = "okx_public"
            ohlcv_1h = pd.read_parquet(core / "ohlcv" / f"{sym}_swap_1h.parquet")
            start_ms = int(ohlcv_1h["ts_ms"].min()) - 8 * 3_600_000

            bn_f1 = bn.get_perp_funding_history(ic.binance_perp, start_time_ms=start_ms, limit=1000)
            bn_f2 = pd.DataFrame()
            if not bn_f1.empty:
                last_bn_ms = int(bn_f1["ts_ms"].max()) + 1000
                bn_f2 = bn.get_perp_funding_history(ic.binance_perp, start_time_ms=last_bn_ms, limit=1000)
            bn_all = (
                pd.concat([bn_f1, bn_f2], ignore_index=True)
                .drop_duplicates(subset=["ts_ms"])
                .sort_values("ts_ms")
                .reset_index(drop=True)
                if not bn_f1.empty
                else pd.DataFrame()
            )

            overlap_stats: dict[str, Any] = {"overlap_records": 0}
            if not bn_all.empty:
                ov = pd.merge(
                    okx_f[["ts_ms", "funding_rate"]].rename(columns={"funding_rate": "okx_fr"}),
                    bn_all[["ts_ms", "funding_rate"]].rename(columns={"funding_rate": "bn_fr"}),
                    on="ts_ms",
                    how="inner",
                )
                if not ov.empty:
                    diff_bps = (ov["okx_fr"] - ov["bn_fr"]).abs() * 10000.0
                    overlap_stats = {
                        "overlap_records": int(len(ov)),
                        "median_abs_diff_bps": round(float(diff_bps.median()), 4),
                        "p95_abs_diff_bps": round(float(diff_bps.quantile(0.95)), 4),
                        "corr": round(float(ov["okx_fr"].corr(ov["bn_fr"])), 4),
                    }

                # Strictly prefer OKX on all timestamps where OKX exists; backfill ONLY pre-OKX history from Binance
                okx_earliest_ms = int(okx_f["ts_ms"].min())
                bn_pre = bn_all[bn_all["ts_ms"] < okx_earliest_ms].copy()
                comb = (
                    pd.concat([bn_pre, okx_f], ignore_index=True)
                    .drop_duplicates(subset=["ts_ms"], keep="last")
                    .sort_values("ts_ms")
                    .reset_index(drop=True)
                )
                comb.to_parquet(deriv / f"{sym}_funding_8h_combined.parquet", index=False)
                funding_backfill_report[sym] = {
                    "okx_records": int(len(okx_f)),
                    "binance_backfill_pre_okx_records": int(len(bn_pre)),
                    "combined_records": int(len(comb)),
                    "combined_start_utc": comb["timestamp"].iloc[0].isoformat(),
                    "combined_end_utc": comb["timestamp"].iloc[-1].isoformat(),
                    "okx_vs_binance_overlap": overlap_stats,
                }
            else:
                funding_backfill_report[sym] = {"okx_records": int(len(okx_f)), "binance_backfill_available": False}

    rep["funding_historical_backfill_provenance"] = funding_backfill_report
    ohlcv_st = [q["status"] for s in rep["instruments"].values() for q in s["ohlcv"].values()]
    ob_st = [q["status"] for s in rep["instruments"].values() for q in s["orderbooks"].values()]
    rep["quality_summary"] = {
        "ohlcv_tables_total": len(ohlcv_st),
        "ohlcv_pass": ohlcv_st.count("PASS"),
        "ohlcv_warn": ohlcv_st.count("WARN"),
        "ohlcv_fail": ohlcv_st.count("FAIL"),
        "orderbooks_total": len(ob_st),
        "orderbooks_pass": ob_st.count("PASS"),
        "orderbooks_warn": ob_st.count("WARN"),
        "orderbooks_fail": ob_st.count("FAIL"),
        "overall_status": "FAIL" if ("FAIL" in ohlcv_st or "FAIL" in ob_st) else "PASS",
    }
    (core / "quality_report.json").write_text(json.dumps(rep, indent=2, ensure_ascii=False), encoding="utf-8")
    print(json.dumps({"quality_summary": rep["quality_summary"], "funding_backfill": funding_backfill_report}, indent=2))


if __name__ == "__main__":
    main()

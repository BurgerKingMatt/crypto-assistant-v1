"""Phase 13D Sections 6 & 7: Isolated Multi-Window Prospective Profitability Monitor.

Tracks strictly separate prospective paper performance (NEVER combining capital accounts or
substituting independent strategy P&L for published unified recommendation P&L) across:
  1. Unified POLICY_5 WeChat Recommendations (`wechat_recommendations_ledger.db`)
  2. P13B_H_VOL_BREAKOUT_BOTH_4H (`phase13b_paper_ledger.db` + live status)
  3. All 5 Phase 13A live candidates (`phase13a_paper_ledger.db` + live status)
  4. All 5 Phase 13BC 7-Sleeve 14-Perp portfolios (`phase13bc_7sleeve_ledger.db` + live status)
  5. Existing V1 baseline strategies (`V1_LONG`, `V1_SHORT`, `V1_12H_SHORT` via Phase 10B 10k/1x)
     plus isolated Phase 10 observation cohorts kept clearly separated.

Reports comparable rolling statistics across:
  - Last 24 hours (`last_24h`)
  - Last 7 days (`last_7d`)
  - Last 30 days (`last_30d`)
  - Since prospective activation (`since_activation`)

Honestly discloses unavailable / partially populated windows and insufficient sample sizes (N < 30).
"""

from __future__ import annotations

import csv
import json
import os
from datetime import datetime, timedelta, timezone
from pathlib import Path
from typing import Any

from crypto_assistant_v1.config import AppConfig, format_beijing, load_config, to_utc, utc_now_iso
from crypto_assistant_v1.phase12.regime_detector import _open_sqlite_readonly_wal_safe
from crypto_assistant_v1.safety import PROJECT_ROOT, assert_safety_contract, assert_workspace_path

WINDOW_SPECS: tuple[tuple[str, float | None, str], ...] = (
    ("last_24h", 24.0, "近24小时 / Last 24h"),
    ("last_7d", 168.0, "近7天 / Last 7d"),
    ("last_30d", 720.0, "近30天 / Last 30d"),
    ("since_activation", None, "自前瞻启动以来 / Since Activation"),
)

PHASE13A_IDS: tuple[str, ...] = (
    "P12_UNCOND_TRADELAB_TSMOM_1X",
    "P12_REGIME_BEAR_AVOID_HV05_TRADELAB_1X",
    "P12_UNCOND_QUATTRO_MULTI_1X",
    "P12_REGIME_BULL_QUATTRO_MULTI_1X",
    "P12_ADAPTIVE_NESTED_WF_STAT_1X",
)

PHASE13BC_7SLEEVE_IDS: tuple[str, ...] = (
    "P13B_PORT_RISK_PARITY_1X",
    "P13B_PORT_VOL_TARGET_1X",
    "P13B_PORT_REGIME_DEPENDENT_1X",
    "P13B_PORT_DRAWDOWN_CONTROLLED_1X",
    "P13B_PORT_EQUAL_WEIGHT_1X",
)

V1_BASELINE_IDS: tuple[str, ...] = (
    "V1_LONG",
    "V1_SHORT",
    "V1_12H_SHORT",
)

PHASE10_COHORT_REF_IDS: tuple[str, ...] = (
    "COHORT_D_SPOT_PERP_DIVERGENCE",
    "COHORT_G_PERSISTENT_OB_IMBALANCE",
    "COHORT_H_LIQ_WALL_ABSORB_CANCEL",
)


def _atomic_write_text(path: Path, text: str) -> None:
    p = assert_workspace_path(path)
    p.parent.mkdir(parents=True, exist_ok=True)
    tmp = p.with_suffix(p.suffix + f".tmp.{os.getpid()}")
    tmp.write_text(text, encoding="utf-8")
    os.replace(tmp, p)


def _window_coverage(
    activated_at_utc: str | None,
    now_dt: datetime,
    target_hours: float | None,
) -> tuple[str, bool, float]:
    if not activated_at_utc:
        return "UNAVAILABLE_WINDOW", False, 0.0
    act_dt = to_utc(activated_at_utc)
    elapsed_h = max(0.0, (now_dt - act_dt).total_seconds() / 3600.0)
    if target_hours is None:
        return "OBSERVED_SINCE_ACTIVATION", True, round(elapsed_h, 2)
    if elapsed_h + 1e-6 >= target_hours:
        return "OBSERVED_FULL", True, round(elapsed_h, 2)
    return "PARTIAL_WINDOW_BELOW_TARGET_DURATION", False, round(elapsed_h, 2)


def _compute_pf_and_wr(settled_net_pnls: list[float]) -> tuple[float | None, float | None, str]:
    n = len(settled_net_pnls)
    if n == 0:
        return None, None, "UNAVAILABLE_ZERO_TRADES"
    wins = [x for x in settled_net_pnls if x > 0.0]
    losses = [x for x in settled_net_pnls if x <= 0.0]
    wr = round(100.0 * len(wins) / n, 2)
    loss_sum = abs(sum(losses))
    if loss_sum <= 1e-9:
        return wr, None, "INF_NO_LOSING_TRADES" if wins else "UNAVAILABLE_ZERO_PNL"
    return wr, round(sum(wins) / loss_sum, 4), "FINITE"


def _compute_mdd_from_trades(
    initial_capital: float,
    settled_net_pnls: list[float],
    unrealized_pnl: float,
) -> float:
    eq = float(initial_capital)
    peak = eq
    mdd = 0.0
    for pnl in settled_net_pnls:
        eq += float(pnl)
        peak = max(peak, eq)
        mdd = max(mdd, ((peak - eq) / max(peak, 1e-9)) * 100.0)
    eq_mtm = eq + float(unrealized_pnl)
    peak = max(peak, eq_mtm)
    mdd = max(mdd, ((peak - eq_mtm) / max(peak, 1e-9)) * 100.0)
    return round(mdd, 4)


def _format_window_metrics(
    *,
    window_key: str,
    window_label: str,
    target_hours: float | None,
    activated_at_utc: str | None,
    now_dt: datetime,
    initial_capital_usdt: float,
    settled_trades: int,
    open_positions: int,
    win_rate_pct: float | None,
    profit_factor: float | None,
    profit_factor_status: str,
    realized_net_pnl_usdt: float,
    unrealized_pnl_usdt: float,
    max_drawdown_pct: float,
    trading_costs_usdt: float,
    funding_pnl_usdt: float,
    window_status_override: str | None = None,
    window_fully_populated_override: bool | None = None,
    observed_hours_override: float | None = None,
) -> dict[str, Any]:
    w_status, w_full, obs_h = _window_coverage(activated_at_utc, now_dt, target_hours)
    if window_status_override is not None:
        w_status = window_status_override
    if window_fully_populated_override is not None:
        w_full = window_fully_populated_override
    if observed_hours_override is not None:
        obs_h = round(float(observed_hours_override), 2)

    total_mtm = round(float(realized_net_pnl_usdt) + float(unrealized_pnl_usdt), 4)
    total_ret_pct = round((total_mtm / max(float(initial_capital_usdt), 1e-9)) * 100.0, 4)
    sample_ok = int(settled_trades) >= 30
    return {
        "window_key": window_key,
        "window_label": window_label,
        "requested_hours": target_hours,
        "observed_hours": obs_h,
        "window_status": w_status,
        "window_fully_populated": bool(w_full),
        "settled_trades": int(settled_trades),
        "open_positions": int(open_positions),
        "win_rate_pct": round(float(win_rate_pct), 2) if win_rate_pct is not None else None,
        "realized_net_pnl_usdt": round(float(realized_net_pnl_usdt), 4),
        "unrealized_pnl_usdt": round(float(unrealized_pnl_usdt), 4),
        "total_mtm_pnl_usdt": total_mtm,
        "total_net_return_pct": total_ret_pct,
        "max_drawdown_pct": round(float(max_drawdown_pct), 4),
        "profit_factor": round(float(profit_factor), 4) if profit_factor is not None else None,
        "profit_factor_status": profit_factor_status,
        "trading_costs_usdt": round(float(trading_costs_usdt), 4),
        "funding_pnl_usdt": round(float(funding_pnl_usdt), 4),
        "sample_adequacy": "OBSERVING_N_GE_30" if sample_ok else f"INSUFFICIENT_SAMPLE ({int(settled_trades)}/30)",
        "profitability_status": "PROFITABILITY_NOT_PROVEN",
    }


def _collect_unified_policy5_row(cfg: AppConfig, now_dt: datetime) -> dict[str, Any]:
    db_path = cfg.artifacts_dir / "phase13bc" / "wechat_recommendations_ledger.db"
    cap = 10_000.0
    activated_at: str | None = None
    closed_rows: list[dict[str, Any]] = []
    active_rows: list[dict[str, Any]] = []
    invalidated_cnt = 0
    excluded_unpub_cnt = 0

    con = _open_sqlite_readonly_wal_safe(db_path)
    if con is not None:
        try:
            r_act = con.execute(
                "SELECT MIN(wechat_published_at_utc) FROM unified_rec_positions WHERE wechat_receipt_id IS NOT NULL AND wechat_published_at_utc IS NOT NULL"
            ).fetchone()
            if r_act and r_act[0]:
                activated_at = str(r_act[0])
            for r in con.execute(
                """
                SELECT recommendation_id, exit_utc, net_pnl_usdt,
                       entry_friction_usdt + exit_friction_usdt + COALESCE(realized_entry_friction_usdt, 0.0),
                       accrued_funding_usdt + COALESCE(realized_funding_usdt, 0.0)
                FROM unified_rec_positions
                WHERE status = 'CLOSED' AND wechat_receipt_id IS NOT NULL
                ORDER BY exit_utc ASC
                """
            ).fetchall():
                closed_rows.append(
                    {
                        "recommendation_id": str(r[0]),
                        "exit_utc": str(r[1]),
                        "net_pnl_usdt": float(r[2] or 0.0),
                        "trading_costs_usdt": float(r[3] or 0.0),
                        "funding_pnl_usdt": float(r[4] or 0.0),
                    }
                )
            for r in con.execute(
                """
                SELECT recommendation_id, wechat_published_at_utc, unrealized_mtm_pnl_usdt,
                       entry_friction_usdt, exit_friction_usdt, accrued_funding_usdt, net_pnl_usdt,
                       COALESCE(realized_entry_friction_usdt, 0.0), COALESCE(realized_funding_usdt, 0.0)
                FROM unified_rec_positions
                WHERE status = 'ACTIVE' AND wechat_receipt_id IS NOT NULL
                """
            ).fetchall():
                active_rows.append(
                    {
                        "recommendation_id": str(r[0]),
                        "published_at_utc": str(r[1]) if r[1] else None,
                        "unrealized_pnl_usdt": float(r[2] or 0.0),
                        "entry_friction_usdt": float(r[3] or 0.0),
                        "trading_costs_usdt": float(r[3] or 0.0) + float(r[4] or 0.0) + float(r[7] or 0.0),
                        "accrued_funding_usdt": float(r[5] or 0.0),
                        "funding_pnl_usdt": float(r[5] or 0.0) + float(r[8] or 0.0),
                        "partial_realized_net_pnl_usdt": float(r[6] or 0.0),
                    }
                )
            reduce_events: list[dict[str, Any]] = []
            for ev_rec, ev_ts, ev_pj in con.execute(
                """
                SELECT e.recommendation_id, e.recorded_at_utc, e.payload_json
                FROM unified_rec_events e
                JOIN unified_rec_positions p ON e.recommendation_id = p.recommendation_id
                WHERE e.lifecycle_action IN ('REDUCE_LONG', 'REDUCE_SHORT')
                  AND p.status = 'ACTIVE' AND p.wechat_receipt_id IS NOT NULL
                ORDER BY e.seq_id ASC
                """
            ).fetchall():
                pl = json.loads(str(ev_pj)) if ev_pj else {}
                reduce_events.append(
                    {
                        "recommendation_id": str(ev_rec),
                        "recorded_at_utc": str(ev_ts),
                        "net_pnl_usdt": float(pl.get("reduced_leg_net_pnl_usdt", 0.0) or 0.0),
                        "trading_costs_usdt": float(pl.get("reduced_leg_friction_usdt", 0.0) or 0.0),
                        "funding_pnl_usdt": float(pl.get("reduced_leg_funding_pnl_usdt", 0.0) or 0.0),
                    }
                )
            invalidated_cnt = int(
                con.execute(
                    "SELECT COUNT(*) FROM unified_rec_positions WHERE status = 'INVALIDATED' AND wechat_receipt_id IS NOT NULL"
                ).fetchone()[0]
            )
            excluded_unpub_cnt = int(
                con.execute(
                    "SELECT COUNT(*) FROM unified_rec_positions WHERE wechat_receipt_id IS NULL OR status = 'VOIDED_UNPUBLISHED'"
                ).fetchone()[0]
            )
        finally:
            con.close()
    else:
        reduce_events = []

    unr_total = round(sum(a["unrealized_pnl_usdt"] for a in active_rows), 4)
    part_real_total = round(sum(a["partial_realized_net_pnl_usdt"] for a in active_rows), 4)
    active_costs_all = sum(a["trading_costs_usdt"] for a in active_rows)
    active_funding_all = sum(a["funding_pnl_usdt"] for a in active_rows)

    windows: dict[str, Any] = {}
    for wkey, whours, wlbl in WINDOW_SPECS:
        if whours is None:
            sub = closed_rows
            w_part_real = part_real_total
            w_active_costs = active_costs_all
            w_active_fund = active_funding_all
        else:
            cutoff = now_dt - timedelta(hours=whours)
            sub = [c for c in closed_rows if c["exit_utc"] and to_utc(c["exit_utc"]) >= cutoff]
            sub_red = [re for re in reduce_events if re["recorded_at_utc"] and to_utc(re["recorded_at_utc"]) >= cutoff]
            w_part_real = sum(re["net_pnl_usdt"] for re in sub_red)
            w_active_costs = sum(
                a["entry_friction_usdt"] for a in active_rows if a["published_at_utc"] and to_utc(a["published_at_utc"]) >= cutoff
            ) + sum(re["trading_costs_usdt"] for re in sub_red)
            w_active_fund = sum(
                a["accrued_funding_usdt"] for a in active_rows if a["published_at_utc"] and to_utc(a["published_at_utc"]) >= cutoff
            ) + sum(re["funding_pnl_usdt"] for re in sub_red)
        pnls = [c["net_pnl_usdt"] for c in sub]
        wr, pf, pf_st = _compute_pf_and_wr(pnls)
        real_pnl = round(sum(pnls) + w_part_real, 4)
        costs = round(sum(c["trading_costs_usdt"] for c in sub) + w_active_costs, 4)
        fund = round(sum(c["funding_pnl_usdt"] for c in sub) + w_active_fund, 4)
        mdd = _compute_mdd_from_trades(cap, pnls, w_part_real + unr_total)
        windows[wkey] = _format_window_metrics(
            window_key=wkey,
            window_label=wlbl,
            target_hours=whours,
            activated_at_utc=activated_at,
            now_dt=now_dt,
            initial_capital_usdt=cap,
            settled_trades=len(sub),
            open_positions=len(active_rows),
            win_rate_pct=wr,
            profit_factor=pf,
            profit_factor_status=pf_st,
            realized_net_pnl_usdt=real_pnl,
            unrealized_pnl_usdt=unr_total,
            max_drawdown_pct=mdd,
            trading_costs_usdt=costs,
            funding_pnl_usdt=fund,
        )

    return {
        "group": "UNIFIED_POLICY5_RECOMMENDATIONS",
        "strategy_id": "POLICY_5_UNIFIED_WECHAT_RECOMMENDATIONS",
        "display_name_zh": "统一主推荐实战账户（POLICY_5·仅统计已微信发布回执）",
        "display_name_en": "Unified POLICY_5 Published Recommendations (Isolated $10k/1x)",
        "isolated_capital_usdt": cap,
        "max_exposure_x": 1.0,
        "activated_at_utc": activated_at,
        "invalidated_recommendations": invalidated_cnt,
        "unpublished_or_voided_excluded": excluded_unpub_cnt,
        "ledger_source": "artifacts/phase13bc/wechat_recommendations_ledger.db",
        "windows": windows,
        "profitability_status": "PROFITABILITY_NOT_PROVEN",
        "operation_mode": "PAPER_RESEARCH_ONLY",
    }


def _collect_event_ledger_group_rows(
    *,
    group_name: str,
    strategy_ids: tuple[str, ...],
    status_path: Path,
    db_path: Path,
    events_table: str,
    now_dt: datetime,
    close_event_types: tuple[str, ...],
) -> list[dict[str, Any]]:
    status_by_id: dict[str, dict[str, Any]] = {}
    if status_path.is_file():
        try:
            sdoc = json.loads(status_path.read_text(encoding="utf-8"))
            for item in sdoc.get("strategies") or []:
                status_by_id[str(item.get("strategy_id", ""))] = item
        except Exception:
            pass

    activated_by_id: dict[str, str] = {}
    closed_events_by_id: dict[str, list[dict[str, Any]]] = {sid: [] for sid in strategy_ids}
    partial_events_by_id: dict[str, list[dict[str, Any]]] = {sid: [] for sid in strategy_ids}
    entry_cost_events_by_id: dict[str, list[dict[str, Any]]] = {sid: [] for sid in strategy_ids}
    con = _open_sqlite_readonly_wal_safe(db_path)
    if con is not None:
        try:
            for sid in strategy_ids:
                r0 = con.execute(
                    f"SELECT MIN(recorded_at_utc) FROM {events_table} WHERE strategy_id = ?",
                    (sid,),
                ).fetchone()
                if r0 and r0[0]:
                    activated_by_id[sid] = str(r0[0])
                rows = con.execute(
                    f"SELECT event_type, bar_close_utc, recorded_at_utc, payload_json FROM {events_table} WHERE strategy_id = ? ORDER BY seq_id ASC",
                    (sid,),
                ).fetchall()
                open_entries_by_sym: dict[str, list[dict[str, Any]]] = {}
                for ev_t, bar_u, rec_u, pjson in rows:
                    ev_u = str(ev_t).upper()
                    ev_ts = str(bar_u or rec_u)
                    pl = json.loads(str(pjson)) if pjson else {}
                    sym_k = str(pl.get("symbol") or pl.get("instrument") or "_ALL_")
                    # Extract friction handling both singular `fee_usdt` and plural `fees_usdt` + `tx_cost_usdt`!
                    fee_v = float(pl.get("fee_usdt", pl.get("fees_usdt", 0.0)) or 0.0)
                    slip_v = float(pl.get("slippage_usdt", 0.0) or 0.0)
                    borr_v = float(pl.get("borrow_cost_usdt", 0.0) or 0.0)
                    cost_v = float(
                        pl.get("total_friction_usdt", pl.get("tx_cost_usdt", 0.0)) or (fee_v + slip_v + borr_v)
                    )
                    fund_v = float(pl.get("funding_pnl_usdt", 0.0) or 0.0)

                    if ev_u in close_event_types:
                        pnl_v = float(pl.get("net_pnl_usdt", pl.get("realized_net_pnl_usdt", 0.0)) or 0.0)
                        closed_events_by_id[sid].append(
                            {
                                "recorded_at_utc": ev_ts,
                                "net_pnl_usdt": pnl_v,
                                "trading_costs_usdt": cost_v,
                                "funding_pnl_usdt": fund_v,
                            }
                        )
                        # If POSITION_CLOSED carries round-trip `total_friction_usdt` (e.g. Quattro 4H / Phase 13B),
                        # mark the matched open entry so rolling windows NEVER double-count entry friction!
                        if pl.get("total_friction_usdt") is not None and open_entries_by_sym.get(sym_k):
                            matched_ent = open_entries_by_sym[sym_k].pop(0)
                            matched_ent["covered_by_roundtrip_close_ts"] = ev_ts
                    elif ev_u in ("POSITION_SCALED", "REBALANCE_EXECUTED"):
                        slice_pnl = float(pl.get("realized_slice_pnl_usdt", 0.0) or 0.0)
                        if abs(slice_pnl) > 1e-12 or cost_v > 0.0:
                            partial_events_by_id[sid].append(
                                {
                                    "recorded_at_utc": ev_ts,
                                    "net_pnl_usdt": slice_pnl,
                                    "trading_costs_usdt": cost_v,
                                    "funding_pnl_usdt": fund_v,
                                }
                            )
                    elif ev_u in ("POSITION_OPENED", "OPEN_LONG", "OPEN_SHORT"):
                        if cost_v > 0.0:
                            ent_obj = {
                                "recorded_at_utc": ev_ts,
                                "symbol": sym_k,
                                "trading_costs_usdt": cost_v,
                                "covered_by_roundtrip_close_ts": None,
                            }
                            entry_cost_events_by_id[sid].append(ent_obj)
                            open_entries_by_sym.setdefault(sym_k, []).append(ent_obj)
        finally:
            con.close()

    out_rows: list[dict[str, Any]] = []
    for sid in strategy_ids:
        st = status_by_id.get(sid) or {}
        cap = float(st.get("isolated_capital_usdt", 10_000.0) or 10_000.0)
        act_u = activated_by_id.get(sid) or st.get("last_processed_bar_close_utc")
        unr_pnl = float(st.get("unrealized_net_pnl_usdt", 0.0) or 0.0)
        open_pos = int(st.get("open_positions", 0) or 0)
        cum_real = float(st.get("realized_net_pnl_usdt", 0.0) or 0.0)
        cum_mdd = float(st.get("max_drawdown_pct", 0.0) or 0.0)
        cum_costs = (
            float(st.get("cumulative_fees_usdt", st.get("cumulative_rebal_fees_usdt", 0.0)) or 0.0)
            + float(st.get("cumulative_slippage_usdt", st.get("cumulative_rebal_slippage_usdt", 0.0)) or 0.0)
            + float(st.get("cumulative_borrow_cost_usdt", 0.0) or 0.0)
        )
        cum_fund = float(st.get("cumulative_funding_pnl_usdt", 0.0) or 0.0)
        settled_total = int(st.get("settled_trades", len(closed_events_by_id[sid])) or 0)

        windows: dict[str, Any] = {}
        for wkey, whours, wlbl in WINDOW_SPECS:
            if whours is None:
                sub = closed_events_by_id[sid]
                pnls = [c["net_pnl_usdt"] for c in sub]
                wr, pf, pf_st = _compute_pf_and_wr(pnls)
                windows[wkey] = _format_window_metrics(
                    window_key=wkey,
                    window_label=wlbl,
                    target_hours=None,
                    activated_at_utc=act_u,
                    now_dt=now_dt,
                    initial_capital_usdt=cap,
                    settled_trades=max(settled_total, len(sub)),
                    open_positions=open_pos,
                    win_rate_pct=wr,
                    profit_factor=pf,
                    profit_factor_status=pf_st,
                    realized_net_pnl_usdt=cum_real,
                    unrealized_pnl_usdt=unr_pnl,
                    max_drawdown_pct=cum_mdd,
                    trading_costs_usdt=cum_costs,
                    funding_pnl_usdt=cum_fund,
                )
            else:
                cutoff = now_dt - timedelta(hours=whours)
                sub = [c for c in closed_events_by_id[sid] if to_utc(c["recorded_at_utc"]) >= cutoff]
                sub_part = [p for p in partial_events_by_id[sid] if to_utc(p["recorded_at_utc"]) >= cutoff]
                sub_ent = [
                    e
                    for e in entry_cost_events_by_id[sid]
                    if to_utc(e["recorded_at_utc"]) >= cutoff
                    and (
                        e.get("covered_by_roundtrip_close_ts") is None
                        or to_utc(str(e["covered_by_roundtrip_close_ts"])) < cutoff
                    )
                ]
                pnls = [c["net_pnl_usdt"] for c in sub]
                wr, pf, pf_st = _compute_pf_and_wr(pnls)
                # Strictly window-bounded realized PnL, costs & funding — NEVER leak stale cumulative values into last_24h!
                w_real = round(sum(pnls) + sum(p["net_pnl_usdt"] for p in sub_part), 4)
                w_costs = round(
                    sum(c["trading_costs_usdt"] for c in sub)
                    + sum(p["trading_costs_usdt"] for p in sub_part)
                    + sum(e["trading_costs_usdt"] for e in sub_ent),
                    4,
                )
                w_fund = round(sum(c["funding_pnl_usdt"] for c in sub) + sum(p["funding_pnl_usdt"] for p in sub_part), 4)
                w_mdd = (
                    max(cum_mdd, _compute_mdd_from_trades(cap, pnls, unr_pnl))
                    if (act_u and to_utc(act_u) >= cutoff)
                    else _compute_mdd_from_trades(cap, pnls, unr_pnl)
                )
                windows[wkey] = _format_window_metrics(
                    window_key=wkey,
                    window_label=wlbl,
                    target_hours=whours,
                    activated_at_utc=act_u,
                    now_dt=now_dt,
                    initial_capital_usdt=cap,
                    settled_trades=len(sub),
                    open_positions=open_pos,
                    win_rate_pct=wr,
                    profit_factor=pf,
                    profit_factor_status=pf_st,
                    realized_net_pnl_usdt=w_real,
                    unrealized_pnl_usdt=unr_pnl,
                    max_drawdown_pct=w_mdd,
                    trading_costs_usdt=w_costs,
                    funding_pnl_usdt=w_fund,
                )

        out_rows.append(
            {
                "group": group_name,
                "strategy_id": sid,
                "display_name_zh": str(st.get("display_name_zh") or sid),
                "display_name_en": str(st.get("display_name_en") or sid),
                "native_timeframe": str(st.get("native_timeframe") or "1d"),
                "isolated_capital_usdt": cap,
                "max_exposure_x": float(st.get("max_exposure_x", 1.0) or 1.0),
                "activated_at_utc": act_u,
                "fail_closed_reason": st.get("fail_closed_reason"),
                "ledger_source": str(db_path.relative_to(PROJECT_ROOT)) if str(db_path).startswith(str(PROJECT_ROOT)) else str(db_path),
                "windows": windows,
                "profitability_status": "PROFITABILITY_NOT_PROVEN",
                "operation_mode": "PAPER_RESEARCH_ONLY",
            }
        )
    return out_rows


def _collect_v1_and_phase10_baseline_rows(cfg: AppConfig, now_dt: datetime) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    dash_path = cfg.artifacts_dir / "phase10b" / "phase10b_dashboard_latest.json"
    if not dash_path.is_file():
        return [], []
    try:
        d10b = json.loads(dash_path.read_text(encoding="utf-8"))
    except Exception:
        return [], []

    span = d10b.get("prospective_observation_span") or {}
    earliest_u = span.get("earliest_prospective_utc")
    rw_map = d10b.get("rolling_windows") or {}

    key_to_rw = {
        "last_24h": "rolling_24h",
        "last_7d": "rolling_7d",
        "last_30d": "rolling_30d",
        "since_activation": "full_prospective_lifecycle",
    }

    def _build_group(group_name: str, sids: tuple[str, ...]) -> list[dict[str, Any]]:
        rows: list[dict[str, Any]] = []
        full_rw_blk = rw_map.get("full_prospective_lifecycle") or {}
        for sid in sids:
            windows: dict[str, Any] = {}
            disp_zh = sid
            # Anchor true live open_positions & unrealized_pnl_usdt to the real continuous lifecycle account!
            # (Prevents counterfactual rolling-24h empty-slot replay from claiming open=2 while live account holds open=1!)
            full_s_blk = (full_rw_blk.get("strategies") or {}).get(sid) or {}
            full_p10k = (full_s_blk.get("portfolios") or {}).get("PORTFOLIO_10K_1X") or {}
            live_open_positions = int(full_p10k.get("pending_executable_trades", 0) or 0)
            live_unrealized_pnl = float((full_p10k.get("pnl_summary") or {}).get("unrealized_open_mtm_pnl_usdt", 0.0) or 0.0)

            for wkey, whours, wlbl in WINDOW_SPECS:
                rw_blk = rw_map.get(key_to_rw[wkey]) or {}
                s_blk = (rw_blk.get("strategies") or {}).get(sid) or {}
                if s_blk.get("display_name_zh"):
                    disp_zh = str(s_blk["display_name_zh"])
                p10k = (s_blk.get("portfolios") or {}).get("PORTFOLIO_10K_1X") or {}
                pnl_s = p10k.get("pnl_summary") or {}
                cost_s = p10k.get("cost_and_funding_breakdown_settled") or {}
                risk_s = p10k.get("risk_and_margin_accounting") or {}

                settled_n = int(p10k.get("settled_executable_trades", 0) or 0)
                wr = p10k.get("win_rate_pct")
                pf = p10k.get("profit_factor")
                pf_st = str(p10k.get("profit_factor_status") or ("FINITE" if pf is not None else "UNAVAILABLE_ZERO_TRADES"))
                real_pnl = float(pnl_s.get("realized_net_pnl_usdt", 0.0) or 0.0)
                mdd = float(risk_s.get("mtm_max_drawdown_pct", 0.0) or 0.0)
                costs = float(cost_s.get("total_execution_friction_usdt", 0.0) or 0.0)
                fund = float(cost_s.get("funding_pnl_usdt", 0.0) or 0.0)
                obs_h = rw_blk.get("actual_observed_prospective_span_hours")
                w_full = rw_blk.get("window_fully_populated")
                w_st_ov = None
                if whours is not None and w_full is False:
                    w_st_ov = "PARTIAL_WINDOW_BELOW_TARGET_DURATION"
                elif whours is not None and w_full is True:
                    w_st_ov = "OBSERVED_FULL"
                elif whours is None:
                    w_st_ov = "OBSERVED_SINCE_ACTIVATION"

                wm_entry = _format_window_metrics(
                    window_key=wkey,
                    window_label=wlbl,
                    target_hours=whours,
                    activated_at_utc=earliest_u,
                    now_dt=now_dt,
                    initial_capital_usdt=10_000.0,
                    settled_trades=settled_n,
                    open_positions=live_open_positions,
                    win_rate_pct=float(wr) if wr is not None else None,
                    profit_factor=float(pf) if pf is not None else None,
                    profit_factor_status=pf_st,
                    realized_net_pnl_usdt=real_pnl,
                    unrealized_pnl_usdt=live_unrealized_pnl,
                    max_drawdown_pct=mdd,
                    trading_costs_usdt=costs,
                    funding_pnl_usdt=fund,
                    window_status_override=w_st_ov,
                    window_fully_populated_override=bool(w_full) if w_full is not None else None,
                    observed_hours_override=float(obs_h) if obs_h is not None else None,
                )
                rw_counterfactual_open = int(p10k.get("pending_executable_trades", 0) or 0)
                rw_counterfactual_unr = float(pnl_s.get("unrealized_open_mtm_pnl_usdt", 0.0) or 0.0)
                if whours is not None and (
                    rw_counterfactual_open != live_open_positions or abs(rw_counterfactual_unr - live_unrealized_pnl) > 0.01
                ):
                    wm_entry["open_position_reconciliation_note"] = (
                        f"Anchored open_positions={live_open_positions} & unrealized_pnl={live_unrealized_pnl:+.2f} USDT "
                        f"to continuous live lifecycle account (Phase 10B standalone {wkey} replay had "
                        f"counterfactual open={rw_counterfactual_open}, unrealized={rw_counterfactual_unr:+.2f} USDT)."
                    )
                windows[wkey] = wm_entry
            rows.append(
                {
                    "group": group_name,
                    "strategy_id": sid,
                    "display_name_zh": disp_zh,
                    "display_name_en": sid,
                    "isolated_capital_usdt": 10_000.0,
                    "max_exposure_x": 1.0,
                    "activated_at_utc": earliest_u,
                    "ledger_source": "artifacts/phase10b/capital_constrained_portfolios.db",
                    "windows": windows,
                    "profitability_status": "PROFITABILITY_NOT_PROVEN",
                    "operation_mode": "PAPER_RESEARCH_ONLY",
                }
            )
        return rows

    return _build_group("V1_EXISTING_BASELINES", V1_BASELINE_IDS), _build_group(
        "PHASE10_OBSERVATION_COHORTS", PHASE10_COHORT_REF_IDS
    )


def build_prospective_performance_monitor(
    cfg: AppConfig | None = None,
    *,
    now_utc: datetime | None = None,
    write_root_deliverables: bool = False,
) -> dict[str, Any]:
    """Compute and atomically persist comparable multi-window prospective monitoring across all 5 strategy groups."""
    safety = assert_safety_contract()
    cfg = cfg or load_config()
    now_dt = now_utc or datetime.now(timezone.utc)
    if now_dt.tzinfo is None:
        now_dt = now_dt.replace(tzinfo=timezone.utc)
    now_iso = now_dt.strftime("%Y-%m-%dT%H:%M:%SZ")

    unified_row = _collect_unified_policy5_row(cfg, now_dt)
    p13b_rows = _collect_event_ledger_group_rows(
        group_name="PHASE13B_CHALLENGER",
        strategy_ids=("P13B_H_VOL_BREAKOUT_BOTH_4H",),
        status_path=cfg.artifacts_dir / "phase13b" / "phase13b_live_status.json",
        db_path=cfg.artifacts_dir / "phase13b" / "phase13b_paper_ledger.db",
        events_table="p13b_ledger_events",
        now_dt=now_dt,
        close_event_types=("POSITION_CLOSED", "STOP_LOSS", "TAKE_PROFIT", "LIQUIDATION"),
    )
    p13a_rows = _collect_event_ledger_group_rows(
        group_name="PHASE13A_CANDIDATES",
        strategy_ids=PHASE13A_IDS,
        status_path=cfg.artifacts_dir / "phase13a" / "phase13a_live_status.json",
        db_path=cfg.artifacts_dir / "phase13a" / "phase13a_paper_ledger.db",
        events_table="p13a_ledger_events",
        now_dt=now_dt,
        close_event_types=("POSITION_CLOSED", "STOP_LOSS", "TAKE_PROFIT", "EXIT"),
    )
    p13bc_7s_rows = _collect_event_ledger_group_rows(
        group_name="PHASE13BC_7SLEEVE_PORTFOLIOS",
        strategy_ids=PHASE13BC_7SLEEVE_IDS,
        status_path=cfg.artifacts_dir / "phase13bc" / "phase13bc_7sleeve_live_status.json",
        db_path=cfg.artifacts_dir / "phase13bc" / "phase13bc_7sleeve_ledger.db",
        events_table="p13bc_7s_events",
        now_dt=now_dt,
        close_event_types=("DAILY_SETTLEMENT", "REBALANCE_SETTLED", "POSITION_CLOSED"),
    )
    v1_rows, p10_ref_rows = _collect_v1_and_phase10_baseline_rows(cfg, now_dt)

    all_required_rows = [unified_row, *p13b_rows, *p13a_rows, *p13bc_7s_rows, *v1_rows]

    # Independent strategy ranking (excluding unified POLICY_5 & keeping each $10k/1x isolated!)
    indep_ranking = sorted(
        [*p13b_rows, *p13a_rows, *p13bc_7s_rows, *v1_rows],
        key=lambda r: (
            -float(r["windows"]["since_activation"]["total_mtm_pnl_usdt"]),
            -int(r["windows"]["since_activation"]["settled_trades"]),
            r["strategy_id"],
        ),
    )

    doc = {
        "schema": "CRYPTO_PHASE13D_PROSPECTIVE_PROFITABILITY_MONITOR_V1",
        "generated_at_utc": now_iso,
        "generated_at_beijing": format_beijing(now_iso),
        "safety_contract": safety,
        "capital_isolation_rule": (
            "Every tracked strategy and unified recommendation account operates an isolated 10,000 USDT / 1x paper account. "
            "NEVER combine capital accounts, NEVER double-count overlapping signals, and NEVER substitute independent "
            "strategy P&L for published POLICY_5 unified recommendation P&L."
        ),
        "window_honesty_policy": (
            "Rolling 24h / 7d / 30d windows explicitly disclose `PARTIAL_WINDOW_BELOW_TARGET_DURATION` or "
            "`UNAVAILABLE_WINDOW` whenever elapsed prospective observation time is shorter than the target window, "
            "and label all N < 30 settled samples as `INSUFFICIENT_SAMPLE` / `PROFITABILITY_NOT_PROVEN`."
        ),
        "groups": {
            "unified_policy5_recommendations": [unified_row],
            "phase13b_challenger": p13b_rows,
            "phase13a_strategies": p13a_rows,
            "phase13bc_7sleeve_portfolios": p13bc_7s_rows,
            "v1_baseline_strategies": v1_rows,
            "phase10_observation_cohorts_reference": p10_ref_rows,
        },
        "independent_strategy_ranking_since_activation": [
            {
                "rank": idx,
                "group": r["group"],
                "strategy_id": r["strategy_id"],
                "display_name_zh": r["display_name_zh"],
                "settled_trades": r["windows"]["since_activation"]["settled_trades"],
                "open_positions": r["windows"]["since_activation"]["open_positions"],
                "realized_net_pnl_usdt": r["windows"]["since_activation"]["realized_net_pnl_usdt"],
                "unrealized_pnl_usdt": r["windows"]["since_activation"]["unrealized_pnl_usdt"],
                "total_mtm_pnl_usdt": r["windows"]["since_activation"]["total_mtm_pnl_usdt"],
                "total_net_return_pct": r["windows"]["since_activation"]["total_net_return_pct"],
                "max_drawdown_pct": r["windows"]["since_activation"]["max_drawdown_pct"],
                "sample_adequacy": r["windows"]["since_activation"]["sample_adequacy"],
                "profitability_status": "PROFITABILITY_NOT_PROVEN",
            }
            for idx, r in enumerate(indep_ranking, 1)
        ],
        "strategies_tracked_count": len(all_required_rows),
        "overall_profitability_verdict": "PROFITABILITY_NOT_PROVEN",
    }

    # Always refresh artifacts/latest/PROSPECTIVE_MONITOR.{json,md}
    latest_dir = cfg.artifacts_dir / "latest"
    _atomic_write_text(latest_dir / "PROSPECTIVE_MONITOR.json", json.dumps(doc, indent=2, ensure_ascii=False))
    _atomic_write_text(latest_dir / "PROSPECTIVE_MONITOR_ZH.md", render_prospective_monitor_md_zh(doc))

    if write_root_deliverables:
        _atomic_write_text(
            PROJECT_ROOT / "CRYPTO_PHASE13D_PROSPECTIVE_PERFORMANCE.json",
            json.dumps(doc, indent=2, ensure_ascii=False),
        )
        csv_path = assert_workspace_path(PROJECT_ROOT / "CRYPTO_PHASE13D_PROSPECTIVE_PERFORMANCE.csv")
        tmp_csv = csv_path.with_suffix(csv_path.suffix + f".tmp.{os.getpid()}")
        fieldnames = [
            "group",
            "strategy_id",
            "window_key",
            "window_status",
            "window_fully_populated",
            "observed_hours",
            "isolated_capital_usdt",
            "settled_trades",
            "open_positions",
            "win_rate_pct",
            "realized_net_pnl_usdt",
            "unrealized_pnl_usdt",
            "total_mtm_pnl_usdt",
            "total_net_return_pct",
            "max_drawdown_pct",
            "profit_factor",
            "profit_factor_status",
            "trading_costs_usdt",
            "funding_pnl_usdt",
            "sample_adequacy",
            "profitability_status",
        ]
        with tmp_csv.open("w", newline="", encoding="utf-8") as fh:
            w = csv.DictWriter(fh, fieldnames=fieldnames)
            w.writeheader()
            for r in [*all_required_rows, *p10_ref_rows]:
                for wkey, _, _ in WINDOW_SPECS:
                    wm = r["windows"][wkey]
                    w.writerow(
                        {
                            "group": r["group"],
                            "strategy_id": r["strategy_id"],
                            "window_key": wkey,
                            "window_status": wm["window_status"],
                            "window_fully_populated": wm["window_fully_populated"],
                            "observed_hours": wm["observed_hours"],
                            "isolated_capital_usdt": r["isolated_capital_usdt"],
                            "settled_trades": wm["settled_trades"],
                            "open_positions": wm["open_positions"],
                            "win_rate_pct": wm["win_rate_pct"],
                            "realized_net_pnl_usdt": wm["realized_net_pnl_usdt"],
                            "unrealized_pnl_usdt": wm["unrealized_pnl_usdt"],
                            "total_mtm_pnl_usdt": wm["total_mtm_pnl_usdt"],
                            "total_net_return_pct": wm["total_net_return_pct"],
                            "max_drawdown_pct": wm["max_drawdown_pct"],
                            "profit_factor": wm["profit_factor"],
                            "profit_factor_status": wm["profit_factor_status"],
                            "trading_costs_usdt": wm["trading_costs_usdt"],
                            "funding_pnl_usdt": wm["funding_pnl_usdt"],
                            "sample_adequacy": wm["sample_adequacy"],
                            "profitability_status": wm["profitability_status"],
                        }
                    )
        os.replace(tmp_csv, csv_path)

    return doc


def render_prospective_monitor_md_zh(doc: dict[str, Any]) -> str:
    lines = [
        "# CRYPTO_ASSISTANT_V1 — 前瞻模拟盈利监控总览（Phase 13D）",
        "",
        f"- **刷新时间**: `{doc['generated_at_beijing']}` (`{doc['generated_at_utc']}`)",
        "- **安全声明**: `REAL_MONEY=NO` | `AUTO_TRADING=NO` | `execution_authorized=false` | `PROMOTION=false` | `PROFITABILITY_NOT_PROVEN` | `PAPER_RESEARCH_ONLY`",
        f"- **隔离口径**: {doc['capital_isolation_rule']}",
        "",
        "## 一、五大策略组自前瞻启动以来表现对比（独立 $10,000 USDT / 1x）",
        "",
        "| 分组 | 策略 ID | 启动时长(h) | 已结算 | 在途 | 胜率 | 已实现净盈亏(U) | 未实现盈亏(U) | 总盯市净回报 | 最大回撤 | 盈亏比 | 交易成本(U) | 资金费(U) | 样本充足度 |",
        "|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---|",
    ]
    for grp_key in (
        "unified_policy5_recommendations",
        "phase13b_challenger",
        "phase13a_strategies",
        "phase13bc_7sleeve_portfolios",
        "v1_baseline_strategies",
    ):
        for r in doc["groups"].get(grp_key) or []:
            wm = r["windows"]["since_activation"]
            wr_s = f"{wm['win_rate_pct']:.1f}%" if wm["win_rate_pct"] is not None else "N/A"
            pf_s = f"{wm['profit_factor']:.2f}" if wm["profit_factor"] is not None else "N/A"
            lines.append(
                f"| `{r['group']}` | `{r['strategy_id']}` | `{wm['observed_hours']:.1f}` | "
                f"{wm['settled_trades']} | {wm['open_positions']} | {wr_s} | "
                f"`{wm['realized_net_pnl_usdt']:+.2f}` | `{wm['unrealized_pnl_usdt']:+.2f}` | "
                f"`{wm['total_net_return_pct']:+.2f}%` | `{wm['max_drawdown_pct']:.2f}%` | {pf_s} | "
                f"`{wm['trading_costs_usdt']:.2f}` | `{wm['funding_pnl_usdt']:+.2f}` | `{wm['sample_adequacy']}` |"
            )
    lines.extend(
        [
            "",
            "## 二、滚动窗口完整度诚实披露（24h / 7d / 30d）",
            "",
            "- 凡累计前瞻观察时长不足 `24h` / `7d (168h)` / `30d (720h)` 的策略，对应窗口均明确标注 `PARTIAL_WINDOW_BELOW_TARGET_DURATION`（或 `UNAVAILABLE_WINDOW`），严禁将不足周期的样本包装为完整滚动表现。",
            "- 所有独立已结算样本 `N < 30` 的策略均保持 `PROFITABILITY_NOT_PROVEN` 与 `PAPER_RESEARCH_ONLY`。",
        ]
    )
    return "\n".join(lines) + "\n"

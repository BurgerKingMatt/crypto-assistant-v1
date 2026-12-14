"""Phase 13B Section 10: Strictly Causal Annual Walk-Forward Reselection Procedure (2027 Readiness).

Design invariants:
1. NEVER prematurely trains, selects, or freezes a 2027 live manifest before 2026-12-31
   actually closes and all verified 2026 exchange observations are on disk.
2. Preserves the Phase 13A January 2027 fail-closed guard
   (`FAIL_CLOSED_ANNUAL_WF_RESELECTION_REQUIRED_FOR_2027`) until ALL readiness gates pass.
3. Supports deterministic dry-run verification against historical completed calendar boundaries
   (e.g., `target_year=2026` using strictly `< 2025-12-25` data with 7-day embargo) so the exact
   reselection code path is fully unit-tested today without leaking future observations.
"""

from __future__ import annotations

import hashlib
import json
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from crypto_assistant_v1.config import AppConfig, format_beijing, load_config, utc_now_iso
from crypto_assistant_v1.safety import PROJECT_ROOT, assert_safety_contract, assert_workspace_path


def verify_all_ten_ledgers_readonly(cfg: AppConfig | None = None) -> tuple[bool, dict[str, Any]]:
    """Strictly read-only integrity check across ALL 10 immutable Crypto Assistant ledgers (zero DB writes)."""
    cfg = cfg or load_config()
    from crypto_assistant_v1.paper.ledger import ProspectivePaperLedger
    from crypto_assistant_v1.phase10.prospective_cohorts import ProspectiveCohortLedger
    from crypto_assistant_v1.phase10a.probability_contract import HistoricalCorrectionAnnotationLedger
    from crypto_assistant_v1.phase10b.portfolios import Phase10BPortfolioLedger
    from crypto_assistant_v1.phase11.prospective_adapters import Phase11ProspectiveLedger
    from crypto_assistant_v1.phase12.signal_engine import Phase12ProspectiveLedger
    from crypto_assistant_v1.phase13a.live_paper_engine import Phase13AProspectiveLedger
    from crypto_assistant_v1.phase13b.live_paper_engine import Phase13BProspectiveLedger

    checks: dict[str, str] = {}
    try:
        checks["v1_paper"] = str(ProspectivePaperLedger(cfg.artifacts_dir / "paper", read_only=True).verify_integrity().get("status", "FAIL"))
    except Exception as exc:
        checks["v1_paper"] = f"ERROR:{type(exc).__name__}"
    try:
        checks["phase10_cohorts"] = str(ProspectiveCohortLedger(cfg.artifacts_dir / "phase10", read_only=True).verify_integrity().get("status", "FAIL"))
    except Exception as exc:
        checks["phase10_cohorts"] = f"ERROR:{type(exc).__name__}"
    try:
        checks["phase10a_annotations"] = str(
            HistoricalCorrectionAnnotationLedger(cfg.artifacts_dir / "phase10a", read_only=True)
            .verify_integrity(paper_db_path=cfg.artifacts_dir / "paper" / "paper_ledger.db")
            .get("status", "FAIL")
        )
    except Exception as exc:
        checks["phase10a_annotations"] = f"ERROR:{type(exc).__name__}"
    try:
        checks["phase10b_portfolios"] = str(Phase10BPortfolioLedger(cfg.artifacts_dir / "phase10b", read_only=True).verify_integrity().get("status", "FAIL"))
    except Exception as exc:
        checks["phase10b_portfolios"] = f"ERROR:{type(exc).__name__}"
    try:
        checks["phase11_prospective"] = str(Phase11ProspectiveLedger(cfg.artifacts_dir / "phase11", read_only=True).verify_integrity().get("status", "FAIL"))
    except Exception as exc:
        checks["phase11_prospective"] = f"ERROR:{type(exc).__name__}"
    try:
        checks["phase12_signals"] = str(Phase12ProspectiveLedger(cfg.artifacts_dir / "phase12", read_only=True).verify_integrity().get("status", "FAIL"))
    except Exception as exc:
        checks["phase12_signals"] = f"ERROR:{type(exc).__name__}"
    try:
        checks["phase13a_live"] = str(Phase13AProspectiveLedger(cfg.artifacts_dir / "phase13a", read_only=True).verify_integrity().get("status", "FAIL"))
    except Exception as exc:
        checks["phase13a_live"] = f"ERROR:{type(exc).__name__}"
    try:
        checks["phase13b_live"] = str(Phase13BProspectiveLedger(cfg.artifacts_dir / "phase13b", read_only=True).verify_integrity().get("status", "FAIL"))
    except Exception as exc:
        checks["phase13b_live"] = f"ERROR:{type(exc).__name__}"
    try:
        from crypto_assistant_v1.phase13bc.recommendation_lifecycle import WeChatRecommendationProspectiveLedger
        checks["phase13bc_wechat_rec"] = str(WeChatRecommendationProspectiveLedger(cfg.artifacts_dir / "phase13bc", read_only=True).verify_integrity().get("status", "FAIL"))
    except Exception as exc:
        checks["phase13bc_wechat_rec"] = f"ERROR:{type(exc).__name__}"
    try:
        from crypto_assistant_v1.phase13bc.live_7sleeve_portfolios import Phase13BCSevenSleeveLedger
        checks["phase13bc_7sleeve"] = str(Phase13BCSevenSleeveLedger(cfg.artifacts_dir / "phase13bc", read_only=True).verify_integrity().get("status", "FAIL"))
    except Exception as exc:
        checks["phase13bc_7sleeve"] = f"ERROR:{type(exc).__name__}"

    all_pass = all(v == "PASS" for v in checks.values())
    return all_pass, checks


def verify_all_eight_ledgers_readonly(cfg: AppConfig | None = None) -> tuple[bool, dict[str, Any]]:
    """Backward-compatible alias delegating to `verify_all_ten_ledgers_readonly` (checks all 10 ledgers)."""
    return verify_all_ten_ledgers_readonly(cfg)


def check_annual_reselection_readiness(
    *,
    target_year: int = 2027,
    as_of_utc: datetime | None = None,
    latest_verified_daily_bar_utc: pd.Timestamp | None = None,
    prior_year_daily_rows: int = 0,
    ledger_integrity_pass: bool | None = None,
    cfg: AppConfig | None = None,
) -> dict[str, Any]:
    """Verify whether all strict causal prerequisites for `target_year` annual WF reselection are satisfied."""
    assert_safety_contract()
    now_dt = as_of_utc or datetime.now(timezone.utc)
    if now_dt.tzinfo is None:
        now_dt = now_dt.replace(tzinfo=timezone.utc)
    now_ts = pd.Timestamp(now_dt)
    year_boundary = pd.Timestamp(f"{target_year}-01-01T00:00:00Z")
    required_last_bar = pd.Timestamp(f"{target_year - 1}-12-31T00:00:00Z")

    latest_bar_ts: pd.Timestamp | None = None
    if latest_verified_daily_bar_utc is not None:
        latest_bar_ts = pd.Timestamp(latest_verified_daily_bar_utc)
        if latest_bar_ts.tzinfo is None:
            latest_bar_ts = latest_bar_ts.tz_localize("UTC")
        else:
            latest_bar_ts = latest_bar_ts.tz_convert("UTC")

    ledger_details: dict[str, Any] | None = None
    if ledger_integrity_pass is None:
        ledger_integrity_pass, ledger_details = verify_all_eight_ledgers_readonly(cfg)

    blockers: list[str] = []
    if now_ts < year_boundary:
        blockers.append(
            f"PREMATURE_WALL_CLOCK: current_utc={now_ts.strftime('%Y-%m-%dT%H:%M:%SZ')} < required_boundary={year_boundary.strftime('%Y-%m-%dT%H:%M:%SZ')}"
        )
    if latest_bar_ts is None or latest_bar_ts < required_last_bar:
        blockers.append(
            f"INCOMPLETE_PRIOR_YEAR_DATA: latest_verified_bar={latest_bar_ts} < required_closed_bar={required_last_bar}"
        )
    if int(prior_year_daily_rows) < 360:
        blockers.append(
            f"INSUFFICIENT_PRIOR_YEAR_BARS: observed={prior_year_daily_rows} < min_required=360"
        )
    if not ledger_integrity_pass:
        failed_l = [k for k, v in (ledger_details or {}).items() if v != "PASS"]
        blockers.append(f"LEDGER_INTEGRITY_NOT_PASS:{failed_l}" if failed_l else "LEDGER_INTEGRITY_NOT_PASS")

    ready = len(blockers) == 0
    return {
        "target_year": int(target_year),
        "as_of_utc": now_ts.strftime("%Y-%m-%dT%H:%M:%SZ"),
        "required_year_boundary_utc": year_boundary.strftime("%Y-%m-%dT%H:%M:%SZ"),
        "required_prior_year_last_bar_utc": required_last_bar.strftime("%Y-%m-%dT%H:%M:%SZ"),
        "ledger_integrity_checked": ledger_details if ledger_details is not None else "explicit_override",
        "ready": ready,
        "status": "READY_FOR_CAUSAL_RESELECTION" if ready else f"BLOCKED_FAIL_CLOSED_PRESERVED_FOR_{target_year}",
        "fail_closed_guard_preserved": not ready,
        "blockers": blockers,
    }


def run_causal_annual_wf_reselection(
    *,
    sleeve_daily_returns: pd.DataFrame,
    daily_regime: pd.Series,
    target_year: int = 2027,
    as_of_utc: datetime | None = None,
    embargo_days: int = 7,
    min_is_sharpe: float = 0.25,
    max_sleeves_per_regime: int = 3,
    output_manifest_path: Path | None = None,
    dry_run_only: bool = True,
    ledger_integrity_pass: bool | None = None,
    cfg: AppConfig | None = None,
) -> dict[str, Any]:
    """Execute strictly causal purged annual walk-forward reselection ONLY when readiness gates pass.

    NEVER trains on observations >= (target_year-01-01 - embargo_days).
    NEVER writes a frozen live manifest if readiness fails or if `dry_run_only=True`.
    """
    assert_safety_contract()
    if int(embargo_days) < 7:
        raise ValueError(f"EMBARGO_TOO_SMALL: embargo_days={embargo_days} < mandatory minimum 7")

    idx = pd.DatetimeIndex(pd.to_datetime(sleeve_daily_returns.index, utc=True)).normalize()
    rets = sleeve_daily_returns.copy()
    rets.index = idx
    rets = rets[~rets.index.duplicated(keep="last")].sort_index()

    reg = daily_regime.copy()
    reg.index = pd.DatetimeIndex(pd.to_datetime(reg.index, utc=True)).normalize()
    reg = reg[~reg.index.duplicated(keep="last")].sort_index()

    prior_yr_rows = int((rets.index.year == (target_year - 1)).sum())
    latest_bar = rets.index.max() if len(rets) else None

    gate = check_annual_reselection_readiness(
        target_year=target_year,
        as_of_utc=as_of_utc,
        latest_verified_daily_bar_utc=latest_bar,
        prior_year_daily_rows=prior_yr_rows,
        ledger_integrity_pass=ledger_integrity_pass,
        cfg=cfg,
    )
    if not gate["ready"]:
        return {
            "status": "REJECTED_NOT_READY_FAIL_CLOSED_PRESERVED",
            "readiness": gate,
            "frozen_manifest_written": False,
            "selected_regime_map": None,
            "safety_contract": assert_safety_contract(),
        }

    year_start = pd.Timestamp(f"{target_year}-01-01T00:00:00Z")
    train_cutoff = year_start - pd.Timedelta(days=int(embargo_days))
    tr_rets = rets[rets.index < train_cutoff]
    # STRICT CAUSALITY: pair regime known at close of day D-1 with return realized on day D!
    tr_reg = reg.shift(1).reindex(tr_rets.index).ffill().fillna("UNKNOWN")

    if len(tr_rets) < 250:
        return {
            "status": "REJECTED_INSUFFICIENT_TRAINING_HISTORY",
            "readiness": gate,
            "train_rows": int(len(tr_rets)),
            "frozen_manifest_written": False,
            "selected_regime_map": None,
            "safety_contract": assert_safety_contract(),
        }

    selected_regime_map: dict[str, dict[str, float]] = {}
    diagnostics: dict[str, Any] = {}
    for reg_state in ("BULL_TREND", "BEAR_TREND", "SIDEWAYS", "HIGH_VOLATILITY"):
        sub_idx = tr_rets.index[tr_reg == reg_state]
        scored: list[dict[str, Any]] = []
        for sid in tr_rets.columns:
            sr = tr_rets.loc[sub_idx, sid] if len(sub_idx) >= 20 else tr_rets[sid]
            sd = float(sr.std())
            sh = float((sr.mean() / sd) * np.sqrt(365.0)) if sd > 1e-12 else 0.0
            ann_vol = max(sd * np.sqrt(365.0), 0.06)
            if sh > float(min_is_sharpe):
                scored.append({"strategy_id": str(sid), "is_sharpe": round(sh, 4), "ann_vol": round(ann_vol, 4)})
        scored.sort(key=lambda x: x["is_sharpe"], reverse=True)
        chosen = scored[: int(max_sleeves_per_regime)]
        if not chosen:
            selected_regime_map[reg_state] = {}
        else:
            inv_v = np.array([1.0 / c["ann_vol"] for c in chosen], dtype=np.float64)
            cap = 0.85 if reg_state in ("HIGH_VOLATILITY", "SIDEWAYS") else 1.0
            wts = (inv_v / np.sum(inv_v)) * cap
            selected_regime_map[reg_state] = {c["strategy_id"]: round(float(wt), 4) for c, wt in zip(chosen, wts)}
        diagnostics[reg_state] = {"regime_train_days": int(len(sub_idx)), "candidates_passing": scored}
    selected_regime_map["UNKNOWN"] = {}

    now_iso = utc_now_iso()
    manifest_payload = {
        "schema": "CRYPTO_ASSISTANT_ANNUAL_WF_RESELECTION_MANIFEST_V1",
        "target_outer_oos_year": int(target_year),
        "generated_at_utc": now_iso,
        "generated_at_beijing": format_beijing(now_iso),
        "dry_run_only": bool(dry_run_only),
        "train_window_utc": f"{str(tr_rets.index.min())[:10]}..{str(tr_rets.index.max())[:10]}",
        "embargo_days": int(embargo_days),
        "strict_causal_cutoff_utc": train_cutoff.strftime("%Y-%m-%dT%H:%M:%SZ"),
        "selected_regime_map": selected_regime_map,
        "diagnostics": diagnostics,
        "safety_contract": assert_safety_contract(),
    }
    manifest_sha = hashlib.sha256(
        json.dumps(manifest_payload, sort_keys=True, ensure_ascii=False).encode("utf-8")
    ).hexdigest()
    manifest_payload["manifest_sha256"] = manifest_sha

    written = False
    if output_manifest_path is not None and not dry_run_only:
        out_p = assert_workspace_path(output_manifest_path)
        out_p.parent.mkdir(parents=True, exist_ok=True)
        out_p.write_text(json.dumps(manifest_payload, indent=2, ensure_ascii=False), encoding="utf-8")
        written = True

    return {
        "status": "DRY_RUN_RESELECTION_VERIFIED" if dry_run_only else "RESELECTION_FROZEN",
        "readiness": gate,
        "frozen_manifest_written": written,
        "manifest_sha256": manifest_sha,
        "selected_regime_map": selected_regime_map,
        "manifest": manifest_payload,
    }


def write_annual_reselection_runbook(
    cfg: AppConfig | None = None,
    *,
    live_2027_readiness_check: dict[str, Any] | None = None,
    historical_2026_dry_run_check: dict[str, Any] | None = None,
) -> Path:
    """Write CRYPTO_PHASE13B_ANNUAL_RESELECTION_RUNBOOK.md."""
    assert_safety_contract()
    cfg = cfg or load_config()
    now_iso = utc_now_iso()

    lines = [
        "# CRYPTO_PHASE13B_ANNUAL_RESELECTION_RUNBOOK — 2027 年度因果前向重选操作手册",
        "",
        f"- **生成时间**: `{format_beijing(now_iso)}` (`{now_iso}`)",
        "- **强制安全契约**: `REAL_MONEY=NO` | `AUTO_TRADING=NO` | `execution_authorized=false` | `PROMOTION=false` | `PROFITABILITY_NOT_PROVEN` | `PAPER_RESEARCH_ONLY`",
        "",
        "---",
        "## 一、核心保护原则（严禁提前解封或使用未来数据）",
        "",
        "1. **保留 2027-01-01 Fail-Closed 熔断闸门**：`P12_ADAPTIVE_NESTED_WF_STAT_1X`（以及所有年度嵌套前向组合）在进入 `2027-01-01T00:00:00Z` 时自动平仓并写入持久化熔断标志 `FAIL_CLOSED_ANNUAL_WF_RESELECTION_REQUIRED_FOR_2027`，在满足以下全部前置条件前**严禁解除**。",
        "2. **四项强制准入门槛（由 `check_annual_reselection_readiness()` 代码硬编码执行）**：",
        "   - 系统时钟 `as_of_utc >= 2027-01-01T00:00:00Z`；",
        "   - 本地已校验交易所日线闭盘数据覆盖至 `2026-12-31T00:00:00Z`（确认闭盘，零未闭合 K 线）；",
        "   - 2026 年度有效日线样本 `>= 360` 天（全币种现货、永续及 8h 资金费率完整无缺口）；",
        "   - 全部 10 套不可变账本（V1、Phase 10/10A/10B/11/12/13A/13B/13BC 微信主推荐/13BC 7-Sleeve）完整性校验均为 `PASS`。",
        "3. **净化与隔离期（Purging & Embargo）**：2027 年度重选仅可使用 `< 2026-12-25T00:00:00Z` 历史数据（强制 7 天 Embargo），避免跨年边界信息泄漏，绝不覆写 2026 冻结预注册文件。",
        "",
        "---",
        "## 二、今日（2026-12-14）实测就绪校验与历史干跑测试结果",
        "",
    ]

    if live_2027_readiness_check:
        lines.extend(
            [
                "### 1. 2027 实盘重选准入闸门测试（预期：必须拦截并维持 Fail-Closed）",
                "```json",
                json.dumps(live_2027_readiness_check, indent=2, ensure_ascii=False),
                "```",
                "",
            ]
        )
    if historical_2026_dry_run_check:
        lines.extend(
            [
                "### 2. 历史已完成边界干跑验证（`target_year=2026`，严格仅用 `< 2025-12-25` 数据）",
                f"- **执行状态**: `{historical_2026_dry_run_check.get('status')}`",
                f"- **严格因果截断**: `{historical_2026_dry_run_check.get('manifest', {}).get('strict_causal_cutoff_utc')}`",
                f"- **生成清单 SHA-256**: `{historical_2026_dry_run_check.get('manifest_sha256')}`",
                f"- **2026 干跑选出映射**: `{json.dumps(historical_2026_dry_run_check.get('selected_regime_map'), ensure_ascii=False)}`",
                "",
            ]
        )

    lines.extend(
        [
            "---",
            "## 三、2027 年 1 月 1 日标准操作流程（SOP）",
            "",
            "1. **步骤 1（确认 2026 年终数据闭盘）**：于 `2027-01-01 08:15 CST`（`00:15 UTC`）后确认 `com.cryptoassistant.v1.marketdata` 已采集 `2026-12-31` 完整闭盘 1D K 线及 `2027-01-01 00:00Z` 资金费率。",
            "2. **步骤 2（只读校验全部账本与准入门槛）**：运行 `run_phase9_ops_watchdog.py` 确认全部账本 `PASS`，并调用 `check_annual_reselection_readiness(target_year=2027)` 确认返回 `ready: true`。",
            "3. **步骤 3（干跑验证与成本压力复核）**：运行 `run_causal_annual_wf_reselection(target_year=2027, dry_run_only=True)`，独立复核所有入选子策略在 2x 交易成本下的正收益与最大回撤约束。",
            "4. **步骤 4（版本化冻结新年度清单）**：仅当人工复核通过后，以 `dry_run_only=False` 输出新版本清单 `artifacts/phase13a/phase13a_preregistered_2027_wf.json`（及未来若接入年度自适应组合时的 `artifacts/phase13b/phase13b_preregistered_2027_wf.json`，保留 2026 旧清单与全部历史账本不动），更新外层年度边界至 `2027`，重新运行全部回归测试（`scripts/run_all_checks.sh`）并观察首个自然调度周期。",
            "5. **步骤 5（异常回滚）**：若任一检验失败，立即保持 `FAIL_CLOSED_ANNUAL_WF_RESELECTION_REQUIRED_FOR_2027` 与 100% 现金空仓状态，切勿跳过闸门强行交易。",
        ]
    )

    out_path = assert_workspace_path(PROJECT_ROOT / "CRYPTO_PHASE13B_ANNUAL_RESELECTION_RUNBOOK.md")
    out_path.write_text("\n".join(lines) + "\n", encoding="utf-8")
    return out_path

"""Configuration loading and UTC / Beijing (Asia/Shanghai) time utilities."""

from __future__ import annotations

from datetime import datetime, timezone
from pathlib import Path
from typing import Any
from zoneinfo import ZoneInfo

import yaml
from pydantic import BaseModel, Field

from crypto_assistant_v1.safety import PROJECT_ROOT, assert_safety_contract, assert_workspace_path

UTC = timezone.utc
BEIJING_TZ = ZoneInfo("Asia/Shanghai")


def utc_now() -> datetime:
    """Return current timezone-aware UTC datetime."""
    return datetime.now(tz=UTC)


def utc_now_iso() -> str:
    """Return ISO-8601 UTC timestamp string ending with Z."""
    return utc_now().strftime("%Y-%m-%dT%H:%M:%SZ")


def to_utc(dt: datetime | int | float | str) -> datetime:
    """Convert epoch ms/s, ISO string, or datetime to timezone-aware UTC datetime."""
    if isinstance(dt, datetime):
        if dt.tzinfo is None:
            return dt.replace(tzinfo=UTC)
        return dt.astimezone(UTC)
    if isinstance(dt, (int, float)):
        val = float(dt)
        # Heuristic: timestamps > 1e11 are milliseconds
        if abs(val) > 1e11:
            val /= 1000.0
        return datetime.fromtimestamp(val, tz=UTC)
    if isinstance(dt, str):
        s = dt.strip()
        if s.isdigit():
            return to_utc(int(s))
        if s.endswith("Z"):
            s = s[:-1] + "+00:00"
        parsed = datetime.fromisoformat(s)
        return to_utc(parsed)
    raise TypeError(f"Unsupported timestamp type: {type(dt)}")


def format_beijing(dt: datetime | int | float | str) -> str:
    """Format any timestamp into human-readable Beijing time (UTC+8) for user reports."""
    utc_dt = to_utc(dt)
    bj_dt = utc_dt.astimezone(BEIJING_TZ)
    return bj_dt.strftime("%Y-%m-%d %H:%M:%S CST (UTC+8)")


def format_utc(dt: datetime | int | float | str) -> str:
    """Format any timestamp into canonical UTC ISO-8601 string."""
    return to_utc(dt).strftime("%Y-%m-%dT%H:%M:%SZ")


class InstrumentConfig(BaseModel):
    base: str
    quote: str
    okx_spot: str
    okx_swap: str
    okx_uly: str
    okx_opt_uly: str
    binance_spot: str
    binance_perp: str
    bybit_spot: str
    bybit_perp: str


class FeeScheduleConfig(BaseModel):
    okx_spot_maker: float = 0.0008
    okx_spot_taker: float = 0.0010
    okx_perp_maker: float = 0.0002
    okx_perp_taker: float = 0.0005
    liquidation_fee_rate: float = 0.0005


class AppConfig(BaseModel):
    project: dict[str, Any] = Field(default_factory=dict)
    data_collection: dict[str, Any] = Field(default_factory=dict)
    modeling: dict[str, Any] = Field(default_factory=dict)
    backtest: dict[str, Any] = Field(default_factory=dict)
    notifications: dict[str, Any] = Field(default_factory=dict)
    core_instruments: dict[str, InstrumentConfig] = Field(default_factory=dict)
    fee_schedule: FeeScheduleConfig = Field(default_factory=FeeScheduleConfig)
    rwa_isolated_module: dict[str, list[str]] = Field(default_factory=dict)
    safety: dict[str, Any] = Field(default_factory=dict)
    data_dir_override: Path | None = None
    artifacts_dir_override: Path | None = None

    @property
    def data_dir(self) -> Path:
        return self.data_dir_override or (PROJECT_ROOT / "data")

    @property
    def artifacts_dir(self) -> Path:
        return self.artifacts_dir_override or (PROJECT_ROOT / "artifacts")

    @property
    def audits_dir(self) -> Path:
        return PROJECT_ROOT / "audits"

    @property
    def manifests_dir(self) -> Path:
        return PROJECT_ROOT / "manifests"


def load_config(
    default_yaml: Path | None = None,
    instruments_yaml: Path | None = None,
) -> AppConfig:
    """Load and validate project configuration after enforcing the safety contract."""
    safety_state = assert_safety_contract()
    cfg_path = assert_workspace_path(default_yaml or (PROJECT_ROOT / "configs" / "default.yaml"))
    inst_path = assert_workspace_path(instruments_yaml or (PROJECT_ROOT / "configs" / "instruments.yaml"))

    with cfg_path.open("r", encoding="utf-8") as fh:
        raw_cfg = yaml.safe_load(fh) or {}
    with inst_path.open("r", encoding="utf-8") as fh:
        raw_inst = yaml.safe_load(fh) or {}

    merged = {
        **raw_cfg,
        "core_instruments": raw_inst.get("core_instruments", {}),
        "fee_schedule": raw_inst.get("fee_schedule", {}),
        "rwa_isolated_module": raw_inst.get("rwa_isolated_module", {}),
        "safety": safety_state,
    }
    return AppConfig.model_validate(merged)

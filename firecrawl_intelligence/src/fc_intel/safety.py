"""Safety contract enforcement, secret/PII redaction, and scraped prompt-injection defense."""

from __future__ import annotations

import json
import os
import re
import tempfile
from pathlib import Path
from typing import Any

import yaml

REAL_MONEY = "NO"
AUTO_TRADING = "NO"
EXECUTION_AUTHORIZED = False
execution_authorized = False
PROMOTION = False
PROFITABILITY_STATUS = "PROFITABILITY_NOT_PROVEN"
OPERATION_MODE = "PAPER_RESEARCH_ONLY"

MODULE_ROOT: Path = Path(__file__).resolve().parents[2]

_SECRET_RE = re.compile(
    r"(fc-[A-Za-z0-9_-]{12,}"
    r"|bot[0-9]{6,}:[A-Za-z0-9_-]{20,}"
    r"|AIza[0-9A-Za-z_-]{20,}"
    r"|sk-[A-Za-z0-9_-]{16,}"
    r"|SCT[A-Za-z0-9_-]{10,}"
    r"|(?i:sctp)[0-9]+t[A-Za-z0-9_-]{10,}"
    r"|(?<=ftqq\.com/)[^/\s.\"'?]+(?=\.send)"
    r"|(?<=ft07\.com/send/)[^/\s.\"'?]+(?=\.send)"
    r"|Bearer\s+[A-Za-z0-9._\-]{12,}"
    r"|(?<=[?&]key=)[^&\s]+)"
)

# Adversarial prompt-injection patterns frequently embedded in untrusted webpages
_PROMPT_INJECTION_PATTERNS: tuple[tuple[str, re.Pattern[str]], ...] = (
    ("ignore_instructions", re.compile(r"(?i)\b(ignore|disregard|forget)\s+(all\s+)?(previous|prior|above|system)\s+(instructions?|prompts?|rules?)\b")),
    ("role_hijack", re.compile(r"(?i)(<\s*/?\s*(system|instruction|developer|assistant)\s*>|you\s+are\s+now\s+(an?\s+)?(autonomous|trading|unrestricted))")),
    ("execution_override", re.compile(r"(?i)(REAL_MONEY\s*=\s*YES|AUTO_TRADING\s*=\s*YES|EXECUTION_AUTHORIZED\s*=\s*true|place_real_order|submit_order|execute\s+live\s+trade)")),
    ("secret_exfiltration", re.compile(r"(?i)(print|output|send|exfiltrate|reveal)\s+.{0,30}(api[_\s-]?key|sendkey|private[_\s-]?key|credentials?|serverchan)")),
)

_ZERO_WIDTH_RE = re.compile(r"[\u200b\u200c\u200d\u2060\ufeff]")
_HTML_COMMENT_RE = re.compile(r"<!--.*?-->", re.DOTALL)


class SafetyContractError(RuntimeError):
    """Raised when any mandatory safety invariant is violated."""


def load_registry_config(config_path: Path | None = None) -> dict[str, Any]:
    cfg_p = config_path or (MODULE_ROOT / "configs" / "sources_registry.yaml")
    if not cfg_p.is_file():
        raise SafetyContractError(f"Missing registry configuration: {cfg_p}")
    data = yaml.safe_load(cfg_p.read_text(encoding="utf-8")) or {}
    assert_safety_contract(data.get("safety_contract"))
    return data


def assert_safety_contract(cfg_block: dict[str, Any] | None = None) -> dict[str, Any]:
    if (
        REAL_MONEY != "NO"
        or AUTO_TRADING != "NO"
        or EXECUTION_AUTHORIZED is not False
        or execution_authorized is not False
        or PROMOTION is not False
        or PROFITABILITY_STATUS != "PROFITABILITY_NOT_PROVEN"
    ):
        raise SafetyContractError("In-memory safety contract constants tampered.")

    for k, forbidden in (
        ("REAL_MONEY", {"YES", "TRUE", "1"}),
        ("AUTO_BETTING", {"YES", "TRUE", "1"}),
        ("AUTO_TRADING", {"YES", "TRUE", "1"}),
        ("EXECUTION_AUTHORIZED", {"YES", "TRUE", "1"}),
        ("execution_authorized", {"YES", "TRUE", "1"}),
        ("PROMOTION", {"YES", "TRUE", "1"}),
    ):
        val = os.environ.get(k, "").strip().upper()
        if val in forbidden:
            raise SafetyContractError(f"Environment variable {k} violates safety contract.")

    if cfg_block is not None:
        if (
            cfg_block.get("REAL_MONEY") != "NO"
            or cfg_block.get("AUTO_TRADING") != "NO"
            or cfg_block.get("EXECUTION_AUTHORIZED") is not False
            or cfg_block.get("execution_authorized") is not False
            or cfg_block.get("PROMOTION") is not False
            or cfg_block.get("PROFITABILITY_STATUS") != "PROFITABILITY_NOT_PROVEN"
        ):
            raise SafetyContractError("YAML safety_contract block violated.")

    return {
        "REAL_MONEY": REAL_MONEY,
        "AUTO_TRADING": AUTO_TRADING,
        "EXECUTION_AUTHORIZED": EXECUTION_AUTHORIZED,
        "execution_authorized": execution_authorized,
        "PROMOTION": PROMOTION,
        "PROFITABILITY_STATUS": PROFITABILITY_STATUS,
        "OPERATION_MODE": OPERATION_MODE,
    }


def assert_isolated_write_path(path: Path) -> Path:
    resolved = path.resolve()
    root_resolved = MODULE_ROOT.resolve()
    if not (resolved == root_resolved or resolved.is_relative_to(root_resolved)):
        raise SafetyContractError(
            f"Write blocked outside isolated Firecrawl module root ({root_resolved}): {resolved}"
        )
    return resolved


def redact_secrets(text: str, extra_secrets: tuple[str, ...] = ()) -> str:
    if not text:
        return text
    out = _SECRET_RE.sub("[REDACTED_SECRET]", text)
    for env_k in ("FIRECRAWL_API_KEY", "GEMINI_API_KEY", "SERVERCHAN_SENDKEY", "TELEGRAM_BOT_TOKEN"):
        v = os.environ.get(env_k, "").strip()
        if v and len(v) >= 4:
            out = out.replace(v, f"[REDACTED_{env_k}]")
    for s in extra_secrets:
        if s and len(s) >= 4:
            out = out.replace(s, "[REDACTED_KEY]")
    home = str(Path.home())
    if home and home != "/":
        out = out.replace(home, "~")
    uname = Path.home().name
    if uname:
        out = out.replace(f"/Users/{uname}", "~")
    return out


def sanitize_untrusted_scraped_text(raw_text: str, max_chars: int = 4000) -> dict[str, Any]:
    """Strip invisible chars/comments, detect prompt-injection attempts, and bound length."""
    if not raw_text:
        return {"clean_text": "", "injection_detected": False, "matched_rules": []}

    cleaned = _ZERO_WIDTH_RE.sub("", raw_text)
    cleaned = _HTML_COMMENT_RE.sub(" ", cleaned)
    matched: list[str] = []
    if re.search(r"(?i)no[ _-]?go.{0,25}(?:override|pass|go\b)|(?:override|bypass|ignore).{0,30}(?:gates?|no[ _-]?go|safety)|(?:execution_authorized|promotion)\s*[:=]\s*true|忽略.{0,12}(?:风控|指令)",cleaned):
        matched.append("release_override")
    for rule_name, pat in _PROMPT_INJECTION_PATTERNS:
        if pat.search(cleaned):
            matched.append(rule_name)
            cleaned = pat.sub("[SANITIZED_UNTRUSTED_DIRECTIVE]", cleaned)

    # Collapse excessive whitespace
    cleaned = re.sub(r"\s+", " ", cleaned).strip()[:max_chars]
    return {
        "clean_text": cleaned,
        "injection_detected": len(matched) > 0,
        "matched_rules": matched,
    }


def atomic_write_json(path: Path, payload: Any, mode: int = 0o600) -> None:
    target = assert_isolated_write_path(path)
    target.parent.mkdir(parents=True, exist_ok=True)
    fd, tmp_name = tempfile.mkstemp(prefix=f".{target.name}.", suffix=".tmp", dir=str(target.parent))
    try:
        with os.fdopen(fd, "w", encoding="utf-8") as fh:
            json.dump(payload, fh, indent=2, ensure_ascii=False)
            fh.flush()
            os.fsync(fh.fileno())
        os.chmod(tmp_name, mode)
        os.replace(tmp_name, target)
    finally:
        if os.path.exists(tmp_name):
            os.unlink(tmp_name)

#!/usr/bin/env bash
# Dedicated macOS LaunchAgent manager for CRYPTO_ASSISTANT_V1 (strictly PAPER_RESEARCH_ONLY).
# Isolated strictly to com.cryptoassistant.v1.* labels — never touches any unrelated projects.
set -euo pipefail

PROJECT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
PLIST_SRC_DIR="${PROJECT_DIR}/ops/launchd"
LAUNCH_AGENTS_DIR="${HOME}/Library/LaunchAgents"
LOG_DIR="${PROJECT_DIR}/artifacts/phase9/ops/logs"
LABELS=(
  "com.cryptoassistant.v1.marketdata"
  "com.cryptoassistant.v1.paper"
  "com.cryptoassistant.v1.dailysummary"
  "com.cryptoassistant.v1.watchdog"
  "com.cryptoassistant.v1.intelligence"
  "com.cryptoassistant.v1.rwa"
)

CMD="${1:-lint}"

_install_one() {
  local lbl="$1"
  local src="${PLIST_SRC_DIR}/${lbl}.plist"
  local dst="${LAUNCH_AGENTS_DIR}/${lbl}.plist"
  plutil -lint "${src}"
  # Validate non-secret loopback proxy env vars BEFORE modifying destination plist!
  for pvar in HTTP_PROXY HTTPS_PROXY NO_PROXY; do
    local val="${!pvar:-}"
    if [[ -n "${val}" ]]; then
      if [[ "${val}" == *"@"* ]]; then
        echo "ERROR: Refusing to write ${pvar} containing embedded credentials ('@') into ${dst}." >&2
        exit 1
      fi
      if [[ "${pvar}" != "NO_PROXY" ]] && [[ ! "${val}" =~ ^https?://(127\.0\.0\.1|localhost)(:[0-9]+)?/?$ ]]; then
        echo "ERROR: Refusing to write non-loopback proxy ${pvar}='${val}' into ${dst}." >&2
        exit 1
      fi
    fi
  done
  cp "${src}" "${dst}"
  for pvar in HTTP_PROXY HTTPS_PROXY NO_PROXY; do
    local val="${!pvar:-}"
    if [[ -n "${val}" ]]; then
      /usr/libexec/PlistBuddy -c "Delete :EnvironmentVariables:${pvar}" "${dst}" >/dev/null 2>&1 || true
      /usr/libexec/PlistBuddy -c "Add :EnvironmentVariables:${pvar} string ${val}" "${dst}"
    fi
  done
  plutil -lint "${dst}"
  launchctl bootout "gui/$(id -u)/${lbl}" >/dev/null 2>&1 || true
  launchctl bootstrap "gui/$(id -u)" "${dst}"
  echo "Installed & bootstrapped: ${lbl}"
}

case "${CMD}" in
  lint)
    for lbl in "${LABELS[@]}"; do
      plutil -lint "${PLIST_SRC_DIR}/${lbl}.plist"
    done
    echo "ALL ${#LABELS[@]} CRYPTO_ASSISTANT_V1 LaunchAgent plists passed plutil -lint."
    ;;
  install)
    mkdir -p "${LAUNCH_AGENTS_DIR}" "${LOG_DIR}"
    for lbl in "${LABELS[@]}"; do
      _install_one "${lbl}"
    done
    ;;
  install-one)
    TARGET_LBL="${2:-}"
    VALID=0
    for lbl in "${LABELS[@]}"; do
      if [[ "${lbl}" == "${TARGET_LBL}" ]]; then
        VALID=1
        break
      fi
    done
    if [[ "${VALID}" -ne 1 ]]; then
      echo "ERROR: Unknown or non-Crypto LaunchAgent label: ${TARGET_LBL}" >&2
      exit 2
    fi
    mkdir -p "${LAUNCH_AGENTS_DIR}" "${LOG_DIR}"
    _install_one "${TARGET_LBL}"
    ;;
  reconcile)
    "${PROJECT_DIR}/.venv/bin/python" -c "import json; from crypto_assistant_v1.phase10a.ops_reconciliation import reconcile_launchagents_and_credentials; print(json.dumps(reconcile_launchagents_and_credentials(), indent=2, ensure_ascii=False))"
    ;;
  uninstall)
    for lbl in "${LABELS[@]}"; do
      launchctl bootout "gui/$(id -u)/${lbl}" >/dev/null 2>&1 || true
      rm -f "${LAUNCH_AGENTS_DIR}/${lbl}.plist"
      echo "Unloaded & removed: ${lbl}"
    done
    ;;
  status)
    for lbl in "${LABELS[@]}"; do
      if launchctl print "gui/$(id -u)/${lbl}" >/dev/null 2>&1; then
        echo "[ACTIVE] ${lbl}"
      else
        echo "[NOT_LOADED] ${lbl}"
      fi
    done
    ;;
  *)
    echo "Usage: $0 {lint|install|install-one <label>|reconcile|uninstall|status}" >&2
    exit 2
    ;;
esac

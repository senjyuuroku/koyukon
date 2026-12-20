#!/usr/bin/env bash
set -euo pipefail

SERVICE_NAME="seiji-seikana.service"
UNIT_DIR="${XDG_CONFIG_HOME:-$HOME/.config}/systemd/user"
UNIT_PATH="${UNIT_DIR}/${SERVICE_NAME}"
REPO_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
PYTHON_BIN="${REPO_DIR}/.venv/bin/python"
DASHBOARD_SCRIPT="${REPO_DIR}/scripts/dashboard.py"
HOST="${SEIJI_HOST:-0.0.0.0}"
PORT="${SEIJI_PORT:-8765}"

usage() {
  cat <<EOF
Usage: $(basename "$0") [--install | --uninstall | --status]

Manage the systemd user service for seiji-seikana dashboard/API server.
  --install     Write ${UNIT_PATH}, reload systemd --user, and enable/start ${SERVICE_NAME}
  --uninstall   Stop/disable ${SERVICE_NAME}, remove ${UNIT_PATH}, and reload systemd --user
  --status      Show systemd --user status for ${SERVICE_NAME}
EOF
}

require_systemctl() {
  if ! command -v systemctl >/dev/null 2>&1; then
    echo "Error: systemctl not found on PATH." >&2
    exit 1
  fi
}

install_service() {
  require_systemctl
  if [[ ! -x "${PYTHON_BIN}" ]]; then
    echo "Error: Python virtualenv binary not found at ${PYTHON_BIN}" >&2
    exit 1
  fi
  if [[ ! -f "${DASHBOARD_SCRIPT}" ]]; then
    echo "Error: Dashboard script not found at ${DASHBOARD_SCRIPT}" >&2
    exit 1
  fi

  mkdir -p "${UNIT_DIR}"
  cat > "${UNIT_PATH}" <<EOF
[Unit]
Description=古猶今 (seiji-seikana) Local Orthography Conversion Server & Dashboard
After=network-online.target

[Service]
Type=simple
WorkingDirectory=${REPO_DIR}
Environment=PYTHONUNBUFFERED=1
ExecStart=${PYTHON_BIN} ${DASHBOARD_SCRIPT} --host ${HOST} --port ${PORT}
Restart=on-failure
RestartSec=3

[Install]
WantedBy=default.target
EOF

  echo "Wrote ${UNIT_PATH}"
  systemctl --user daemon-reload
  systemctl --user enable --now "${SERVICE_NAME}"
  echo "Enabled and started ${SERVICE_NAME}."
  echo "Tip: run 'loginctl enable-linger \"\$USER\"' if you want it to run outside active login sessions."
}

uninstall_service() {
  require_systemctl
  systemctl --user disable --now "${SERVICE_NAME}" 2>/dev/null || true
  if [[ -f "${UNIT_PATH}" ]]; then
    rm -f "${UNIT_PATH}"
    echo "Removed ${UNIT_PATH}"
  else
    echo "Unit file not present at ${UNIT_PATH}"
  fi
  systemctl --user daemon-reload
  echo "Uninstalled ${SERVICE_NAME}."
}

status_service() {
  require_systemctl
  echo "Unit path: ${UNIT_PATH}"
  systemctl --user status "${SERVICE_NAME}" --no-pager
}

case "${1:-}" in
  --install)
    install_service
    ;;
  --uninstall)
    uninstall_service
    ;;
  --status)
    status_service
    ;;
  -h|--help)
    usage
    ;;
  *)
    usage >&2
    exit 2
    ;;
esac

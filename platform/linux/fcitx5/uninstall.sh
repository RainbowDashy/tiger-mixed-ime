#!/usr/bin/env bash
set -euo pipefail

MODE="user"
REMOVE_SERVICE=0

usage() {
    echo "Usage: ./uninstall.sh [--user | --system] [--remove-service]"
}

while [[ $# -gt 0 ]]; do
    case "$1" in
        --user) MODE="user"; shift ;;
        --system) MODE="system"; shift ;;
        --remove-service) REMOVE_SERVICE=1; shift ;;
        -h|--help) usage; exit 0 ;;
        *) echo "Unknown option: $1" >&2; usage >&2; exit 1 ;;
    esac
done

PREFIX="${HOME}/.local"
RM_CMD=(rm -f)
if [[ "${MODE}" == "system" ]]; then
    PREFIX="/usr"
    [[ "${EUID}" -ne 0 ]] && RM_CMD=(sudo rm -f)
fi

for libdir in lib lib64 lib/x86_64-linux-gnu lib/aarch64-linux-gnu; do
    SO_PATH="${PREFIX}/${libdir}/fcitx5/tiger-mixed-ime.so"
    [[ -e "${SO_PATH}" ]] && "${RM_CMD[@]}" "${SO_PATH}"
done

for conf in \
    "${PREFIX}/share/fcitx5/addon/tiger-mixed-ime-addon.conf" \
    "${PREFIX}/share/fcitx5/inputmethod/tiger-mixed-ime.conf"; do
    [[ -e "${conf}" ]] && "${RM_CMD[@]}" "${conf}"
done

if [[ "${REMOVE_SERVICE}" -eq 1 ]]; then
    if [[ "${MODE}" == "system" ]]; then
        UNIT_PATH="/usr/lib/systemd/user/tiger-mixed-ime-daemon.service"
    else
        UNIT_PATH="${HOME}/.config/systemd/user/tiger-mixed-ime-daemon.service"
    fi
    if [[ "${EUID}" -ne 0 ]] && command -v systemctl >/dev/null 2>&1; then
        systemctl --user disable --now tiger-mixed-ime-daemon.service 2>/dev/null || true
    fi
    if [[ -e "${UNIT_PATH}" ]]; then
        "${RM_CMD[@]}" "${UNIT_PATH}"
        if [[ "${EUID}" -ne 0 ]] && command -v systemctl >/dev/null 2>&1; then
            systemctl --user daemon-reload || true
        fi
    fi
fi

echo "Uninstall complete. Restart Fcitx5 with: fcitx5 -r -d"

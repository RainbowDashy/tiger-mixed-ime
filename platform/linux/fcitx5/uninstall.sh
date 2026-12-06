#!/usr/bin/env bash
set -euo pipefail

MODE="user"
REMOVE_SERVICE=0

usage() {
    cat <<'EOF'
Usage: ./uninstall.sh [--user | --system] [--remove-service]

Options:
  --user            Uninstall from ~/.local (default)
  --system          Uninstall from /usr (uses sudo if not root)
  --remove-service  Also stop, disable, and remove ~/.config/systemd/user/tiger-mixed-ime-daemon.service
  -h, --help        Show this help message
EOF
}

while [[ $# -gt 0 ]]; do
    case "$1" in
        --user)
            MODE="user"
            shift
            ;;
        --system)
            MODE="system"
            shift
            ;;
        --remove-service)
            REMOVE_SERVICE=1
            shift
            ;;
        -h|--help)
            usage
            exit 0
            ;;
        *)
            echo "Unknown option: $1" >&2
            usage >&2
            exit 1
            ;;
    esac
done

if [[ "${MODE}" == "system" ]]; then
    PREFIX="/usr"
    if [[ "${EUID}" -ne 0 ]]; then
        RM_CMD=(sudo rm -f)
    else
        RM_CMD=(rm -f)
    fi
else
    PREFIX="${HOME}/.local"
    RM_CMD=(rm -f)
fi

echo "==> Removing Fcitx5 addon files from ${PREFIX}"
for libdir in lib lib64 lib/x86_64-linux-gnu lib/aarch64-linux-gnu; do
    SO_PATH="${PREFIX}/${libdir}/fcitx5/tiger-mixed-ime.so"
    if [[ -e "${SO_PATH}" ]]; then
        echo "  removing ${SO_PATH}"
        "${RM_CMD[@]}" "${SO_PATH}"
    fi
done

for conf in \
    "${PREFIX}/share/fcitx5/addon/tiger-mixed-ime-addon.conf" \
    "${PREFIX}/share/fcitx5/inputmethod/tiger-mixed-ime.conf"; do
    if [[ -e "${conf}" ]]; then
        echo "  removing ${conf}"
        "${RM_CMD[@]}" "${conf}"
    fi
done

if [[ "${REMOVE_SERVICE}" -eq 1 ]]; then
    UNIT_PATH="${HOME}/.config/systemd/user/tiger-mixed-ime-daemon.service"
    if command -v systemctl >/dev/null 2>&1; then
        systemctl --user disable --now tiger-mixed-ime-daemon.service 2>/dev/null || true
    fi
    if [[ -e "${UNIT_PATH}" ]]; then
        echo "  removing ${UNIT_PATH}"
        rm -f "${UNIT_PATH}"
        if command -v systemctl >/dev/null 2>&1; then
            systemctl --user daemon-reload || true
        fi
    fi
fi

echo "Uninstall complete. Restart Fcitx5 with: fcitx5 -r -d"

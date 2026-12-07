#!/usr/bin/env bash
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
BUILD_DIR="${SCRIPT_DIR}/build"
MODE="user"
INSTALL_SERVICE=1

usage() {
    echo "Usage: ./install.sh [--user | --system] [--no-service]"
}

while [[ $# -gt 0 ]]; do
    case "$1" in
        --user) MODE="user"; shift ;;
        --system) MODE="system"; shift ;;
        --no-service) INSTALL_SERVICE=0; shift ;;
        -h|--help) usage; exit 0 ;;
        *) echo "Unknown option: $1" >&2; usage >&2; exit 1 ;;
    esac
done

PREFIX="${HOME}/.local"
[[ "${MODE}" == "system" ]] && PREFIX="/usr"

cmake -S "${SCRIPT_DIR}" -B "${BUILD_DIR}" \
    -DCMAKE_BUILD_TYPE=Release \
    -DCMAKE_INSTALL_PREFIX="${PREFIX}" \
    -DBUILD_TESTING=OFF
cmake --build "${BUILD_DIR}" --parallel

if [[ "${MODE}" == "system" && "${EUID}" -ne 0 ]]; then
    sudo cmake --install "${BUILD_DIR}"
else
    cmake --install "${BUILD_DIR}"
fi

if [[ "${INSTALL_SERVICE}" -eq 1 ]]; then
    if [[ "${MODE}" == "system" ]]; then
        UNIT_DIR="/usr/lib/systemd/user"
        if [[ "${EUID}" -ne 0 ]]; then
            sudo mkdir -p "${UNIT_DIR}"
            sudo cp "${SCRIPT_DIR}/systemd/tiger-mixed-ime-daemon.service" "${UNIT_DIR}/tiger-mixed-ime-daemon.service"
        else
            mkdir -p "${UNIT_DIR}"
            cp "${SCRIPT_DIR}/systemd/tiger-mixed-ime-daemon.service" "${UNIT_DIR}/tiger-mixed-ime-daemon.service"
        fi
    else
        UNIT_DIR="${HOME}/.config/systemd/user"
        mkdir -p "${UNIT_DIR}"
        cp "${SCRIPT_DIR}/systemd/tiger-mixed-ime-daemon.service" "${UNIT_DIR}/tiger-mixed-ime-daemon.service"
    fi
    if [[ "${EUID}" -ne 0 ]] && command -v systemctl >/dev/null 2>&1; then
        systemctl --user daemon-reload || true
    fi
fi

echo "Installed to ${PREFIX}. Enable daemon with 'systemctl --user enable --now tiger-mixed-ime-daemon.service' and restart Fcitx5 ('fcitx5 -r -d')."

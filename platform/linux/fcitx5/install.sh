#!/usr/bin/env bash
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
BUILD_DIR="${SCRIPT_DIR}/build"
MODE="user"
INSTALL_SERVICE=1

usage() {
    cat <<'EOF'
Usage: ./install.sh [--user | --system] [--no-service]

Options:
  --user         Install Fcitx5 addon to ~/.local (default, no root required)
  --system       Install Fcitx5 addon to /usr (uses sudo if not root)
  --no-service   Skip installing ~/.config/systemd/user/tiger-mixed-ime-daemon.service
  -h, --help     Show this help message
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
        --no-service)
            INSTALL_SERVICE=0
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
else
    PREFIX="${HOME}/.local"
fi

echo "==> Configuring fcitx5-tiger-mixed-ime (prefix=${PREFIX})"
cmake -S "${SCRIPT_DIR}" -B "${BUILD_DIR}" \
    -DCMAKE_BUILD_TYPE=Release \
    -DCMAKE_INSTALL_PREFIX="${PREFIX}" \
    -DBUILD_TESTING=OFF

echo "==> Building fcitx5-tiger-mixed-ime"
cmake --build "${BUILD_DIR}" --parallel

echo "==> Installing fcitx5-tiger-mixed-ime to ${PREFIX}"
if [[ "${MODE}" == "system" && "${EUID}" -ne 0 ]]; then
    sudo cmake --install "${BUILD_DIR}"
else
    cmake --install "${BUILD_DIR}"
fi

if [[ "${INSTALL_SERVICE}" -eq 1 ]]; then
    UNIT_DIR="${HOME}/.config/systemd/user"
    mkdir -p "${UNIT_DIR}"
    cp "${SCRIPT_DIR}/systemd/tiger-mixed-ime-daemon.service" "${UNIT_DIR}/tiger-mixed-ime-daemon.service"
    echo "==> Installed systemd user unit: ${UNIT_DIR}/tiger-mixed-ime-daemon.service"
    if command -v systemctl >/dev/null 2>&1; then
        systemctl --user daemon-reload || true
        echo "    Enable & start daemon with:"
        echo "      systemctl --user enable --now tiger-mixed-ime-daemon.service"
    fi
fi

cat <<EOF

Installation complete!
Next steps:
  1. Ensure 'tiger-mixed-ime-daemon' is built and installed (e.g. ~/.local/bin/tiger-mixed-ime-daemon):
       cargo build --release --bin tiger-mixed-ime-daemon
       install -Dm755 target/release/tiger-mixed-ime-daemon ~/.local/bin/tiger-mixed-ime-daemon
  2. Start the daemon:
       systemctl --user enable --now tiger-mixed-ime-daemon.service
  3. Restart Fcitx5 and add "tiger-mixed-ime" in fcitx5-configtool:
       fcitx5 -r -d
EOF

#!/bin/bash
# GLIM Navigation — single entry point
# Usage:
#   ./run.sh record     — Record a map using GLIM SLAM
#   ./run.sh convert    — Convert a PCD file to 2D grid
#   ./run.sh navigate   — Start navigation with web UI
#   ./run.sh auto       — Full pipeline (record if no map, then navigate)
#   ./run.sh            — Show help

set -e

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"

# Source ROS2
if [ -f /opt/ros/jazzy/setup.bash ]; then
    source /opt/ros/jazzy/setup.bash
fi
if [ -f /home/beaver/ws_livox/install/setup.bash ]; then
    source /home/beaver/ws_livox/install/setup.bash
fi

# Use system Python 3.12 (ROS2 Jazzy compatible)
PYTHON=/usr/bin/python3.12

LIVOX_PID=""

cleanup() {
    if [ -z "$LIVOX_PID" ]; then
        return
    fi
    if ! kill -0 "$LIVOX_PID" 2>/dev/null; then
        return
    fi
    echo ""
    echo "Stopping Livox driver (PID $LIVOX_PID)..."
    # ros2 launch のプロセスグループに SIGINT を送り、子プロセス（rviz2, driver）も終了させる
    PGID=$(ps -o pgid= -p "$LIVOX_PID" 2>/dev/null | tr -d ' ')
    if [ -n "$PGID" ]; then
        kill -INT -"$PGID" 2>/dev/null || true
    fi
    kill -INT "$LIVOX_PID" 2>/dev/null || true
    for _ in 1 2 3 4 5; do
        kill -0 "$LIVOX_PID" 2>/dev/null || break
        sleep 0.5
    done
    if kill -0 "$LIVOX_PID" 2>/dev/null; then
        echo "Force killing Livox driver..."
        [ -n "$PGID" ] && kill -KILL -"$PGID" 2>/dev/null || true
        kill -KILL "$LIVOX_PID" 2>/dev/null || true
    fi
    wait "$LIVOX_PID" 2>/dev/null || true
}
trap cleanup EXIT INT TERM

start_livox() {
    echo "Starting Livox MID-360 driver..."
    ros2 launch livox_ros_driver2 rviz_MID360_launch.py &
    LIVOX_PID=$!
    sleep 2
    if ! kill -0 "$LIVOX_PID" 2>/dev/null; then
        echo "WARNING: Livox driver failed to start"
        LIVOX_PID=""
    else
        echo "Livox driver started (PID $LIVOX_PID)"
    fi
}

CMD="${1:-}"

cd "$SCRIPT_DIR"

case "$CMD" in
    record|navigate|auto)
        start_livox
        $PYTHON -m glim_nav.main "$@"
        ;;
    *)
        $PYTHON -m glim_nav.main "$@"
        ;;
esac

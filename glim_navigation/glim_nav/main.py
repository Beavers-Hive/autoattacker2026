"""Main orchestrator: ties together map conversion, ROS2 navigator, and web UI."""

import argparse
import json
import os
import signal
import subprocess
import sys
import threading
import time
from pathlib import Path

SCRIPT_DIR = Path(__file__).parent.parent.resolve()
DEFAULT_MAP_DIR = SCRIPT_DIR / "maps"
DEFAULT_CONFIG = Path("/home/beaver/glim_test/config")
DEFAULT_PCD_GLOB = "*.pcd"


def cmd_record(args):
    """Phase 1: Run GLIM to record a map."""
    print("=" * 60)
    print("  GLIM Map Recording")
    print("=" * 60)
    print(f"  Config:     {args.config}")
    print(f"  Output dir: {args.map_dir}")
    print()
    print("  手順:")
    print("    1) 最初の5秒間はロボットを動かさないでください（IMU初期化）")
    print("    2) ゆっくりロボットを動かして地図を構築")
    print("    3) 録画が終わったら Ctrl+C を押して保存・終了")
    print()
    print("  ★ Ctrl+C で録画完了 → 地図変換 → ナビゲーション起動")
    print("=" * 60)

    map_dir = Path(args.map_dir)
    map_dir.mkdir(parents=True, exist_ok=True)

    env = os.environ.copy()
    glim_cmd = [
        "ros2", "run", "glim_ros", "glim_rosnode",
        "--ros-args",
        "-p", f"config_path:={args.config}",
    ]

    print(f"\nStarting: {' '.join(glim_cmd)}\n")
    print("  ** Keep the robot STATIONARY for the first 5 seconds **")
    print("  ** Then move slowly to build the map **\n")
    proc = subprocess.Popen(glim_cmd, env=env)

    try:
        ret = proc.wait()
    except KeyboardInterrupt:
        print("\nStopping GLIM...")
        proc.send_signal(signal.SIGINT)
        try:
            proc.wait(timeout=10)
        except subprocess.TimeoutExpired:
            proc.kill()
            proc.wait()
        ret = 0

    if ret != 0 and ret is not None:
        print(f"\nWARNING: GLIM exited with code {ret}")
        print("  This often happens when:")
        print("    - The robot was moved during IMU initialization (keep still for 5 sec)")
        print("    - LiDAR data was not arriving (check Livox driver)")
        print("    - The environment had too few features for matching")
        print("  Will still search for saved data...\n")

    _find_and_convert_map(map_dir, args.resolution, args.z_min, args.z_max)


def _find_and_convert_map(map_dir, resolution, z_min, z_max):
    """Search for GLIM dump directories or PCD files and convert the best one found."""
    search_dirs = [
        Path("/tmp"),
        Path.home(),
        Path.cwd(),
        map_dir,
    ]

    # 1) Look for GLIM dump directories (contain numbered submap dirs with points_compact.bin)
    dump_candidates = []
    for d in search_dirs:
        for dump_dir in d.glob("**/dump"):
            if dump_dir.is_dir() and any(
                (sub / "points_compact.bin").exists()
                for sub in dump_dir.iterdir()
                if sub.is_dir() and sub.name.isdigit()
            ):
                dump_candidates.append(dump_dir)

    if dump_candidates:
        dump_candidates.sort(key=lambda p: p.stat().st_mtime, reverse=True)
        latest = dump_candidates[0]
        print(f"\nFound GLIM dump: {latest}")
        print(f"  (modified: {time.ctime(latest.stat().st_mtime)})")
        _convert_glim_dump(str(latest), str(map_dir), resolution, z_min, z_max)
        return

    # 2) Fall back to PCD files
    pcd_candidates = []
    for d in search_dirs:
        pcd_candidates.extend(d.glob("**/dump/**/*.pcd"))
        pcd_candidates.extend(d.glob("**/*map*.pcd"))

    if pcd_candidates:
        pcd_candidates.sort(key=lambda p: p.stat().st_mtime, reverse=True)
        latest = pcd_candidates[0]
        print(f"\nFound PCD: {latest}")
        print(f"  (modified: {time.ctime(latest.stat().st_mtime)})")
        _convert_pcd(str(latest), str(map_dir), resolution, z_min, z_max)
        return

    print("\nNo GLIM dump or PCD files found automatically.")
    print("Please convert manually:")
    print(f"  python -m glim_nav.main convert --pcd <path_to.pcd> --output {map_dir}")


def _convert_glim_dump(dump_dir, output_dir, resolution, z_min, z_max):
    from .map_converter import glim_dump_to_occupancy_grid
    print(f"\nConverting GLIM dump to 2D map (resolution={resolution}m)...")
    glim_dump_to_occupancy_grid(dump_dir, output_dir, resolution=resolution, z_min=z_min, z_max=z_max)
    print("Map conversion complete!")


def _convert_pcd(pcd_path, output_dir, resolution, z_min, z_max):
    from .map_converter import pcd_to_occupancy_grid
    print(f"\nConverting PCD to 2D map (resolution={resolution}m)...")
    pcd_to_occupancy_grid(pcd_path, output_dir, resolution=resolution, z_min=z_min, z_max=z_max)
    print("Map conversion complete!")


def cmd_convert(args):
    """Convert a PCD file or GLIM dump directory to 2D occupancy grid."""
    src = Path(args.pcd)
    if src.is_dir():
        _convert_glim_dump(str(src), args.output, args.resolution, args.z_min, args.z_max)
    else:
        _convert_pcd(str(src), args.output, args.resolution, args.z_min, args.z_max)


def cmd_navigate(args):
    """Phase 2: Run navigation with web UI + GLIM for localization."""
    map_dir = Path(args.map_dir)
    meta_path = map_dir / "map_meta.json"

    if not meta_path.exists():
        print(f"Error: No map found at {map_dir}")
        print("Run 'record' first, or 'convert' a PCD file.")
        sys.exit(1)

    print("=" * 60)
    print("  GLIM Navigation")
    print("=" * 60)

    config_path = getattr(args, "config", str(DEFAULT_CONFIG))

    # Start GLIM for real-time localization (pose estimation)
    glim_proc = _start_glim_localization(config_path)

    try:
        import rclpy
    except ImportError as e:
        print(f"Error: Failed to import rclpy: {e}")
        _stop_glim(glim_proc)
        sys.exit(1)

    from .navigator import Navigator
    from .web_server import create_app

    try:
        rclpy.init()
    except Exception as e:
        print(f"Error: rclpy.init() failed: {e}")
        _stop_glim(glim_proc)
        sys.exit(1)

    try:
        navigator = Navigator()
    except Exception as e:
        print(f"Error: Failed to create Navigator node: {e}")
        rclpy.shutdown()
        _stop_glim(glim_proc)
        sys.exit(1)

    ros_thread = threading.Thread(target=_spin_ros, args=(navigator,), daemon=True)
    ros_thread.start()

    app = create_app(navigator, str(map_dir))

    print(f"\n  Web UI: http://localhost:{args.port}")
    print(f"  Map:    {map_dir}")
    print(f"  GLIM:   PID {glim_proc.pid} (localization)")
    print("=" * 60)

    try:
        app.run(host="0.0.0.0", port=args.port, debug=False, use_reloader=False)
    except KeyboardInterrupt:
        pass
    finally:
        navigator.stop()
        navigator.destroy_node()
        rclpy.shutdown()
        _stop_glim(glim_proc)


def _start_glim_localization(config_path):
    """Start GLIM in background for real-time pose estimation."""
    glim_cmd = [
        "ros2", "run", "glim_ros", "glim_rosnode",
        "--ros-args",
        "-p", f"config_path:={config_path}",
    ]
    print(f"  Starting GLIM for localization...")
    print(f"    {' '.join(glim_cmd)}")
    proc = subprocess.Popen(
        glim_cmd,
        env=os.environ.copy(),
        stdout=subprocess.DEVNULL,
        stderr=subprocess.PIPE,
    )
    time.sleep(2)
    if proc.poll() is not None:
        stderr = proc.stderr.read().decode(errors="replace")
        print(f"  WARNING: GLIM failed to start: {stderr[:200]}")
    else:
        print(f"  GLIM localization started (PID {proc.pid})")
    return proc


def _stop_glim(proc):
    """Gracefully stop GLIM process."""
    if proc and proc.poll() is None:
        print("Stopping GLIM...")
        proc.send_signal(signal.SIGINT)
        try:
            proc.wait(timeout=5)
        except subprocess.TimeoutExpired:
            proc.kill()
            proc.wait()


def cmd_auto(args):
    """Full pipeline: record if no map exists (or forced), then navigate."""
    map_dir = Path(args.map_dir)
    meta_path = map_dir / "map_meta.json"

    need_record = not meta_path.exists() or getattr(args, "force_record", False)

    if need_record:
        if meta_path.exists():
            import shutil
            print("Clearing existing map for re-recording...")
            for f in map_dir.iterdir():
                if f.is_file():
                    f.unlink()

        print("Starting recording phase...")
        print("(Ctrl+C で録画完了)\n")
        cmd_record(args)

        meta_path = map_dir / "map_meta.json"
        if not meta_path.exists():
            print("\nNo map was generated. Please run 'convert' manually.")
            sys.exit(1)

    print("\nStarting navigation...\n")
    cmd_navigate(args)


def _spin_ros(node):
    import rclpy
    try:
        rclpy.spin(node)
    except Exception:
        pass


def main():
    parser = argparse.ArgumentParser(
        description="GLIM Navigation — map recording, conversion, and autonomous navigation",
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    sub = parser.add_subparsers(dest="command")

    # Record
    p_rec = sub.add_parser("record", help="Record a map using GLIM SLAM")
    p_rec.add_argument("--config", default=str(DEFAULT_CONFIG))
    p_rec.add_argument("--map-dir", default=str(DEFAULT_MAP_DIR))
    p_rec.add_argument("--resolution", type=float, default=0.1,
                        help="Grid resolution in m/pixel (default: 0.1)")
    p_rec.add_argument("--z-min", type=float, default=0.1,
                        help="Height filter lower bound in meters (default: 0.1)")
    p_rec.add_argument("--z-max", type=float, default=1.2,
                        help="Height filter upper bound in meters (default: 1.2)")

    # Convert
    p_conv = sub.add_parser("convert", help="Convert a PCD file or GLIM dump dir to 2D occupancy grid")
    p_conv.add_argument("--pcd", required=True, help="Path to PCD file or GLIM dump directory")
    p_conv.add_argument("--output", default=str(DEFAULT_MAP_DIR))
    p_conv.add_argument("--resolution", type=float, default=0.1)
    p_conv.add_argument("--z-min", type=float, default=0.1)
    p_conv.add_argument("--z-max", type=float, default=1.2)

    # Navigate
    p_nav = sub.add_parser("navigate", help="Start navigation with web UI")
    p_nav.add_argument("--config", default=str(DEFAULT_CONFIG))
    p_nav.add_argument("--map-dir", default=str(DEFAULT_MAP_DIR))
    p_nav.add_argument("--port", type=int, default=5000)

    # Auto (full pipeline)
    p_auto = sub.add_parser("auto", help="Full pipeline: record (if needed) then navigate")
    p_auto.add_argument("--config", default=str(DEFAULT_CONFIG))
    p_auto.add_argument("--map-dir", default=str(DEFAULT_MAP_DIR))
    p_auto.add_argument("--resolution", type=float, default=0.1)
    p_auto.add_argument("--z-min", type=float, default=0.1)
    p_auto.add_argument("--z-max", type=float, default=1.2)
    p_auto.add_argument("--port", type=int, default=5000)
    p_auto.add_argument("--force-record", action="store_true",
                        help="Force re-recording even if a map already exists")

    args = parser.parse_args()
    if args.command is None:
        parser.print_help()
        sys.exit(1)

    commands = {
        "record": cmd_record,
        "convert": cmd_convert,
        "navigate": cmd_navigate,
        "auto": cmd_auto,
    }
    commands[args.command](args)


if __name__ == "__main__":
    main()

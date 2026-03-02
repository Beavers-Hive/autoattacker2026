"""Flask web server providing map UI and navigation API."""

import json
import logging
import threading
from pathlib import Path

import numpy as np
from flask import Flask, render_template, jsonify, request, send_file

from .path_planner import PathPlanner

# Flask のアクセスログ（GET /api/state ...）を抑制
logging.getLogger("werkzeug").setLevel(logging.WARNING)

def create_app(navigator, map_dir: str) -> Flask:
    map_dir = Path(map_dir)
    meta_path = map_dir / "map_meta.json"
    with open(meta_path) as f:
        meta = json.load(f)

    nav_grid = np.load(meta["nav_grid"])
    
    cost_grid_path = meta.get("cost_grid")
    if cost_grid_path and Path(cost_grid_path).exists():
        cost_grid = np.load(cost_grid_path)
    else:
        cost_grid = None

    planner = PathPlanner(nav_grid, cost_grid, meta["resolution"], meta["origin_x"], meta["origin_y"])

    # プランナーをナビゲーターに注入（パス逸脱時のリプラン用）
    navigator.set_planner(planner)

    template_dir = Path(__file__).parent.parent / "templates"
    static_dir = Path(__file__).parent.parent / "static"
    app = Flask(__name__, template_folder=str(template_dir), static_folder=str(static_dir))

    saved_points = _load_saved_points(map_dir)

    @app.route("/")
    def index():
        return render_template("index.html")

    @app.route("/api/map_image")
    def map_image():
        return send_file(meta["image"], mimetype="image/png")

    @app.route("/api/map_meta")
    def map_meta():
        return jsonify(meta)

    @app.route("/api/state")
    def state():
        s = navigator.get_state()
        if s["pose"]:
            s["pose"] = {"x": s["pose"][0], "y": s["pose"][1], "yaw": s["pose"][2]}
        return jsonify(s)

    @app.route("/api/plan", methods=["POST"])
    def plan():
        data = request.json
        start = data.get("start")
        goal = data.get("goal")

        if start is None:
            s = navigator.get_state()
            if s["pose"] is None:
                return jsonify({"error": "Robot pose unknown. Move the robot or set start manually."}), 400
            start = [s["pose"][0], s["pose"][1]]

        path = planner.plan(tuple(start), tuple(goal))
        if path is None:
            return jsonify({"error": "No valid path found. The goal may be inside an obstacle."}), 400

        return jsonify({"path": [{"x": p[0], "y": p[1]} for p in path]})

    @app.route("/api/navigate", methods=["POST"])
    def navigate():
        data = request.json
        goal = data.get("goal")
        mode = data.get("mode", "position")

        s = navigator.get_state()
        if s["pose"] is None:
            return jsonify({"error": "Robot pose unknown."}), 400

        start = [s["pose"][0], s["pose"][1]]
        path = planner.plan(tuple(start), tuple(goal))
        if path is None:
            return jsonify({"error": "No valid path found."}), 400

        navigator.set_path(path, goal=tuple(goal), mode=mode)
        return jsonify({"ok": True, "waypoints": len(path), "mode": mode})

    @app.route("/api/stop", methods=["POST"])
    def stop():
        navigator.stop()
        return jsonify({"ok": True})

    @app.route("/api/initial_pose")
    def get_initial_pose():
        return jsonify(navigator.get_initial_pose())

    @app.route("/api/set_initial_pose", methods=["POST"])
    def set_initial_pose():
        data = request.json
        x = float(data["x"])
        y = float(data["y"])
        yaw = float(data.get("yaw", 0.0))
        navigator.set_initial_pose(x, y, yaw)
        return jsonify({"ok": True, "initial_pose": navigator.get_initial_pose()})

    @app.route("/api/saved_points")
    def get_saved_points():
        return jsonify(saved_points)

    @app.route("/api/saved_points", methods=["POST"])
    def save_point():
        data = request.json
        name = data.get("name", f"Point {len(saved_points) + 1}")
        pt = {"name": name, "x": data["x"], "y": data["y"]}
        saved_points.append(pt)
        _persist_saved_points(map_dir, saved_points)
        return jsonify({"ok": True, "points": saved_points})

    @app.route("/api/saved_points/<int:idx>", methods=["DELETE"])
    def delete_point(idx):
        if 0 <= idx < len(saved_points):
            saved_points.pop(idx)
            _persist_saved_points(map_dir, saved_points)
        return jsonify({"ok": True, "points": saved_points})

    return app


def _load_saved_points(map_dir: Path) -> list:
    p = map_dir / "saved_points.json"
    if p.exists():
        with open(p) as f:
            return json.load(f)
    return []


def _persist_saved_points(map_dir: Path, points: list):
    with open(map_dir / "saved_points.json", "w") as f:
        json.dump(points, f, indent=2)

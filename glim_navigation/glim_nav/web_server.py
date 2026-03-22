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

    nav_grid = np.load(meta["nav_grid"]).copy()  # make writable for in-place edits
    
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
    saved_routes = _load_saved_routes(map_dir)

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
        via_points_raw = data.get("via_points")  # [[x,y], ...]

        if start is None:
            s = navigator.get_state()
            if s["pose"] is None:
                return jsonify({"error": "Robot pose unknown. Move the robot or set start manually."}), 400
            start = [s["pose"][0], s["pose"][1]]

        via_tuples = [tuple(v) for v in via_points_raw] if via_points_raw else None
        path = planner.plan_via(tuple(start), tuple(goal), via_tuples)
        if path is None:
            return jsonify({"error": "No valid path found. The goal or a via-point may be unreachable."}), 400

        return jsonify({"path": [{"x": p[0], "y": p[1]} for p in path]})

    @app.route("/api/navigate", methods=["POST"])
    def navigate():
        data = request.json
        goal = data.get("goal")
        mode = data.get("mode", "position")
        via_points_raw = data.get("via_points")  # [[x,y], ...]

        s = navigator.get_state()
        if s["pose"] is None:
            return jsonify({"error": "Robot pose unknown."}), 400

        start = [s["pose"][0], s["pose"][1]]
        via_tuples = [tuple(v) for v in via_points_raw] if via_points_raw else None
        path = planner.plan_via(tuple(start), tuple(goal), via_tuples)
        if path is None:
            return jsonify({"error": "No valid path found."}), 400

        navigator.set_path(path, goal=tuple(goal), mode=mode, via_points=via_tuples)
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

    @app.route("/api/saved_routes")
    def get_saved_routes():
        return jsonify(saved_routes)

    @app.route("/api/saved_routes", methods=["POST"])
    def save_route():
        data = request.json
        name = data.get("name", f"Route {len(saved_routes) + 1}")
        route = {
            "name": name,
            "goal": data["goal"],            # [x, y]
            "via_points": data.get("via_points", []),  # [[x,y], ...]
        }
        saved_routes.append(route)
        _persist_saved_routes(map_dir, saved_routes)
        return jsonify({"ok": True, "routes": saved_routes})

    @app.route("/api/saved_routes/<int:idx>", methods=["DELETE"])
    def delete_route(idx):
        if 0 <= idx < len(saved_routes):
            saved_routes.pop(idx)
            _persist_saved_routes(map_dir, saved_routes)
        return jsonify({"ok": True, "routes": saved_routes})

    @app.route("/api/map_edit", methods=["POST"])
    def map_edit():
        """Edit map: mark a rectangular region or line as obstacle or free.
        Body: {action: 'erase'|'restore', regions: [{type:'rect'|'line', x1,y1,x2,y2, [width]}, ...]}
        """
        data = request.json
        action = data.get("action", "erase")  # 'erase'=add obstacle, 'restore'=remove
        regions = data.get("regions", [])

        h, w = nav_grid.shape
        res = meta["resolution"]
        ox, oy = meta["origin_x"], meta["origin_y"]

        # Save undo snapshot before modifying
        np.save(str(map_dir / "nav_grid_undo.npy"), nav_grid.copy())

        for r in regions:
            rtype = r.get("type", "rect")
            x1, y1 = float(r["x1"]), float(r["y1"])
            x2, y2 = float(r["x2"]), float(r["y2"])

            if rtype == "line":
                width_m = float(r.get("width", 0.3))
                half_w = width_m / 2.0

                # Bounding box expanded by line half-width
                bx_min = min(x1, x2) - half_w
                bx_max = max(x1, x2) + half_w
                by_min = min(y1, y2) - half_w
                by_max = max(y1, y2) + half_w

                c1 = max(0, int((bx_min - ox) / res))
                c2 = min(w, int((bx_max - ox) / res) + 2)
                row1 = max(0, h - 1 - int((by_max - oy) / res))
                row2 = min(h, h - int((by_min - oy) / res) + 2)

                if row1 >= row2 or c1 >= c2:
                    continue

                # World coords of cell centers in the bounding box
                cols = np.arange(c1, c2)
                rows_arr = np.arange(row1, row2)
                wx = (cols + 0.5) * res + ox
                wy = ((h - 1 - rows_arr) + 0.5) * res + oy
                wx_grid, wy_grid = np.meshgrid(wx, wy)

                # Distance from each cell center to the line segment
                dx, dy = x2 - x1, y2 - y1
                seg_len_sq = dx * dx + dy * dy
                if seg_len_sq < 1e-12:
                    dist = np.sqrt((wx_grid - x1) ** 2 + (wy_grid - y1) ** 2)
                else:
                    t = np.clip(
                        ((wx_grid - x1) * dx + (wy_grid - y1) * dy) / seg_len_sq,
                        0.0, 1.0
                    )
                    proj_x = x1 + t * dx
                    proj_y = y1 + t * dy
                    dist = np.sqrt((wx_grid - proj_x) ** 2 + (wy_grid - proj_y) ** 2)

                mask = dist <= half_w
                nav_grid[row1:row2, c1:c2][mask] = 1 if action == "erase" else 0

            else:  # rect
                c1 = max(0, int((min(x1, x2) - ox) / res))
                c2 = min(w, int((max(x1, x2) - ox) / res) + 1)
                row1 = max(0, h - 1 - int((max(y1, y2) - oy) / res))
                row2 = min(h, h - int((min(y1, y2) - oy) / res) + 1)

                nav_grid[row1:row2, c1:c2] = 1 if action == "erase" else 0

        new_cost = _rebuild_map_from_nav(nav_grid, meta)
        planner.grid = nav_grid
        planner.cost_grid = new_cost
        return jsonify({"ok": True})

    @app.route("/api/map_edit_undo", methods=["POST"])
    def map_edit_undo():
        """Undo the last map edit."""
        undo_path = map_dir / "nav_grid_undo.npy"
        if not undo_path.exists():
            return jsonify({"ok": False, "error": "No undo data available"}), 400
        undo_grid = np.load(str(undo_path)).copy()
        nav_grid[:] = undo_grid
        new_cost = _rebuild_map_from_nav(nav_grid, meta)
        planner.grid = nav_grid
        planner.cost_grid = new_cost
        return jsonify({"ok": True})

    return app


def _rebuild_map_from_nav(nav_grid: np.ndarray, meta: dict) -> np.ndarray:
    """Rebuild map.png and cost_grid.npy from nav_grid. Returns new cost_grid."""
    from scipy.ndimage import distance_transform_edt
    from PIL import Image as PILImage

    # PNG: obstacle=0, free=254
    img_arr = np.where(nav_grid == 1, np.uint8(0), np.uint8(254))
    PILImage.fromarray(img_arr).save(meta["image"])

    # Cost grid: linear penalty near walls
    res = meta["resolution"]
    free_mask = (nav_grid == 0)
    dist_m = distance_transform_edt(free_mask) * res
    max_d = 0.6
    cost = np.zeros(nav_grid.shape, dtype=np.float32)
    pmask = (dist_m < max_d) & free_mask
    cost[pmask] = (max_d - dist_m[pmask]) / max_d * 10.0

    np.save(meta["cost_grid"], cost)
    np.save(meta["nav_grid"], nav_grid)
    return cost


def _load_saved_points(map_dir: Path) -> list:
    p = map_dir / "saved_points.json"
    if p.exists():
        with open(p) as f:
            return json.load(f)
    return []


def _persist_saved_points(map_dir: Path, points: list):
    with open(map_dir / "saved_points.json", "w") as f:
        json.dump(points, f, indent=2)


def _load_saved_routes(map_dir: Path) -> list:
    p = map_dir / "saved_routes.json"
    if p.exists():
        with open(p) as f:
            return json.load(f)
    return []


def _persist_saved_routes(map_dir: Path, routes: list):
    with open(map_dir / "saved_routes.json", "w") as f:
        json.dump(routes, f, indent=2)

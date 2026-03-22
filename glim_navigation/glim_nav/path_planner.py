"""A* path planner on a 2D occupancy grid with obstacle-aware smoothing."""

import heapq
import numpy as np
from collections import deque
from typing import Optional


class PathPlanner:
    # A* でコストグリッドの重みを何倍にするか（高いほど壁から離れる）
    COST_WEIGHT = 3.0

    def __init__(self, nav_grid: np.ndarray, cost_grid: np.ndarray, resolution: float, origin_x: float, origin_y: float):
        """
        nav_grid: 2D array where 0=free, 1=obstacle. Y-axis is flipped (row 0 = +y_max).
        cost_grid: 2D array where higher values penalize closeness to walls.
        """
        self.grid = nav_grid
        self.cost_grid = cost_grid
        self.resolution = resolution
        self.origin_x = origin_x
        self.origin_y = origin_y
        self.height, self.width = nav_grid.shape

    def world_to_grid(self, wx: float, wy: float) -> tuple[int, int]:
        gx = int((wx - self.origin_x) / self.resolution)
        gy = self.height - 1 - int((wy - self.origin_y) / self.resolution)
        return gx, gy

    def grid_to_world(self, gx: int, gy: int) -> tuple[float, float]:
        wx = gx * self.resolution + self.origin_x + self.resolution / 2
        wy = (self.height - 1 - gy) * self.resolution + self.origin_y + self.resolution / 2
        return wx, wy

    def plan(self, start_world: tuple[float, float], goal_world: tuple[float, float]) -> Optional[list[tuple[float, float]]]:
        sx, sy = self.world_to_grid(*start_world)
        gx, gy = self.world_to_grid(*goal_world)

        if not self._in_bounds(sx, sy) or not self._in_bounds(gx, gy):
            return None

        # スタート/ゴールが障害物内ならば最も近い空きセルにフォールバック
        if self.grid[sy, sx] == 1:
            fallback = self._find_nearest_free(sx, sy)
            if fallback is None:
                return None
            sx, sy = fallback

        if self.grid[gy, gx] == 1:
            fallback = self._find_nearest_free(gx, gy)
            if fallback is None:
                return None
            gx, gy = fallback

        path_grid = self._astar(sx, sy, gx, gy)
        if path_grid is None:
            return None

        path_world = [self.grid_to_world(px, py) for px, py in path_grid]
        return self._smooth_path(path_world)

    def plan_via(
        self,
        start_world: tuple[float, float],
        goal_world: tuple[float, float],
        via_points: Optional[list[tuple[float, float]]] = None,
    ) -> Optional[list[tuple[float, float]]]:
        """経由地点を通る経路を計算。via_points の順に通過して goal へ到達する。"""
        if not via_points:
            return self.plan(start_world, goal_world)

        chain = [start_world] + list(via_points) + [goal_world]
        full_path: list[tuple[float, float]] = []
        for i in range(len(chain) - 1):
            segment = self.plan(chain[i], chain[i + 1])
            if segment is None:
                return None  # 途中の区間が到達不能
            # 連結時に重複点を除去（前セグメントの終点 == 次セグメントの始点）
            if full_path and segment:
                segment = segment[1:]
            full_path.extend(segment)
        return full_path if full_path else None

    def _in_bounds(self, x: int, y: int) -> bool:
        return 0 <= x < self.width and 0 <= y < self.height

    def _find_nearest_free(self, gx: int, gy: int, max_radius: int = 20) -> Optional[tuple[int, int]]:
        """BFS で最も近い free セルを返す。障害物上のスタート/ゴールのフォールバック用。"""
        queue = deque([(gx, gy, 0)])
        visited = {(gx, gy)}
        while queue:
            cx, cy, dist = queue.popleft()
            if dist > max_radius:
                return None
            if self.grid[cy, cx] == 0:
                return (cx, cy)
            for ddx, ddy in [(-1, 0), (1, 0), (0, -1), (0, 1)]:
                nx, ny = cx + ddx, cy + ddy
                if self._in_bounds(nx, ny) and (nx, ny) not in visited:
                    visited.add((nx, ny))
                    queue.append((nx, ny, dist + 1))
        return None

    def _astar(self, sx, sy, gx, gy) -> Optional[list[tuple[int, int]]]:
        NEIGHBORS = [
            (1, 0, 1.0), (-1, 0, 1.0), (0, 1, 1.0), (0, -1, 1.0),
            (1, 1, 1.414), (-1, 1, 1.414), (1, -1, 1.414), (-1, -1, 1.414),
        ]

        open_set = [(0.0, sx, sy)]
        g_score = {(sx, sy): 0.0}
        came_from = {}
        closed = set()

        while open_set:
            _, cx, cy = heapq.heappop(open_set)
            if (cx, cy) in closed:
                continue
            closed.add((cx, cy))

            if cx == gx and cy == gy:
                path = []
                node = (gx, gy)
                while node in came_from:
                    path.append(node)
                    node = came_from[node]
                path.append((sx, sy))
                path.reverse()
                return path

            for dx, dy, cost in NEIGHBORS:
                nx, ny = cx + dx, cy + dy
                if not self._in_bounds(nx, ny):
                    continue
                if self.grid[ny, nx] == 1:
                    continue
                # 対角移動のコーナーカット防止:
                # 斜めに進む場合、隣接する2つの直交セルが共に障害物ならブロック
                if dx != 0 and dy != 0:
                    if self.grid[cy, cx + dx] == 1 or self.grid[cy + dy, cx] == 1:
                        continue
                if (nx, ny) in closed:
                    continue

                penalty = float(self.cost_grid[ny, nx]) * self.COST_WEIGHT if self.cost_grid is not None else 0.0
                new_g = g_score[(cx, cy)] + cost + penalty

                if new_g < g_score.get((nx, ny), float("inf")):
                    g_score[(nx, ny)] = new_g
                    h = ((nx - gx) ** 2 + (ny - gy) ** 2) ** 0.5
                    heapq.heappush(open_set, (new_g + h, nx, ny))
                    came_from[(nx, ny)] = (cx, cy)

        return None

    # ---- Line-of-Sight チェック付きスムージング ----

    def _line_of_sight(self, p1: tuple[float, float], p2: tuple[float, float]) -> bool:
        """2つのワールド座標間に障害物がないか Bresenham ラインで確認。"""
        x0, y0 = self.world_to_grid(*p1)
        x1, y1 = self.world_to_grid(*p2)

        dx = abs(x1 - x0)
        dy = abs(y1 - y0)
        sx = 1 if x0 < x1 else -1
        sy = 1 if y0 < y1 else -1
        err = dx - dy

        while True:
            if not self._in_bounds(x0, y0):
                return False
            if self.grid[y0, x0] == 1:
                return False
            if x0 == x1 and y0 == y1:
                break
            e2 = 2 * err
            if e2 > -dy:
                err -= dy
                x0 += sx
            if e2 < dx:
                err += dx
                y0 += sy

        return True

    def _smooth_path(self, path: list[tuple[float, float]], interval: float = 0.1) -> list[tuple[float, float]]:
        """Line-of-Sight ベースの経路短縮 + 距離ベースの間引き。

        1. まず LOS で見通せる限り遠くのポイントへジャンプし、中間を省略
        2. その後、固定間隔で再サンプリング
        """
        if len(path) <= 2:
            return path

        # Phase 1: LOS ベースの短縮
        shortened = [path[0]]
        i = 0
        while i < len(path) - 1:
            # i からできるだけ遠い、見通せるポイントを探す
            farthest = i + 1
            for j in range(len(path) - 1, i, -1):
                if self._line_of_sight(path[i], path[j]):
                    farthest = j
                    break
            shortened.append(path[farthest])
            i = farthest

        if shortened[-1] != path[-1]:
            shortened.append(path[-1])

        # Phase 2: 距離ベースの再サンプリング（滑らかな追従のため）
        if len(shortened) <= 2:
            return shortened

        resampled = [shortened[0]]
        accumulated = 0.0
        for i in range(1, len(shortened)):
            ddx = shortened[i][0] - shortened[i - 1][0]
            ddy = shortened[i][1] - shortened[i - 1][1]
            seg_len = (ddx ** 2 + ddy ** 2) ** 0.5
            if seg_len < 1e-6:
                continue

            # セグメント上を interval ごとに補間
            steps = int(seg_len / interval)
            for s in range(1, steps + 1):
                t = s / steps if steps > 0 else 1.0
                px = shortened[i - 1][0] + ddx * t
                py = shortened[i - 1][1] + ddy * t
                accumulated += interval
                resampled.append((px, py))

        if resampled[-1] != shortened[-1]:
            resampled.append(shortened[-1])

        return resampled

"""A* path planner on a 2D occupancy grid."""

import heapq
import numpy as np
from typing import Optional


class PathPlanner:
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
        if self.grid[gy, sx] == 1 or self.grid[gy, gx] == 1:
            return None

        path_grid = self._astar(sx, sy, gx, gy)
        if path_grid is None:
            return None

        path_world = [self.grid_to_world(px, py) for px, py in path_grid]
        return self._smooth_path(path_world)

    def _in_bounds(self, x: int, y: int) -> bool:
        return 0 <= x < self.width and 0 <= y < self.height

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
                if (nx, ny) in closed:
                    continue

                penalty = float(self.cost_grid[ny, nx]) if self.cost_grid is not None else 0.0
                new_g = g_score[(cx, cy)] + cost + penalty
                
                if new_g < g_score.get((nx, ny), float("inf")):
                    g_score[(nx, ny)] = new_g
                    h = ((nx - gx) ** 2 + (ny - gy) ** 2) ** 0.5
                    heapq.heappush(open_set, (new_g + h, nx, ny))
                    came_from[(nx, ny)] = (cx, cy)

        return None

    def _smooth_path(self, path: list[tuple[float, float]], interval: float = 0.1) -> list[tuple[float, float]]:
        """Downsample path to fixed-distance waypoints."""
        if len(path) <= 2:
            return path
        smoothed = [path[0]]
        accumulated = 0.0
        for i in range(1, len(path)):
            dx = path[i][0] - path[i - 1][0]
            dy = path[i][1] - path[i - 1][1]
            d = (dx ** 2 + dy ** 2) ** 0.5
            accumulated += d
            if accumulated >= interval:
                smoothed.append(path[i])
                accumulated = 0.0
        if smoothed[-1] != path[-1]:
            smoothed.append(path[-1])
        return smoothed

"""Stanley controller for path tracking (meter-scale, adapted for glim_nav)."""

import math
import numpy as np


def _normalize_angle(angle: float) -> float:
    while angle > math.pi:
        angle -= 2 * math.pi
    while angle < -math.pi:
        angle += 2 * math.pi
    return angle


class PIDController:
    def __init__(self, kp: float, ki: float, kd: float = 0.0, integral_limit: float = None):
        self.kp = kp
        self.ki = ki
        self.kd = kd
        self.integral = 0.0
        self.prev_error = 0.0
        self.integral_limit = integral_limit

    def reset(self):
        self.integral = 0.0
        self.prev_error = 0.0

    def control(self, error: float, dt: float) -> float:
        self.integral += error * dt
        if self.integral_limit is not None:
            self.integral = np.clip(self.integral, -self.integral_limit, self.integral_limit)
        derivative = (error - self.prev_error) / dt if dt > 0 else 0.0
        output = self.kp * error + self.ki * self.integral + self.kd * derivative
        self.prev_error = error
        return output


class StanleyController:
    """Stanley法による経路追従コントローラ (メートル単位)。

    Parameters
    ----------
    path : list of (x, y)
        追従するウェイポイント列 (メートル)。
    k : float
        クロストラックゲイン。大きいほど横偏差への応答が強い。
    """

    def __init__(self, path: list, k: float = 1.0):
        self.path = path  # [(x, y), ...]
        self.k = k
        self.head_pid = PIDController(kp=1.0, ki=0.1, kd=0.1, integral_limit=2.0)
        self.cross_pid = PIDController(kp=1.0, ki=0.1, kd=0.1, integral_limit=2.0)

    def reset(self):
        """PID 内部状態をリセット。"""
        self.head_pid.reset()
        self.cross_pid.reset()

    def set_path(self, path: list):
        """経路を更新し PID をリセット。"""
        self.path = path
        self.reset()

    def find_nearest(self, x: float, y: float) -> tuple:
        """現在位置に最も近いパス点の (index, (px, py)) を返す。"""
        dists = [math.hypot(px - x, py - y) for px, py in self.path]
        idx = int(np.argmin(dists))
        return idx, self.path[idx]

    def control(self, x: float, y: float, yaw: float, v: float, dt: float = 0.05) -> float:
        """角速度 (rad/s) を返す。

        Parameters
        ----------
        x, y : float  ロボット現在位置 (m)
        yaw : float    ロボット向き (rad)
        v : float      現在速度 (m/s、ゼロ付近では 1e-3 にクランプ)
        dt : float     制御周期 (s)

        Returns
        -------
        omega : float  目標角速度 (rad/s)
        """
        idx, target = self.find_nearest(x, y)

        if len(self.path) == 1:
            next_node = self.path[0]
            target = self.path[0]
        elif idx < len(self.path) - 1:
            next_node = self.path[idx + 1]
        else:
            target = self.path[-2] if len(self.path) >= 2 else self.path[-1]
            next_node = self.path[-1]

        path_dx = next_node[0] - target[0]
        path_dy = next_node[1] - target[1]
        path_yaw = math.atan2(path_dy, path_dx)

        # クロストラック誤差
        dx = x - target[0]
        dy = y - target[1]
        crosstrack_error = dx * math.sin(path_yaw) - dy * math.cos(path_yaw)

        # ヘディング偏差
        heading_error = _normalize_angle(path_yaw - yaw)

        # PI 制御
        heading_term = self.head_pid.control(heading_error, dt)
        cross_term = self.cross_pid.control(crosstrack_error, dt)
        steer_crosstrack = math.atan2(self.k * cross_term, v if abs(v) > 1e-3 else 1e-3)

        omega = heading_term + steer_crosstrack
        return omega

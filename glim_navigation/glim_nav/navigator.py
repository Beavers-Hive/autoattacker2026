"""ROS2 navigator: subscribes to pose, publishes cmd_vel to follow planned path."""

import math
import threading
import time as _time
import urllib.request
import numpy as np

from .stanley import StanleyController

import rclpy
from rclpy.node import Node
from rclpy.qos import QoSProfile, ReliabilityPolicy, DurabilityPolicy
from geometry_msgs.msg import Twist, PoseStamped
from nav_msgs.msg import Odometry, Path


def _twist_to_lr_rad_s(linear_x: float, angular_z: float, wheel_base: float, wheel_radius: float):
    """Convert Twist (m/s, rad/s) to left/right wheel angular velocity (rad/s)."""
    if abs(wheel_radius) < 1e-6:
        return 0.0, 0.0
    half = wheel_base * 0.5
    v_l = (linear_x - angular_z * half) / wheel_radius
    v_r = (linear_x + angular_z * half) / wheel_radius
    return float(v_l), float(v_r)


class Navigator(Node):
    LOOKAHEAD = 0.3        # pure pursuit lookahead distance (m)
    GOAL_TOLERANCE = 0.2   # close enough to declare arrival (m)
    MAX_LINEAR = 0.3       # m/s
    MAX_ANGULAR = 0.5      # rad/s — 最大旋回速度
    SPEED_SCALE = 1.0     # 全体の速度スケール（1.0=100%, 0.25=約1/4）
    SWAP_LR = True         # True = 実機の左右が逆なら BLE の L,R を入れ替える
    RIGHT_WHEEL_REVERSED = True  # True = R にマイナスをかけて送る（逆取り付け対応）
    REVERSE_LEFT_RIGHT = True  # 左右逆なら True にすると角速度を反転
    POSE_YAW_OFFSET = 0              # 制御用: LiDARの向き＝ロボットの前方なのでオフセット不要
    DISPLAY_YAW_OFFSET = 0     # 表示: 座標回転はoffset_yawに含まれるため追加不要
    DISPLAY_YAW_NEGATE = False
    FORWARD_SIGN = 1          # 直進だけ -1（向き合わせは合ってたので角速度にはかけない）
    WHEEL_BASE = 0.6       # m (左右車輪間距離: 実測 600mm)
    WHEEL_RADIUS = 0.05     # m (車輪半径: 50mm)
    LIDAR_FORWARD_OFFSET = 0.3  # m (LiDAR は車軸中心の 300mm 前方に設置)

    # ポーズ平滑化・ジャンプ検知パラメータ
    POSE_ALPHA = 0.8        # EMA平滑化係数 (1.0=フィルタなし, 0.0=全く動かない)
    MAX_POSE_JUMP = 1.5     # 1フレームで許容する最大移動距離 (m)。これ以上ジャンプしたら無視

    # 減速制御パラメータ
    DECEL_DISTANCE = 0.8   # この距離から減速を開始 (m)
    MIN_LINEAR = 0.03      # 最低直進速度 (m/s) — これ以下にはしない
    ANGLE_GAIN_LARGE = 0.5 # 角度偏差が大きい時の P ゲイン
    ANGLE_GAIN_SMALL = 1.0 # 角度偏差が小さい時の P ゲイン（前進中の修正力を強く）
    ANGLE_DEAD_ZONE = 0.05 # この角度偏差以下では旋回しない (rad, ≈3°)
    ANGLE_D_GAIN = 0.15    # 角度変化率の減衰ゲイン（D項: 軽い減衰のみ）
    TURN_IN_PLACE_THRESH = 0.5  # この角度偏差以上ではほぼその場旋回 (rad)

    # リプラン（再計画）パラメータ
    REPLAN_DEVIATION = 0.15  # パスからこの距離以上離れたらリプラン (m) — 早めに修正
    REPLAN_INTERVAL = 0.5    # リプランの最低間隔 (秒) — 素早く再計画

    def __init__(self, enable_ble: bool = True, wheel_base: float = None, wheel_radius: float = None):
        super().__init__("glim_navigator")

        self._lock = threading.Lock()
        self._pose = None          # (x, y, yaw)
        self._raw_pose = None      # GLIM 生値 (x, y, yaw) — オフセット適用前
        self._last_glim_ns = 0    # 最後に /glim_ros/pose を受信した時刻（ns）。0=未受信
        self._glim_pose_count = 0  # GLIM ポーズ受信カウント
        self._glim_jump_count = 0  # ジャンプ拒否カウント
        self._glim_warmup = 5      # GLIM起動直後のウォームアップフレーム数
        self._odom_fallback_warned = False  # odomフォールバックの警告済みフラグ
        self._path = []            # list of (x, y) waypoints
        self._path_index = 0
        self._navigating = False
        self._goal = None          # (x, y) — 現在のナビゲーション目的地
        self._last_pose_warn_time = 0
        self._last_replan_time = 0.0  # 最後にリプランした時刻
        self._planner = None          # PathPlanner (web_server から注入)
        self._via_points = None       # 経由地点リスト [(x,y), ...] — リプラン時に保持
        self._prev_angle_err = None   # 前回の角度偏差（D項用）— None=初回
        self._min_dist_to_goal = float('inf')  # ゴールへの最小距離（通り過ぎ検知用）

        # 位置制御用状態
        self._nav_mode = "velocity"   # "position" or "velocity" — デフォルトを velocity(Stanley法) に変更
        self._pos_state = "IDLE"      # "IDLE", "TURN", "FORWARD"
        self._pos_target = None       # 現在の目標(x, y)
        self._pos_start_pose = None   # アクション開始時の姿勢(x, y, yaw)
        self._pos_target_yaw = 0.0    # 目標角度
        self._pos_target_dist = 0.0   # 目標距離
        self._pos_command_sent = False # コマンド送信済みフラグ
        self._pos_cmd_time = 0.0       # コマンド送信時刻（タイムアウト検知用）
        self._pos_speed = 1.0         # 位置制御時のrad/s (適宜調整)

        # 初期位置オフセット: GLIM の (0,0,0) をマップ上のどの位置に対応させるか
        # デフォルトは (0,0,0) = 記録開始位置と同じ場所からナビ開始と仮定
        self._offset_x = 0.0
        self._offset_y = 0.0
        self._offset_yaw = 0.0
        self._offset_set = False   # ユーザーが手動設定したか

        self._wheel_base = wheel_base if wheel_base is not None else self.WHEEL_BASE
        self._wheel_radius = wheel_radius if wheel_radius is not None else self.WHEEL_RADIUS

        # Stanley 経路追従コントローラ (現在未使用、将来の拡張用に保持)
        # self._stanley = StanleyController([], k=1.0)

        self._ble_sender = None
        self._last_motor_cmd = None  # (omega_l, omega_r) rad/s
        if enable_ble:
            try:
                from .ble_velocity_sender import BLEVelocitySender
                self._ble_sender = BLEVelocitySender()
                self._ble_sender.start()
            except Exception as e:
                self.get_logger().warning("BLE velocity sender disabled: %s", e)
                print("[BLE] Disabled:", e)

        qos = QoSProfile(depth=10)
        qos_best = QoSProfile(
            depth=10,
            reliability=ReliabilityPolicy.BEST_EFFORT,
            durability=DurabilityPolicy.VOLATILE,
        )

        self.cmd_pub = self.create_publisher(Twist, "/cmd_vel", 10)
        self.path_pub = self.create_publisher(Path, "/planned_path", qos)

        self.create_subscription(Odometry, "/odom", self._odom_cb, qos_best)
        self.create_subscription(PoseStamped, "/glim_ros/pose", self._pose_cb, qos_best)

        self._timer = self.create_timer(0.05, self._control_loop)
        self.get_logger().info("Navigator ready — waiting for pose updates")

    def destroy_node(self):
        if self._ble_sender:
            self._ble_sender.send_velocity(0.0, 0.0)
            self._ble_sender.stop()
        super().destroy_node()

    # ---- Initial pose ----

    # GLIM→マップの固定座標回転角度
    # LiDARは実機に対して-90°回転取付: GLIM_X=実機RIGHT, GLIM_Y=実機FORWARD
    # マップはGLIM生座標で作成されるため追加回転は不要
    GLIM_TO_MAP_ROTATION = 0

    def set_initial_pose(self, x: float, y: float, yaw: float):
        """ユーザーがマップ上でクリックした位置をロボットの現在位置として設定。

        (x, y, yaw) はマップ座標系の値。
        GLIM の現在値を基準にオフセットを計算する。
        _apply_offset の最後に GLIM_TO_MAP_ROTATION が適用されるため、
        逆回転してからオフセットを求める。
        """
        with self._lock:
            raw = self._raw_pose or (0.0, 0.0, 0.0)
            glim_x, glim_y, glim_yaw = raw

            # マップ座標 (x,y,yaw) → 回転前の中間座標 (ix,iy,iyaw) を逆算
            # _apply_offset は最後に rotation を適用する
            rot = self.GLIM_TO_MAP_ROTATION
            cos_r = math.cos(-rot)
            sin_r = math.sin(-rot)
            ix = x * cos_r - y * sin_r
            iy = x * sin_r + y * cos_r
            iyaw = self._normalize_angle(yaw - rot)

            # _apply_offset にて ry_inter, rx_inter から LIDAR_FORWARD_OFFSET を引いて
            # (ix, iy) が完成するため、(rx_inter, ry_inter) を逆算する
            rx_inter = ix + self.LIDAR_FORWARD_OFFSET * math.cos(iyaw)
            ry_inter = iy + self.LIDAR_FORWARD_OFFSET * math.sin(iyaw)

            self._offset_yaw = self._normalize_angle(iyaw - glim_yaw)
            cos_o = math.cos(self._offset_yaw)
            sin_o = math.sin(self._offset_yaw)
            
            # glim_x, glim_y とオフセットから (rx_inter, ry_inter) となるよう逆算
            self._offset_x = rx_inter - (glim_x * cos_o - glim_y * sin_o)
            self._offset_y = ry_inter - (glim_x * sin_o + glim_y * cos_o)
            self._offset_set = True
            # 即座にポーズを更新
            self._pose = (x, y, self._normalize_angle(yaw))
        self.get_logger().info(
            f"Initial pose set: map({x:.2f}, {y:.2f}, {math.degrees(yaw):.0f}°) "
            f"offset=({self._offset_x:.2f}, {self._offset_y:.2f}, {math.degrees(self._offset_yaw):.0f}°)"
        )

    def get_initial_pose(self) -> dict:
        with self._lock:
            return {
                "offset_x": self._offset_x,
                "offset_y": self._offset_y,
                "offset_yaw": self._offset_yaw,
                "manually_set": self._offset_set,
            }

    def _apply_offset(self, x: float, y: float, yaw: float) -> tuple:
        """GLIM 生座標 → マップ座標に変換。
        1. ユーザーオフセット（位置合わせ）を適用
        2. LiDAR→車軸中心補正
        3. GLIM→マップの固定座標回転（マップはGLIM生座標なので現在は不要=0）
        """
        # 1. ユーザーオフセット
        cos_o = math.cos(self._offset_yaw)
        sin_o = math.sin(self._offset_yaw)
        rx = x * cos_o - y * sin_o + self._offset_x
        ry = x * sin_o + y * cos_o + self._offset_y
        ryaw = self._normalize_angle(yaw + self._offset_yaw)

        # 2. LiDAR→車軸中心
        if self.LIDAR_FORWARD_OFFSET != 0.0:
            rx -= self.LIDAR_FORWARD_OFFSET * math.cos(ryaw)
            ry -= self.LIDAR_FORWARD_OFFSET * math.sin(ryaw)

        # 3. GLIM→マップ座標回転 (X=前方,Y=左方 → X=右方,Y=上方)
        rot = self.GLIM_TO_MAP_ROTATION
        cos_r = math.cos(rot)
        sin_r = math.sin(rot)
        mx = rx * cos_r - ry * sin_r
        my = rx * sin_r + ry * cos_r
        myaw = self._normalize_angle(ryaw + rot)

        # デバッグ: 最初の数回だけ変換ログを出力
        if self._glim_pose_count <= self._glim_warmup + 2:
            self.get_logger().info(
                f"[COORD] GLIM({x:.2f},{y:.2f},{math.degrees(yaw):.0f}°) "
                f"-> offset({rx:.2f},{ry:.2f}) "
                f"-> map({mx:.2f},{my:.2f},{math.degrees(myaw):.0f}°)"
            )

        return (mx, my, myaw)

    # ---- Pose callbacks ----
    # ナビ時は保存マップと一致させるため GLIM のみ使用。GLIM 未受信時は odom も使わない
    # （初期姿勢が毎回同じになるのを防ぐ）。GLIM が止まったときだけ odom にフォールバック。

    def _odom_cb(self, msg: Odometry):
        with self._lock:
            now_ns = self.get_clock().now().nanoseconds
            if self._last_glim_ns == 0:
                # 一度も GLIM を受信していない間は odom で上書きしない
                return
            if (now_ns - self._last_glim_ns) < 1_500_000_000:
                # 1.5秒以内に GLIM を受信していれば odom は使わない
                self._odom_fallback_warned = False
                return
            # GLIM が 1.5秒以上途絶えた → odom フォールバック
            if not self._odom_fallback_warned:
                self._odom_fallback_warned = True
                self.get_logger().warning(
                    "GLIM pose lost! Falling back to odom (position may drift)."
                )
        p = msg.pose.pose
        yaw = self._quat_to_yaw(p.orientation)
        
        # LiDARは実機に対して-90度回転(X=RIGHT)して取り付けられているため
        # GLIM(LiDAR)のyawに90度(pi/2)を足してロボット本体のyawに変換する
        yaw = self._normalize_angle(yaw + math.pi / 2.0)
        
        with self._lock:
            self._raw_pose = (p.position.x, p.position.y, yaw)
            new_pose = self._apply_offset(p.position.x, p.position.y, yaw)
            self._pose = self._smooth_pose(new_pose)

    def _pose_cb(self, msg: PoseStamped):
        p = msg.pose
        yaw = self._quat_to_yaw(p.orientation)
        
        # LiDARは実機に対して-90度回転(X=RIGHT)して取り付けられているため
        # GLIM(LiDAR)のyawに90度(pi/2)を足してロボット本体のyawに変換する
        yaw = self._normalize_angle(yaw + math.pi / 2.0)
        
        with self._lock:
            self._glim_pose_count += 1
            self._last_glim_ns = self.get_clock().now().nanoseconds
            self._raw_pose = (p.position.x, p.position.y, yaw)

            # ウォームアップ完了時: 初回の安定ポーズでオフセット自動設定
            # ※ GLIM_TO_MAP_ROTATION は _apply_offset で常に適用されるため、ここでは不要
            if self._glim_pose_count == self._glim_warmup and not self._offset_set:
                gx, gy, gyaw = p.position.x, p.position.y, yaw
                
                # 自動初期化では、録画開始時のロボットはマップ上で上を向いている（+Y = pi/2）とする
                target_map_yaw = math.pi / 2.0
                target_iyaw = self._normalize_angle(target_map_yaw - self.GLIM_TO_MAP_ROTATION)
                
                self._offset_yaw = self._normalize_angle(target_iyaw - gyaw)
                cos_o = math.cos(self._offset_yaw)
                sin_o = math.sin(self._offset_yaw)
                
                # _apply_offsetを通ったあとの座標が (0,0) になるための rx_inter, ry_inter を逆算
                # (mx, my) = (0,0) なので、(ix, iy) = (0,0) になる。
                # したがって、rx_inter = LIDAR_FORWARD_OFFSET * cos(target_iyaw) など。
                rx_inter = self.LIDAR_FORWARD_OFFSET * math.cos(target_iyaw)
                ry_inter = self.LIDAR_FORWARD_OFFSET * math.sin(target_iyaw)
                
                self._offset_x = rx_inter - (gx * cos_o - gy * sin_o)
                self._offset_y = ry_inter - (gx * sin_o + gy * cos_o)
                self._offset_set = True
                self._pose = (0.0, 0.0, target_map_yaw)
                self.get_logger().info(
                    f"GLIM warmup complete. Auto-set offset: "
                    f"GLIM({gx:.2f},{gy:.2f},{math.degrees(gyaw):.0f}°) -> map(0,0, 90°)"
                )

            # 常にポーズを更新（ウォームアップ中もUIに位置を表示）
            new_pose = self._apply_offset(p.position.x, p.position.y, yaw)
            self._pose = self._smooth_pose(new_pose)

    def _smooth_pose(self, new_pose: tuple) -> tuple:
        """EMA平滑化フィルタ + ジャンプ検知。ロック保持中に呼ぶこと。"""
        nx, ny, nyaw = new_pose

        if self._pose is None:
            # 初回はそのまま採用
            return new_pose

        ox, oy, oyaw = self._pose
        jump = math.hypot(nx - ox, ny - oy)

        # ジャンプ検知: 物理的にありえない距離をジャンプしたら無視
        if jump > self.MAX_POSE_JUMP:
            self._glim_jump_count += 1
            self.get_logger().warning(
                f"Pose jump rejected: {jump:.2f}m (max={self.MAX_POSE_JUMP}m) "
                f"old=({ox:.2f},{oy:.2f}) new=({nx:.2f},{ny:.2f})"
            )
            return self._pose  # 前の値を維持

        # EMA 平滑化
        a = self.POSE_ALPHA
        sx = a * nx + (1 - a) * ox
        sy = a * ny + (1 - a) * oy
        # 角度の EMA は circular mean で計算
        syaw = self._normalize_angle(
            oyaw + a * self._normalize_angle(nyaw - oyaw)
        )
        return (sx, sy, syaw)

    @staticmethod
    def _quat_to_yaw(q) -> float:
        siny = 2.0 * (q.w * q.z + q.x * q.y)
        cosy = 1.0 - 2.0 * (q.y * q.y + q.z * q.z)
        return math.atan2(siny, cosy)

    # ---- Navigation API (called from web server thread) ----

    def set_planner(self, planner):
        """PathPlanner を注入。リプラン時に使用する。"""
        self._planner = planner

    def set_path(self, waypoints: list[tuple[float, float]], goal: tuple[float, float] = None, mode: str = "velocity", via_points=None):
        with self._lock:
            self._path = list(waypoints)
            self._path_index = 0
            self._navigating = True
            self._prev_angle_err = None  # D項をリセット
            self._min_dist_to_goal = float('inf')  # 通り過ぎ検知リセット
            self._nav_mode = mode
            self._pos_state = "TURN" # 位置制御なら最初からTURN
            self._pos_target = None
            self._pos_command_sent = False
            self._pos_cmd_time = 0.0
            self._via_points = list(via_points) if via_points else None

            # Stanley コントローラにパスをセット
            # self._stanley.set_path(list(waypoints))
            
            if goal is not None:
                self._goal = goal
            elif waypoints:
                self._goal = waypoints[-1]
        self._publish_path_viz(waypoints)
        self.get_logger().info(f"Navigation started: {len(waypoints)} waypoints, mode: {mode}")

    def stop(self):
        with self._lock:
            self._navigating = False
            self._path = []
        try:
            self.cmd_pub.publish(Twist())
        except Exception:
            pass
        if self._ble_sender:
            # キューに溜まった古い指令を破棄してから停止コマンドを送信
            self._ble_sender.flush_queue()
            self._ble_sender.send_velocity(0.0, 0.0)
        try:
            self.get_logger().info("Navigation stopped")
        except Exception:
            pass

    def get_state(self) -> dict:
        with self._lock:
            pose = self._pose
            if pose is not None:
                x, y, yaw = pose
                if self.DISPLAY_YAW_NEGATE:
                    yaw = -yaw
                pose = (x, y, self._normalize_angle(yaw + self.DISPLAY_YAW_OFFSET))

            # GLIM ヘルス情報
            now_ns = self.get_clock().now().nanoseconds
            glim_age_ms = -1  # 未受信
            if self._last_glim_ns > 0:
                glim_age_ms = (now_ns - self._last_glim_ns) / 1_000_000  # ms

            # 位置推定品質: high/medium/low
            if glim_age_ms < 0:
                pose_quality = "none"  # 未受信
            elif glim_age_ms < 500:
                pose_quality = "high"
            elif glim_age_ms < 2000:
                pose_quality = "medium"
            else:
                pose_quality = "low"

            out = {
                "pose": pose,
                "navigating": self._navigating,
                "nav_mode": getattr(self, "_nav_mode", "velocity"),
                "path_index": self._path_index,
                "path_length": len(self._path),
                "remaining": len(self._path) - self._path_index if self._path else 0,
                "glim_health": {
                    "pose_count": self._glim_pose_count,
                    "jump_count": self._glim_jump_count,
                    "age_ms": round(glim_age_ms, 0),
                    "quality": pose_quality,
                },
            }
        if self._ble_sender is not None:
            out["ble"] = self._ble_sender.get_status()
        else:
            out["ble"] = {"connected": False, "device": "AutoAttacker", "enabled": False}
        mc = self._last_motor_cmd
        out["motor"] = {"omega_l": round(mc[0], 3), "omega_r": round(mc[1], 3)} if mc else None
        return out

    # ---- Pure pursuit control (with progressive deceleration) ----

    def _control_loop(self):
        with self._lock:
            if not self._navigating or not self._path:
                return
            if self._pose is None:
                # 姿勢が取れるまで BLE/ cmd_vel は送らない（定期的にログ）
                now_ns = self.get_clock().now().nanoseconds
                if self._last_pose_warn_time == 0:
                    self._last_pose_warn_time = now_ns
                if (now_ns - self._last_pose_warn_time) > 2_000_000_000:  # 2秒ごと
                    self.get_logger().warning(
                        "Waiting for robot pose (odom/glim_ros) — BLE and cmd_vel not sent until pose is available"
                    )
                    self._last_pose_warn_time = now_ns
                return
            self._last_pose_warn_time = 0
            pose = self._pose
            path = list(self._path)  # snapshot
            goal_xy = self._goal

        x, y, yaw = pose
        goal_x, goal_y = goal_xy if goal_xy else path[-1]
        dist_to_goal = math.hypot(goal_x - x, goal_y - y)

        # ---- ゴール判定（通り過ぎ防止付き）----
        # (1) 距離が許容範囲内 → 到着
        # (2) 一度ゴール許容圏内に入った後、離れ始めた → 通り過ぎ → 停止
        #     ※ 判定基準を GOAL_TOLERANCE*1.5 に絞り、リプラン時の逸脱と混同しない
        self._min_dist_to_goal = min(self._min_dist_to_goal, dist_to_goal)
        overshoot = (
            self._min_dist_to_goal < self.GOAL_TOLERANCE * 1.5  # 許容圏付近まで来たことがある
            and dist_to_goal > self._min_dist_to_goal + 0.05     # かつ 5cm以上離れ始めた
        )
        if dist_to_goal < self.GOAL_TOLERANCE or overshoot:
            # ---- 割り込み停止: キュー破棄 → 停止命令を複数回送信 ----
            self.cmd_pub.publish(Twist())
            if self._ble_sender:
                self._ble_sender.flush_queue()
                for _ in range(3):  # 確実に停止させるため複数回送信
                    if self._nav_mode == "position":
                        self._ble_sender.send_position_command(0.0, 0.0, 0.0)
                    else:
                        self._ble_sender.send_velocity(0.0, 0.0)
                        
            with self._lock:
                self._navigating = False
                self._pos_state = "IDLE"
            reason = "overshoot detected" if overshoot else "within tolerance"
            self.get_logger().info(
                f"Goal reached! ({reason}, dist={dist_to_goal:.2f}m, min={self._min_dist_to_goal:.2f}m)"
            )

            # ゴール後に /sleep を3回 GET リクエスト（バックグラウンドで実行）
            def _send_sleep_requests():
                for i in range(3):
                    try:
                        urllib.request.urlopen("http://localhost:9001/sleep", timeout=5)
                        self.get_logger().info(f"Sleep request {i+1}/3 sent")
                    except Exception as e:
                        self.get_logger().warning(f"Sleep request {i+1}/3 failed: {e}")
            threading.Thread(target=_send_sleep_requests, daemon=True).start()
            if self._ble_sender:
                threading.Timer(1.0, self._ble_sender.send_atack_command).start()
                threading.Timer(3.0, self._ble_sender.send_position_command_back).start()
                

            # attack送信の5秒後に /start を GET（ゴールから合計6秒後）
            def _send_start_request():
                try:
                    urllib.request.urlopen("http://localhost:9000/start", timeout=5)
                    self.get_logger().info("Start request sent (6s after goal)")
                except Exception as e:
                    self.get_logger().warning(f"Start request failed: {e}")
            
            threading.Timer(6.0, _send_start_request).start()


            return

        if self._nav_mode == "position":
            self._control_loop_position(x, y, yaw, path, dist_to_goal)
        else:
            self._control_loop_velocity(x, y, yaw, path, dist_to_goal)

    # ---- Position-based step control ----
    # ステートマシン: TURN → WAIT_TURN → FORWARD → WAIT_FWD → (次のターゲット)
    #
    # ★ 完了検知:
    #   M5Stack からの「完了通知」は存在しない。GLIM のポーズ変化から推定する:
    #   - WAIT_TURN: 角度偏差が ANGLE_DEAD_ZONE 以下 → 旋回完了
    #   - WAIT_FWD:  ターゲットとの距離が GOAL_TOLERANCE 以下 → 直進完了
    #
    # ★ 二重送信防止:
    #   タイムアウト時はまず STOP コマンド (p0,0,0) を送り前の動作をキャンセル。
    #   0.3秒のセトリング後に最新ポーズから新しいコマンドを計算・送信する。
    #   → 万が一 STOP が遅れて前のコマンドが完了していても、
    #     新しいコマンドは最新ポーズ基準なので安全。

    # 位置制御パラメータ
    POS_TURN_TIMEOUT = 2.0       # 旋回完了待ちタイムアウト (秒)
    POS_FWD_TIMEOUT = 2.0        # 直進完了待ちタイムアウト (秒)
    POS_FWD_ANGLE_CORRECTION = 0.3  # 直進中角度補正閾値 (rad ≈ 17°)
    POS_SETTLE_TIME = 0.3        # STOP 後に次のコマンドを送るまでの待ち時間 (秒)

    def _control_loop_position(self, x, y, yaw, path, dist_to_goal):
        """位置制御(pコマンド)でのステップナビゲーション"""
        import time as _time

        # (1) ルックアヘッドターゲットの決定
        effective_lookahead = min(self.LOOKAHEAD, dist_to_goal * 0.8)
        effective_lookahead = max(effective_lookahead, 0.2)

        target = path[-1]  # デフォルトはゴール
        for i in range(self._path_index, len(path)):
            px, py = path[i]
            d = math.hypot(px - x, py - y)
            if d >= effective_lookahead:
                target = (px, py)
                with self._lock:
                    self._path_index = i
                break

        # ターゲットが変わった場合、STOP してから TURN へリセット
        if self._pos_target is None or math.hypot(
            target[0] - self._pos_target[0], target[1] - self._pos_target[1]
        ) > 0.05:
            if self._pos_state in ("WAIT_TURN", "WAIT_FWD"):
                self._send_stop_command()
            self._pos_target = target
            self._pos_state = "TURN"
            self._pos_cmd_time = 0.0

        dx = target[0] - x
        dy = target[1] - y
        target_angle = math.atan2(dy, dx)
        yaw_adjusted = yaw + self.POSE_YAW_OFFSET
        angle_err = self._normalize_angle(target_angle - yaw_adjusted)
        dist_to_target = math.hypot(dx, dy)
        now = _time.monotonic()

        # ========================
        # TURN: 旋回コマンドを送信
        # ========================
        if self._pos_state == "TURN":
            if abs(angle_err) < self.ANGLE_DEAD_ZONE:
                # 既に向きが合っている → 直接 FORWARD へ
                self._pos_state = "FORWARD"
                self._pos_cmd_time = 0.0
            else:
                # STOP 後のセトリング待ち
                if self._pos_cmd_time > 0 and (now - self._pos_cmd_time) < self.POS_SETTLE_TIME:
                    return  # まだ STOP のセトリング中
                self._send_turn_command(angle_err, x, y, yaw)
                self._pos_state = "WAIT_TURN"

        # ========================================
        # WAIT_TURN: 旋回の完了をポーズから検知
        # ========================================
        elif self._pos_state == "WAIT_TURN":
            if abs(angle_err) < self.ANGLE_DEAD_ZONE:
                # ✅ 完了: 向きが合った
                self._pos_state = "FORWARD"
                self._pos_cmd_time = 0.0
                self.get_logger().info("TURN complete (pose confirmed). Moving to FORWARD.")
            else:
                elapsed = now - self._pos_cmd_time
                if elapsed > self.POS_TURN_TIMEOUT:
                    # ⏰ タイムアウト: STOP → セトリング → TURN で再計算
                    self.get_logger().warning(
                        f"[WAIT_TURN] Timeout {elapsed:.1f}s "
                        f"(remaining err {math.degrees(angle_err):.1f}°). "
                        f"Sending STOP then retry."
                    )
                    self._send_stop_command()
                    self._pos_state = "TURN"
                    self._pos_cmd_time = now  # セトリング用タイマー開始

        # ==============================
        # FORWARD: 直進コマンドを送信
        # ==============================
        elif self._pos_state == "FORWARD":
            if dist_to_target < self.GOAL_TOLERANCE:
                # 既にターゲット付近
                self._pos_state = "TURN"
                self._pos_cmd_time = 0.0
            elif abs(angle_err) > self.TURN_IN_PLACE_THRESH:
                # 大きくずれている → TURN に戻る
                self._pos_state = "TURN"
                self._pos_cmd_time = 0.0
                self.get_logger().info(
                    f"[FORWARD] Angle deviation {math.degrees(angle_err):.0f}°, switching to TURN"
                )
            else:
                # STOP 後のセトリング待ち
                if self._pos_cmd_time > 0 and (now - self._pos_cmd_time) < self.POS_SETTLE_TIME:
                    return
                self._send_forward_command(dist_to_target, x, y, yaw)
                self._pos_state = "WAIT_FWD"

        # ========================================
        # WAIT_FWD: 直進の完了をポーズから検知
        # ========================================
        elif self._pos_state == "WAIT_FWD":
            if dist_to_target < self.GOAL_TOLERANCE:
                # ✅ 完了: ターゲットに到着
                self._pos_state = "TURN"
                self._pos_cmd_time = 0.0
                self.get_logger().info(f"[WAIT_FWD] Target reached (dist={dist_to_target:.2f}m)")
            elif abs(angle_err) > self.POS_FWD_ANGLE_CORRECTION:
                # 角度ずれ → STOP してから TURN で補正
                self.get_logger().info(
                    f"[WAIT_FWD] Angle correction needed ({math.degrees(angle_err):.0f}°). STOP then TURN."
                )
                self._send_stop_command()
                self._pos_state = "TURN"
                self._pos_cmd_time = now
            else:
                elapsed = now - self._pos_cmd_time
                if elapsed > self.POS_FWD_TIMEOUT:
                    # ⏰ タイムアウト: STOP → セトリング → FORWARD で再計算
                    self.get_logger().warning(
                        f"[WAIT_FWD] Timeout {elapsed:.1f}s "
                        f"(remaining {dist_to_target:.2f}m). "
                        f"Sending STOP then retry."
                    )
                    self._send_stop_command()
                    self._pos_state = "FORWARD"
                    self._pos_cmd_time = now

    def _send_stop_command(self):
        """STOP コマンド (p0,0,0) を送信して現在の動作をキャンセル"""
        if self._ble_sender:
            self._ble_sender.send_position_command(0.0, 0.0, 0.0)
            self.get_logger().info("[POS] STOP command sent")

    def _send_turn_command(self, angle_err, x, y, yaw):
        """旋回コマンドを計算して送信"""
        import time as _time
        turn_dist = angle_err * (self._wheel_base / 2.0)
        turn_rot = turn_dist / (2 * math.pi * self._wheel_radius)
        r_rot = turn_rot
        l_rot = -turn_rot
        if self._ble_sender:
            self._ble_sender.send_position_command(r_rot, l_rot, self._pos_speed)
            self.get_logger().info(
                f"[POS-TURN] err={math.degrees(angle_err):.1f}° r={r_rot:.2f} l={l_rot:.2f}"
            )
        self._pos_start_pose = (x, y, yaw)
        self._pos_cmd_time = _time.monotonic()

    def _send_forward_command(self, dist_to_target, x, y, yaw):
        """直進コマンドを計算して送信"""
        import time as _time
        max_step = min(dist_to_target, self.LOOKAHEAD)
        fwd_rot = max_step / (2 * math.pi * self._wheel_radius)
        r_rot = fwd_rot
        l_rot = fwd_rot
        if self._ble_sender:
            self._ble_sender.send_position_command(r_rot, l_rot, self._pos_speed)
            self.get_logger().info(
                f"[POS-FWD] dist={dist_to_target:.2f} step={max_step:.2f} r={r_rot:.2f} l={l_rot:.2f}"
            )
        self._pos_start_pose = (x, y, yaw)
        self._pos_cmd_time = _time.monotonic()

    # ---- Velocity-based continuous control (simple pursuit) ----

    PURSUIT_KP = 1.0  # 角度偏差への比例ゲイン (rad/s per rad)

    def _control_loop_velocity(self, x, y, yaw, path, dist_to_goal):
        """Simple pursuit: ルックアヘッドターゲットへ向かって前進するだけ。"""

        # ---- パスからの逸脱チェック & リプラン ----
        # nearest_idx は前回のインデックス付近のみ探索（前方 + 少し後方）
        # → 経由地点を飛ばして後方のセグメントにジャンプするのを防止
        current_idx = self._path_index
        lookback = 5  # 後方5ポイントまで
        search_start = max(0, current_idx - lookback)
        min_dist_to_path = float('inf')
        nearest_idx = current_idx
        for i in range(search_start, len(path)):
            d = math.hypot(path[i][0] - x, path[i][1] - y)
            if d < min_dist_to_path:
                min_dist_to_path = d
                nearest_idx = i

        goal_x, goal_y = path[-1]
        if min_dist_to_path > self.REPLAN_DEVIATION:
            self._try_replan(x, y, goal_x, goal_y)

        # ---- ルックアヘッドターゲット探索 ----
        effective_la = min(self.LOOKAHEAD, dist_to_goal * 0.6)
        effective_la = max(effective_la, 0.15)

        target = path[-1]
        for i in range(nearest_idx, len(path)):
            d = math.hypot(path[i][0] - x, path[i][1] - y)
            if d >= effective_la:
                target = path[i]
                break

        with self._lock:
            self._path_index = nearest_idx

        # ---- ターゲットへの角度偏差 ----
        dx = target[0] - x
        dy = target[1] - y
        target_angle = math.atan2(dy, dx)
        angle_err = self._normalize_angle(target_angle - (yaw + self.POSE_YAW_OFFSET))

        # ---- 角速度: 単純な P 制御 ----
        omega = self.PURSUIT_KP * angle_err
        omega = float(np.clip(omega, -self.MAX_ANGULAR, self.MAX_ANGULAR))

        # ---- 直進速度 ----
        # 角度偏差が大きいほど減速 (最低 0.2)
        angle_factor = max(0.2, math.cos(angle_err))
        linear = self.MAX_LINEAR * angle_factor * self.SPEED_SCALE

        cmd = Twist()
        cmd.linear.x = linear
        cmd.angular.z = omega
        self.cmd_pub.publish(cmd)

        # ---- BLE 送信 ----
        if self._ble_sender:
            omega_l, omega_r = _twist_to_lr_rad_s(
                cmd.linear.x, cmd.angular.z,
                self._wheel_base, self._wheel_radius,
            )
            self._ble_sender.send_velocity(omega_r, omega_l)
            self._last_motor_cmd = (omega_l, omega_r)

            now_ns = self.get_clock().now().nanoseconds
            if not hasattr(self, '_last_debug_ns') or (now_ns - self._last_debug_ns) > 200_000_000:
                self._last_debug_ns = now_ns
                self.get_logger().info(
                    f"[pursuit] "
                    f"tgt=({target[0]:.2f},{target[1]:.2f}) "
                    f"pose=({x:.2f},{y:.2f},yaw={math.degrees(yaw):.0f}°) "
                    f"target_angle={math.degrees(target_angle):.0f}° "
                    f"a_err={math.degrees(angle_err):.0f}° "
                    f"cmd=(v={cmd.linear.x:.3f},w={cmd.angular.z:.3f}) "
                    f"BLE_send=(L={omega_l:.2f},R={omega_r:.2f}) "
                    f"raw_yaw={math.degrees(yaw):.0f}° YAW_OFF={self.POSE_YAW_OFFSET}"
                )

    # ---- Replan (auto re-route when off-path) ----

    def _try_replan(self, x: float, y: float, gx: float, gy: float):
        """パスから大きく外れた時に自動リプランを試みる。経由地点を保持。"""
        now = _time.monotonic()
        if now - self._last_replan_time < self.REPLAN_INTERVAL:
            return  # 頻度制限
        if self._planner is None:
            return  # プランナー未設定
        self._last_replan_time = now

        try:
            # 経由地点が設定されている場合、未通過の経由地点を通るルートでリプラン
            remaining_via = None
            if self._via_points:
                remaining_via = []
                for vp in self._via_points:
                    # 現在位置よりゴールに近い経由地点のみ残す
                    d_via_to_goal = math.hypot(vp[0] - gx, vp[1] - gy)
                    d_robot_to_via = math.hypot(vp[0] - x, vp[1] - y)
                    # 経由地点がまだ前方にある（ロボットから離れている or ゴールまでの距離が遠い）
                    if d_robot_to_via > self.GOAL_TOLERANCE * 2:
                        remaining_via.append(vp)
                if not remaining_via:
                    remaining_via = None

            new_path = self._planner.plan_via((x, y), (gx, gy), remaining_via)
        except Exception as e:
            self.get_logger().warning(f"Replan failed: {e}")
            return

        if new_path is None:
            self.get_logger().warning("Replan returned no path")
            return

        with self._lock:
            self._path = list(new_path)
            self._path_index = 0
            self._min_dist_to_goal = float('inf')  # リプラン時はオーバーシュート検知をリセット
        self._publish_path_viz(new_path)
        via_info = f" (via {len(remaining_via)}pts)" if remaining_via else ""
        self.get_logger().info(f"Replanned: {len(new_path)} waypoints{via_info}")

    @staticmethod
    def _normalize_angle(a: float) -> float:
        while a > math.pi:
            a -= 2 * math.pi
        while a < -math.pi:
            a += 2 * math.pi
        return a

    def _publish_path_viz(self, waypoints):
        msg = Path()
        msg.header.frame_id = "map"
        msg.header.stamp = self.get_clock().now().to_msg()
        for wx, wy in waypoints:
            ps = PoseStamped()
            ps.header = msg.header
            ps.pose.position.x = float(wx)
            ps.pose.position.y = float(wy)
            ps.pose.orientation.w = 1.0
            msg.poses.append(ps)
        self.path_pub.publish(msg)

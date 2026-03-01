"""Joystick teleop: subscribes to /joy, converts stick X/Y to differential drive R,L and sends via BLE at 10Hz."""

import math
import threading
import time

import rclpy
from rclpy.node import Node
from sensor_msgs.msg import Joy

from .ble_velocity_sender import BLEVelocitySender


class JoyTeleop(Node):
    """ROS2 node: joy stick → differential drive BLE commands."""

    # ---- Tuning parameters ----
    MAX_SPEED = 3.0       # 最大車輪角速度 (rad/s)
    DEADZONE = 0.1        # スティックのデッドゾーン（0〜1）
    # 通常: axes[1]=左スティックY（前後）、axes[0]=左スティックX（左右）
    AXIS_LINEAR = 1       # 前後軸のインデックス
    AXIS_ANGULAR = 0      # 左右軸のインデックス
    SEND_HZ = 10          # BLE 送信レート

    def __init__(self):
        super().__init__("joy_teleop")

        self._ble_sender = BLEVelocitySender()
        self._ble_sender.start()

        self._linear = 0.0   # -1.0 .. 1.0
        self._angular = 0.0  # -1.0 .. 1.0
        self._lock = threading.Lock()

        self.create_subscription(Joy, "/joy", self._joy_cb, 10)

        self.get_logger().info(
            f"JoyTeleop ready — MAX_SPEED={self.MAX_SPEED} rad/s, "
            f"axes=({self.AXIS_LINEAR},{self.AXIS_ANGULAR}), "
            f"deadzone={self.DEADZONE}"
        )

    def _apply_deadzone(self, val: float) -> float:
        if abs(val) < self.DEADZONE:
            return 0.0
        # デッドゾーン外の値を 0〜1 にリマップ
        sign = 1.0 if val > 0 else -1.0
        return sign * (abs(val) - self.DEADZONE) / (1.0 - self.DEADZONE)

    def _joy_cb(self, msg: Joy):
        with self._lock:
            if len(msg.axes) > max(self.AXIS_LINEAR, self.AXIS_ANGULAR):
                self._linear = self._apply_deadzone(msg.axes[self.AXIS_LINEAR])
                self._angular = self._apply_deadzone(msg.axes[self.AXIS_ANGULAR])
            else:
                self.get_logger().warning(
                    f"Joy message has only {len(msg.axes)} axes, "
                    f"expected at least {max(self.AXIS_LINEAR, self.AXIS_ANGULAR) + 1}"
                )
        
        self._send_loop()

    def _send_loop(self):
        # 100ms 間隔を厳守するためのスロットリング
        now = time.monotonic()
        if hasattr(self, '_last_send_time') and (now - self._last_send_time) < (1.0 / self.SEND_HZ):
            return

        with self._lock:
            linear = self._linear
            angular = self._angular

        # デッドゾーンによって速度差ゼロになった場合、連続して 0.0,0.0 を送り続ける必要はない
        # ただし、停止コマンドとして一度は 0,0 を送る
        if abs(linear) < 1e-3 and abs(angular) < 1e-3:
            if getattr(self, '_stopped', False):
                return
            self._stopped = True
        else:
            self._stopped = False

        self._last_send_time = now

        # 差動二輪ミキシング:
        #   axes[0] 左正 → 左旋回したい → 右タイヤを速く、左タイヤを遅く
        #   R = linear + angular
        #   L = linear - angular
        speed_r = (linear + angular) * self.MAX_SPEED
        speed_l = (linear - angular) * self.MAX_SPEED

        # クランプ
        speed_r = max(-self.MAX_SPEED, min(self.MAX_SPEED, speed_r))
        speed_l = max(-self.MAX_SPEED, min(self.MAX_SPEED, speed_l))

        # BLE送信: send_velocity(first, second) → "first,second" 文字列
        # MCU は (R, L) の順で受け取るので、R を第1引数にする
        self._ble_sender.send_velocity(speed_r, speed_l)
        
        # 稀に動いていることを知らせるためのログ (1秒に1回など)
        if not hasattr(self, '_last_log_time') or (now - self._last_log_time) > 1.0:
            self._last_log_time = now
            self.get_logger().info(f"Joy TX: R={speed_r:.2f}, L={speed_l:.2f}")

    def destroy_node(self):
        self._ble_sender.send_velocity(0.0, 0.0)
        self._ble_sender.stop()
        super().destroy_node()


def main():
    """Standalone entry point (for testing)."""
    rclpy.init()
    node = JoyTeleop()
    try:
        rclpy.spin(node)
    except KeyboardInterrupt:
        pass
    finally:
        node.destroy_node()
        rclpy.shutdown()

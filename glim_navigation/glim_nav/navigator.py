"""ROS2 navigator: subscribes to pose, publishes cmd_vel to follow planned path."""

import math
import threading
import numpy as np

import rclpy
from rclpy.node import Node
from rclpy.qos import QoSProfile, ReliabilityPolicy, DurabilityPolicy
from geometry_msgs.msg import Twist, PoseStamped
from nav_msgs.msg import Odometry, Path


class Navigator(Node):
    LOOKAHEAD = 0.5        # pure pursuit lookahead distance (m)
    GOAL_TOLERANCE = 0.3   # close enough to declare arrival (m)
    MAX_LINEAR = 0.3       # m/s
    MAX_ANGULAR = 0.8      # rad/s

    def __init__(self):
        super().__init__("glim_navigator")

        self._lock = threading.Lock()
        self._pose = None          # (x, y, yaw)
        self._path = []            # list of (x, y) waypoints
        self._path_index = 0
        self._navigating = False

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

    # ---- Pose callbacks ----

    def _odom_cb(self, msg: Odometry):
        p = msg.pose.pose
        yaw = self._quat_to_yaw(p.orientation)
        with self._lock:
            self._pose = (p.position.x, p.position.y, yaw)

    def _pose_cb(self, msg: PoseStamped):
        p = msg.pose
        yaw = self._quat_to_yaw(p.orientation)
        with self._lock:
            self._pose = (p.position.x, p.position.y, yaw)

    @staticmethod
    def _quat_to_yaw(q) -> float:
        siny = 2.0 * (q.w * q.z + q.x * q.y)
        cosy = 1.0 - 2.0 * (q.y * q.y + q.z * q.z)
        return math.atan2(siny, cosy)

    # ---- Navigation API (called from web server thread) ----

    def set_path(self, waypoints: list[tuple[float, float]]):
        with self._lock:
            self._path = list(waypoints)
            self._path_index = 0
            self._navigating = True
        self._publish_path_viz(waypoints)
        self.get_logger().info(f"Navigation started: {len(waypoints)} waypoints")

    def stop(self):
        with self._lock:
            self._navigating = False
            self._path = []
        self.cmd_pub.publish(Twist())
        self.get_logger().info("Navigation stopped")

    def get_state(self) -> dict:
        with self._lock:
            return {
                "pose": self._pose,
                "navigating": self._navigating,
                "path_index": self._path_index,
                "path_length": len(self._path),
                "remaining": len(self._path) - self._path_index if self._path else 0,
            }

    # ---- Pure pursuit control ----

    def _control_loop(self):
        with self._lock:
            if not self._navigating or self._pose is None or not self._path:
                return
            pose = self._pose
            path = self._path
            idx = self._path_index

        x, y, yaw = pose
        goal_x, goal_y = path[-1]
        dist_to_goal = math.hypot(goal_x - x, goal_y - y)

        if dist_to_goal < self.GOAL_TOLERANCE:
            self.cmd_pub.publish(Twist())
            with self._lock:
                self._navigating = False
            self.get_logger().info("Goal reached!")
            return

        # Find lookahead point
        target = None
        for i in range(idx, len(path)):
            px, py = path[i]
            d = math.hypot(px - x, py - y)
            if d >= self.LOOKAHEAD:
                target = (px, py)
                with self._lock:
                    self._path_index = i
                break
        if target is None:
            target = path[-1]

        dx = target[0] - x
        dy = target[1] - y
        target_angle = math.atan2(dy, dx)
        angle_err = self._normalize_angle(target_angle - yaw)

        cmd = Twist()
        if abs(angle_err) > 0.5:
            cmd.angular.z = np.clip(angle_err * 1.5, -self.MAX_ANGULAR, self.MAX_ANGULAR)
            cmd.linear.x = 0.05
        else:
            cmd.linear.x = min(self.MAX_LINEAR, dist_to_goal)
            cmd.angular.z = np.clip(angle_err * 2.0, -self.MAX_ANGULAR, self.MAX_ANGULAR)

        self.cmd_pub.publish(cmd)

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

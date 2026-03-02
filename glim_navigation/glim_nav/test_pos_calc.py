import math
import sys

WHEEL_BASE = 0.6       # m
WHEEL_RADIUS = 0.05    # m
POS_SPEED = 5.0        # rad/s

def test_straight(dist):
    fwd_rot = dist / (2 * math.pi * WHEEL_RADIUS)
    r_rot = fwd_rot
    l_rot = fwd_rot
    cmd = f"p{r_rot:.4f},{l_rot:.4f},{POS_SPEED:.4f}"
    print(f"Straight {dist}m -> r_rot={r_rot:.4f}, l_rot={l_rot:.4f} | CMD: {cmd}")

def test_turn(angle_deg):
    angle_err = math.radians(angle_deg)
    turn_dist = angle_err * (WHEEL_BASE / 2.0)
    turn_rot = turn_dist / (2 * math.pi * WHEEL_RADIUS)
    r_rot = turn_rot
    l_rot = -turn_rot
    cmd = f"p{r_rot:.4f},{l_rot:.4f},{POS_SPEED:.4f}"
    print(f"Turn {angle_deg}° -> r_rot={r_rot:.4f}, l_rot={l_rot:.4f} | CMD: {cmd}")

if __name__ == "__main__":
    print("--- Test Computations for Position Control ---")
    test_straight(1.0)
    test_straight(0.5)
    test_turn(90)
    test_turn(-90)
    test_turn(180)
    print("----------------------------------------------")

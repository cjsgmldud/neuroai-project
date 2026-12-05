#!/usr/bin/env python3
"""ROS node: Duckiebot camera -> fly-connectome policy -> driving command.

Run it anywhere ROS can reach the robot (inside a Duckietown ROS container on your laptop, or on
the robot itself), with policy.npz from export_model.py:

  export VEHICLE_NAME=entebot209
  python3 fly_policy_node.py --policy policy.npz
  python3 fly_policy_node.py --policy policy.npz --dry_run     # print actions, do not drive

Subscribes  /<veh>/camera_node/image/compressed       (sensor_msgs/CompressedImage)
Publishes   /<veh>/joy_mapper_node/car_cmd           (duckietown_msgs/Twist2DStamped: v, omega)
            The robot's own kinematics node turns (v, omega) into wheel commands with ITS calibration
            (gain, trim), the same formula the simulator uses. In the default joystick mode the car_cmd
            switch forwards this topic to the wheels. Check the names on your robot with `rostopic list`
            and change --cmd_topic if needed.
Stops the robot (v = omega = 0) on Ctrl+C, and if no camera image arrives for 0.5 s.
"""
import os, sys, time, argparse
import numpy as np
import cv2
import rospy
from sensor_msgs.msg import CompressedImage
from duckietown_msgs.msg import Twist2DStamped

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from fly_policy import FlyPolicy  # noqa: E402

parser = argparse.ArgumentParser()
parser.add_argument("--policy", required=True)
parser.add_argument("--veh", default=os.environ.get("VEHICLE_NAME", ""))
parser.add_argument("--cmd_topic", default=None, help="default: /<veh>/joy_mapper_node/car_cmd")
parser.add_argument("--speed_scale", type=float, default=1.0, help="multiply v and omega (start lower, e.g. 0.7)")
parser.add_argument("--no_noise", action="store_true", help="turn off ORN noise (deterministic)")
parser.add_argument("--dry_run", action="store_true")
args, _ = parser.parse_known_args()
if not args.veh:
    raise SystemExit("Set VEHICLE_NAME or pass --veh <robot name>")

policy = FlyPolicy(args.policy, noise=not args.no_noise)
rospy.init_node("fly_policy_node")
cmd_topic = args.cmd_topic or f"/{args.veh}/joy_mapper_node/car_cmd"
pub = rospy.Publisher(cmd_topic, Twist2DStamped, queue_size=1)
state = {"last": 0.0, "n": 0, "t0": time.time()}


def send(v, omega):
    msg = Twist2DStamped()
    msg.header.stamp = rospy.Time.now()
    msg.v, msg.omega = v, omega
    if not args.dry_run:
        pub.publish(msg)


def on_image(msg):
    bgr = cv2.imdecode(np.frombuffer(msg.data, np.uint8), cv2.IMREAD_COLOR)
    if bgr is None:
        return
    steer, info = policy.act(cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB))
    send(policy.SPEED * args.speed_scale, steer * args.speed_scale)
    state["last"] = time.time()
    state["n"] += 1
    if state["n"] % 30 == 0:
        rate = state["n"] / (time.time() - state["t0"])
        rospy.loginfo(f"action {info['action']} (steer {steer:+.1f}) | {rate:.1f} decisions/s")


def watchdog(_):
    if time.time() - state["last"] > 0.5:
        send(0.0, 0.0)


rospy.Subscriber(f"/{args.veh}/camera_node/image/compressed", CompressedImage, on_image,
                 queue_size=1, buff_size=2 ** 24)
rospy.Timer(rospy.Duration(0.1), watchdog)
rospy.on_shutdown(lambda: send(0.0, 0.0))
rospy.loginfo(f"fly policy: {policy.cfg.get('run')} -> {cmd_topic}" + (" (dry run)" if args.dry_run else ""))
rospy.spin()

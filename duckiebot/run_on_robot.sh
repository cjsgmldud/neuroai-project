#!/bin/bash
# Run an exported fly policy ON THE DUCKIEBOT, inside a Duckietown ROS container already on the robot.
#
#   bash ~/fly/run_on_robot.sh                                   # list the policies
#   bash ~/fly/run_on_robot.sh apl_topk_g99_s0 --dry_run         # print actions only, robot does not move
#   bash ~/fly/run_on_robot.sh apl_topk_g99_s0 --speed_scale 0.7 # drive (Ctrl+C stops the robot)
#
# Any option after the policy name goes to fly_policy_node.py (--dry_run, --speed_scale, --no_noise, --cmd_topic).
DIR="$(cd "$(dirname "$0")" && pwd)"
if [ -z "$1" ]; then
    echo "Policies in $DIR/policies:"; ls "$DIR/policies" | grep '\.npz$' | sed 's/\.npz$//'; exit 0
fi
POLICY="$DIR/policies/$1.npz"
[ -f "$POLICY" ] || { echo "No policy $POLICY"; exit 1; }
VEH="${VEHICLE_NAME:-$(hostname)}"

# Use an image that is already on the robot (no download): dt-core has ROS, OpenCV, NumPy and duckietown_msgs
IMAGE="${IMAGE:-$(docker images --format '{{.Repository}}:{{.Tag}}' | grep -m1 -E 'duckietown/dt-core:')}"
[ -n "$IMAGE" ] || IMAGE="$(docker images --format '{{.Repository}}:{{.Tag}}' | grep -m1 -E 'duckietown/dt-(car-interface|ros-commons):')"
[ -n "$IMAGE" ] || { echo "No Duckietown ROS image found (docker images). Set IMAGE=<name:tag>."; exit 1; }
echo "Robot $VEH | image $IMAGE | policy $1"

docker run -it --rm --net host -v "$DIR":/fly \
    -e VEHICLE_NAME="$VEH" -e ROS_MASTER_URI=http://localhost:11311 \
    "$IMAGE" python3 /fly/fly_policy_node.py --policy "/fly/policies/$1.npz" "${@:2}"

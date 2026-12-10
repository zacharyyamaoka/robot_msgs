"""How long building one message takes, per type: best-of-N microseconds, CPU and wall, with the
load average beside it (this machine runs many agents; a number without its load is not a number).

    cd ~/robot_msgs && uv run --isolated python benchmarks/construction.py
    cd ~/robot_msgs && uv run --isolated python benchmarks/construction.py --json /tmp/after.json
    cd ~/robot_msgs && uv run --isolated python benchmarks/construction.py --src /path/to/old/src --json /tmp/before.json
    cd ~/robot_msgs && python3 benchmarks/construction.py --compare /tmp/before.json /tmp/after.json

`--src` measures another checkout's code (an older version) with this same script, so before and
after are timed by one ruler. Each case is timed `--repeat` times over `--number` calls; the best
run is reported (the least disturbed by other processes), as `timeit` recommends.
"""

from __future__ import annotations

import argparse
import json
import os
import sys
import time
from collections.abc import Callable
from typing import Any


def cases() -> dict[str, tuple[Callable[[], Any], int]]:
    """name -> (zero-argument build, calls per timed run)."""
    import numpy as np

    from robot_msgs.control import JointCommand, ServoCommand, ServoState
    from robot_msgs.geometry import Pose
    from robot_msgs.sensor import CameraInfo, Image, JointState, RgbdFrame
    from robot_msgs.std import Header
    from robot_msgs.trajectory import JointTrajectory

    six = [f"j{i}" for i in range(6)]
    q6 = np.linspace(-1.0, 1.0, 6)
    owner = JointState(name=six, position=q6)
    color = np.zeros((48, 64, 3), np.uint8)
    depth = np.zeros((48, 64), np.uint16)
    image_c = Image(data=color, encoding="rgb8")
    image_d = Image(data=depth, encoding="16UC1")
    k = np.array([[600.0, 0, 320], [0, 600, 240], [0, 0, 1]])
    t = np.linspace(0, 1, 50)
    positions = np.column_stack([t] * 6)
    trajectory = JointTrajectory(joint_names=six, t=t, positions=positions)
    stamped = Header(stamp=1_761_600_000.25, frame_id="base")
    return {
        "Header()": (lambda: Header(), 20000),
        "Header(stamp, frame_id)": (lambda: Header(stamp=1_761_600_000.25, frame_id="base"), 20000),
        "JointState 1 joint (lists, p/v/e)": (
            lambda: JointState(name=["j"], position=[0.0], velocity=[0.0], effort=[0.0]),
            20000,
        ),
        "JointState 1 joint (position only)": (
            lambda: JointState(name=["j"], position=[0.0]),
            20000,
        ),
        "JointState 6 joints (ndarray p/v/e)": (
            lambda: JointState(name=six, position=q6, velocity=q6, effort=q6),
            10000,
        ),
        "JointState 6 joints (owned views, header)": (
            lambda: JointState(
                name=owner.name, position=owner.position, velocity=owner.position, header=stamped
            ),
            10000,
        ),
        "JointCommand position": (
            lambda: JointCommand(
                joint="j", mode="position", position=0.1, speed=1.0, max_effort=2.0
            ),
            20000,
        ),
        "ServoCommand 1 servo": (lambda: ServoCommand(name=["m"], position=[0.0]), 20000),
        "ServoCommand 6 servos (gains)": (
            lambda: ServoCommand(
                name=six,
                position=q6,
                velocity=q6,
                stiffness=[10.0] * 6,
                damping=[1.0] * 6,
                max_effort=[2.0] * 6,
            ),
            5000,
        ),
        "ServoState 1 servo (p/v/e)": (
            lambda: ServoState(name=["m"], position=[0.0], velocity=[0.0], effort=[0.0]),
            20000,
        ),
        "ServoState 6 servos (all fields)": (
            lambda: ServoState(
                name=six,
                position=q6,
                velocity=q6,
                effort=q6,
                temperature=q6,
                voltage=q6,
                fault=[0] * 6,
                seq=3,
            ),
            5000,
        ),
        "Image 64x48 rgb8": (lambda: Image(data=color, encoding="rgb8"), 10000),
        "RgbdFrame (prebuilt images)": (lambda: RgbdFrame(color=image_c, depth=image_d), 20000),
        "CameraInfo (k only)": (lambda: CameraInfo(width=640, height=480, k=k), 5000),
        "Pose.from_xyz_rpy": (lambda: Pose.from_xyz_rpy(0.4, -0.1, 0.25, 0.0, 1.0, 0.3), 5000),
        "JointTrajectory 50x6": (
            lambda: JointTrajectory(joint_names=six, t=t, positions=positions),
            5000,
        ),
        "JointTrajectory slice [10:20]": (lambda: trajectory[10:20], 5000),
    }


def measure(build: Callable[[], Any], number: int, repeat: int) -> dict[str, float]:
    best_wall = best_cpu = float("inf")
    for _ in range(repeat):
        wall, cpu = time.perf_counter(), time.process_time()
        for _ in range(number):
            build()
        cpu = time.process_time() - cpu
        wall = time.perf_counter() - wall
        best_wall, best_cpu = min(best_wall, wall), min(best_cpu, cpu)
    return {"wall_us": best_wall / number * 1e6, "cpu_us": best_cpu / number * 1e6}


def run(repeat: int, only: str | None) -> dict[str, Any]:
    import numpy as np

    import robot_msgs

    load_before = os.getloadavg()
    results = {}
    for name, (build, number) in cases().items():
        if only and only.lower() not in name.lower():
            continue
        build()  # warm caches, imports
        results[name] = measure(build, number, repeat)
        wall, cpu = results[name]["wall_us"], results[name]["cpu_us"]
        print(f"{name:42s} wall {wall:8.2f} us   cpu {cpu:8.2f} us", flush=True)
    load_after = os.getloadavg()
    print(f"load average {load_before[0]:.1f} -> {load_after[0]:.1f}  (cores: {os.cpu_count()})")
    return {
        "robot_msgs": getattr(robot_msgs, "__version__", "?"),
        "source": robot_msgs.__file__,
        "numpy": np.__version__,
        "python": sys.version.split()[0],
        "repeat": repeat,
        "load_average": [load_before[0], load_after[0]],
        "results": results,
    }


def compare(before_path: str, after_path: str) -> None:
    before = json.load(open(before_path))
    after = json.load(open(after_path))
    print(
        f"before robot_msgs {before['robot_msgs']} (load {before['load_average'][0]:.0f}->"
        f"{before['load_average'][1]:.0f}), after {after['robot_msgs']} "
        f"(load {after['load_average'][0]:.0f}->{after['load_average'][1]:.0f}); best of "
        f"{after['repeat']}, microseconds per message"
    )
    print("| message | before cpu | after cpu | speed-up | before wall | after wall |")
    print("|---|---:|---:|---:|---:|---:|")
    for name, new in after["results"].items():
        old = before["results"].get(name)
        if old is None:
            continue
        print(
            f"| {name} | {old['cpu_us']:.2f} | {new['cpu_us']:.2f} | "
            f"{old['cpu_us'] / new['cpu_us']:.2f}x | {old['wall_us']:.2f} | {new['wall_us']:.2f} |"
        )


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--src", help="measure robot_msgs from this src/ directory instead")
    parser.add_argument("--json", help="also write the results here")
    parser.add_argument("--repeat", type=int, default=9)
    parser.add_argument("--only", help="only cases whose name contains this")
    parser.add_argument("--compare", nargs=2, metavar=("BEFORE", "AFTER"))
    args = parser.parse_args()
    if args.compare:
        compare(*args.compare)
        return
    if args.src:
        sys.path.insert(0, os.path.abspath(args.src))
    report = run(args.repeat, args.only)
    if args.json:
        with open(args.json, "w") as out:
            json.dump(report, out, indent=1)


if __name__ == "__main__":
    main()

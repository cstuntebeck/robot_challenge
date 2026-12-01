"""Run the blind G1 policy in MuJoCo only; this script has no hardware interface."""

import argparse
import json
import math
import os
import threading
import time
from typing import Mapping, Sequence

import mujoco
import numpy as np
import torch
import yaml
import mujoco.viewer

if __package__:
    from .g23_policy_controller import G1PolicyController
else:
    from g23_policy_controller import G1PolicyController


SDK_NAMES = [
    "left_hip_pitch_joint", "left_hip_roll_joint", "left_hip_yaw_joint",
    "left_knee_joint", "left_ankle_pitch_joint", "left_ankle_roll_joint",
    "right_hip_pitch_joint", "right_hip_roll_joint", "right_hip_yaw_joint",
    "right_knee_joint", "right_ankle_pitch_joint", "right_ankle_roll_joint",
    "waist_yaw_joint", "", "",
    "left_shoulder_pitch_joint", "left_shoulder_roll_joint", "left_shoulder_yaw_joint",
    "left_elbow_joint", "left_wrist_roll_joint", "", "",
    "right_shoulder_pitch_joint", "right_shoulder_roll_joint", "right_shoulder_yaw_joint",
    "right_elbow_joint", "right_wrist_roll_joint", "", "",
]


class KeyboardVelocityCommands:
    _KEY_COMMANDS = {
        "i": ("lin_vel_x", 0, 0.2),
        "k": ("lin_vel_x", 0, -0.2),
        "j": ("lin_vel_y", 1, 0.15),
        "l": ("lin_vel_y", 1, -0.15),
        "u": ("ang_vel_z", 2, 0.3),
        "o": ("ang_vel_z", 2, -0.3),
    }

    def __init__(self, ranges: Mapping[str, Sequence[float]]) -> None:
        self._ranges = ranges
        self._target = [0.0, 0.0, 0.0]
        self._lock = threading.Lock()
        self._ready = False
        self._armed = False

    def set_ready(self) -> None:
        with self._lock:
            self._ready = True

    def handle_key(self, key: int) -> None:
        with self._lock:
            if 0 <= key < 128 and chr(key).lower() == "x":
                self._target = [0.0, 0.0, 0.0]
                return
            if key in (257, 335):
                if self._ready:
                    self._armed = True
                return
            if not self._ready or not self._armed or not 0 <= key < 128:
                return

            command = self._KEY_COMMANDS.get(chr(key).lower())
            if command is None:
                return

            range_name, axis, requested = command
            lower, upper = self._ranges[range_name]
            self._target[axis] = max(float(lower), min(float(upper), requested))

    def get_target(self) -> tuple[float, float, float]:
        with self._lock:
            if not self._armed:
                return (0.0, 0.0, 0.0)
            return tuple(self._target)


def effort_limit(joint_name):
    if any(part in joint_name for part in ("hip_pitch", "hip_yaw", "waist_yaw")):
        return 88.0
    if any(part in joint_name for part in ("hip_roll", "knee")):
        return 139.0
    return 25.0


def quat_rotate_inverse(q_wxyz, vector):
    w, x, y, z = q_wxyz
    rotation = np.array([
        [1 - 2 * (y * y + z * z), 2 * (x * y - w * z), 2 * (x * z + w * y)],
        [2 * (x * y + w * z), 1 - 2 * (x * x + z * z), 2 * (y * z - w * x)],
        [2 * (x * z - w * y), 2 * (y * z + w * x), 1 - 2 * (x * x + y * y)],
    ])
    return rotation.T @ vector


def parse_args():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("policy", help="Path to the exported TorchScript policy.pt")
    parser.add_argument("deploy", help="Path to the matching deploy.yaml")
    parser.add_argument("--xml", required=True, help="Path to the Unitree G1 23-DoF MuJoCo XML")
    parser.add_argument("--output", default="noel/sim2real/mujoco_result.json")
    parser.add_argument(
        "--duration",
        type=float,
        default=None,
        help="Optional simulation duration in seconds (default: 5; max 60; keyboard mode runs until closed)",
    )
    parser.add_argument("--vx", type=float, default=0.0)
    parser.add_argument("--vy", type=float, default=0.0)
    parser.add_argument("--wz", type=float, default=0.0)
    parser.add_argument(
        "--keyboard",
        action="store_true",
        help="Read latched IJKL/UO velocity commands in the viewer (simulation only)",
    )
    parser.add_argument(
        "--startup-stand-seconds",
        type=float,
        default=2.0,
        help="Zero-command stand phase before keyboard control is ready",
    )
    parser.add_argument(
        "--viewer-camera",
        choices=("fixed", "tracking"),
        default=None,
        help="Viewer camera mode (default: fixed; keyboard mode: tracking)",
    )
    parser.add_argument(
        "--viewer",
        action="store_true",
        help="Show the MuJoCo window and keep the final pose visible until it is closed",
    )
    args = parser.parse_args()
    if args.duration is None and not args.keyboard:
        args.duration = 5.0
    if args.keyboard and not args.viewer:
        parser.error("--keyboard requires --viewer")
    if args.viewer_camera is None:
        args.viewer_camera = "tracking" if args.keyboard else "fixed"
    return args


def main():
    args = parse_args()
    if args.duration is not None and (
        not math.isfinite(args.duration) or not 0 < args.duration <= 60
    ):
        raise SystemExit("--duration must be finite and between 0 and 60 seconds")
    if args.keyboard and (
        not math.isfinite(args.startup_stand_seconds)
        or args.startup_stand_seconds < 0
        or (
            args.duration is not None
            and args.startup_stand_seconds >= args.duration
        )
    ):
        raise SystemExit(
            "--startup-stand-seconds must be finite, non-negative, and shorter than --duration when set"
        )

    with open(args.deploy, encoding="utf-8") as deploy_file:
        config = yaml.safe_load(deploy_file)

    preset_command = (args.vx, args.vy, args.wz)
    ranges = config["commands"]["base_velocity"]["ranges"]
    for name, value in zip(("lin_vel_x", "lin_vel_y", "ang_vel_z"), preset_command):
        bounds = ranges[name]
        if not math.isfinite(value) or not bounds[0] <= value <= bounds[1]:
            raise SystemExit(f"--{name} must be within trained range {bounds}")

    model = mujoco.MjModel.from_xml_path(args.xml)
    data = mujoco.MjData(model)
    policy_period = float(config["step_dt"])
    model.opt.timestep = 0.002
    policy_steps = policy_period / model.opt.timestep
    decimation = round(policy_steps)
    if decimation < 1 or not math.isclose(policy_steps, decimation, rel_tol=0, abs_tol=1e-8):
        raise ValueError("policy step must be an integer multiple of MuJoCo timestep")

    policy = torch.jit.load(args.policy, map_location="cpu").eval()
    controller = G1PolicyController(config, lambda observation: infer(observation, policy))
    joint_names = [SDK_NAMES[index] for index in controller.joint_ids_map]
    qpos_addresses = np.array([
        model.jnt_qposadr[model.joint(name).id] for name in joint_names
    ])
    dof_addresses = np.array([
        model.jnt_dofadr[model.joint(name).id] for name in joint_names
    ])
    actuator_ids = np.array([model.actuator(name).id for name in joint_names])
    model.dof_armature[dof_addresses] = 0.01

    data.qpos[2] = 0.80
    data.qpos[qpos_addresses] = controller.default_joint_pos
    mujoco.mj_forward(model, data)
    initial_base_position = data.qpos[:3].copy()

    kp = np.asarray(controller.stiffness)
    kd = np.asarray(controller.damping)
    torque_limits = np.array([effort_limit(name) for name in joint_names])
    ticks = (
        None
        if args.duration is None
        else math.ceil(args.duration / policy_period)
    )
    measured_velocities = []
    fall_time = None
    executed_ticks = 0
    output = None
    viewer = None
    keyboard_commands = KeyboardVelocityCommands(ranges) if args.keyboard else None
    active_command = np.zeros(3) if args.keyboard else np.asarray(preset_command)
    command_slew_rates = np.array([0.25, 0.25, 0.5])
    keyboard_ready = False

    if args.viewer:
        viewer = mujoco.viewer.launch_passive(
            model,
            data,
            key_callback=keyboard_commands.handle_key if keyboard_commands else None,
        )
        if args.viewer_camera == "tracking":
            viewer.cam.type = mujoco.mjtCamera.mjCAMERA_TRACKING
            viewer.cam.trackbodyid = model.body("pelvis").id
        else:
            viewer.cam.type = mujoco.mjtCamera.mjCAMERA_FREE
            viewer.cam.lookat[:] = initial_base_position
        viewer.cam.distance = 3.5
        viewer.cam.elevation = -15.0
        viewer.cam.azimuth = 90.0
    if args.keyboard:
        print(
            "Keyboard simulation: zero-command stand first; then press Enter to arm. "
            "I/K forward/back, J/L left/right, U/O turn, X ramps to zero."
        )

    try:
        simulation_started = time.perf_counter()
        tick = 0
        while ticks is None or tick < ticks:
            if viewer is not None and not viewer.is_running():
                break
            if keyboard_commands is not None:
                if (
                    not keyboard_ready
                    and tick * policy_period >= args.startup_stand_seconds
                ):
                    keyboard_commands.set_ready()
                    keyboard_ready = True
                    print("Stand phase complete; press Enter in the MuJoCo window to arm.")
                target_command = np.asarray(keyboard_commands.get_target())
                max_command_change = command_slew_rates * policy_period
                active_command += np.clip(
                    target_command - active_command,
                    -max_command_change,
                    max_command_change,
                )
            tick_started = time.perf_counter()
            gravity = quat_rotate_inverse(data.qpos[3:7], np.array([0.0, 0.0, -1.0]))
            output = controller.step(
                base_ang_vel=data.qvel[3:6].tolist(),
                projected_gravity=gravity.tolist(),
                velocity_commands=active_command.tolist(),
                joint_pos=data.qpos[qpos_addresses].tolist(),
                joint_vel=data.qvel[dof_addresses].tolist(),
            )
            for _ in range(decimation):
                torque = kp * (
                    np.asarray(output.joint_targets) - data.qpos[qpos_addresses]
                ) - kd * data.qvel[dof_addresses]
                data.ctrl[actuator_ids] = np.clip(torque, -torque_limits, torque_limits)
                mujoco.mj_step(model, data)

            measured_velocities.append(
                quat_rotate_inverse(data.qpos[3:7], data.qvel[:3])[:2]
            )
            executed_ticks += 1
            gravity_z = quat_rotate_inverse(
                data.qpos[3:7], np.array([0.0, 0.0, -1.0])
            )[2]
            if fall_time is None and (data.qpos[2] < 0.45 or gravity_z > -0.6):
                fall_time = round(executed_ticks * policy_period, 3)
            if viewer is not None:
                viewer.sync()
                remaining = policy_period - (time.perf_counter() - tick_started)
                if remaining > 0:
                    time.sleep(remaining)
            if fall_time is not None:
                break
            tick += 1

        if executed_ticks == 0:
            raise RuntimeError("MuJoCo viewer closed before the first simulation step")
        simulation_wall_duration = time.perf_counter() - simulation_started

        if viewer is not None and viewer.is_running():
            print("Simulation finished; close the MuJoCo window to continue.")
            while viewer.is_running():
                viewer.sync()
                time.sleep(0.05)
    finally:
        if viewer is not None:
            viewer.close()

    measured = np.asarray(measured_velocities)
    final_base_position = data.qpos[:3].copy()
    result = {
        "mode": "mujoco_simulation_only",
        "command_mode": "keyboard" if args.keyboard else "fixed",
        "policy": os.path.abspath(args.policy),
        "deploy": os.path.abspath(args.deploy),
        "xml": os.path.abspath(args.xml),
        "mujoco_version": mujoco.__version__,
        "command": None if args.keyboard else list(preset_command),
        "final_velocity_command": active_command.round(3).tolist(),
        "duration_s": round(executed_ticks * policy_period, 3),
        "simulation_wall_duration_s": round(simulation_wall_duration, 3),
        "effective_control_hz": round(executed_ticks / simulation_wall_duration, 1),
        "fall_time_s": fall_time,
        "mean_body_velocity_m_s": measured.mean(axis=0).round(3).tolist(),
        "base_position_start_m": initial_base_position.round(3).tolist(),
        "base_position_end_m": final_base_position.round(3).tolist(),
        "base_displacement_m": (final_base_position - initial_base_position).round(3).tolist(),
        "final_base_height_m": round(float(data.qpos[2]), 3),
        "observation_size": len(output.observation),
        "action_size": len(output.action),
    }
    output_path = os.path.abspath(args.output)
    output_directory = os.path.dirname(output_path)
    if output_directory:
        os.makedirs(output_directory, exist_ok=True)
    with open(output_path, "w", encoding="utf-8") as result_file:
        json.dump(result, result_file, indent=2)
    print(json.dumps(result, indent=2))
    print(f"Result saved to {output_path}")


def infer(observation, policy):
    with torch.no_grad():
        action_batch = policy(torch.tensor(observation, dtype=torch.float32)[None, :])
    if action_batch.ndim != 2 or action_batch.shape[0] != 1:
        raise ValueError(f"policy output must have shape (1, 23), got {tuple(action_batch.shape)}")
    return action_batch[0].tolist()


if __name__ == "__main__":
    main()

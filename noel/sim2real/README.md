# Noel – Sim-to-Real Controller

This folder contains a reusable blind-policy controller and a **MuJoCo-only**
test runner. It does not publish DDS messages or send commands to a physical G1.

## What it does

`g23_policy_controller.py` turns the current robot state into the policy's
390-value observation, keeps the five-step history, runs policy inference, and
converts the 23 actions into joint-position targets using `deploy.yaml`.

`mujoco_runner.py` connects that controller to the Unitree G1 MuJoCo model. It
starts from the configured pose, applies the configured PD gains, and limits
simulated joint torques. Command values are checked against the policy's
training ranges. The runner defaults to standing still.

## Run the focused controller tests

From the repository root:

```powershell
.\.venv\Scripts\python.exe -m unittest noel.sim2real.test_g23_policy_controller -v
```

These unit tests need only Python's standard library. The MuJoCo runner also
needs the packages used by the policy and simulation: `torch`, `numpy`,
`PyYAML`, and `mujoco`. Use the repository's `.venv` interpreter shown in the
commands below; it is ignored by Git and is not pushed with the project.

## Required files and why

Copy only the files needed by this test into this layout:

```text
noel/sim2real/assets/A11_glatt/
  policy.pt
  deploy.yaml
noel/sim2real/models/
  g1_23dof_rev_1_0.xml
  meshes/
    *.STL
```

- `policy.pt` is the exported TorchScript policy loaded by the runner.
- `deploy.yaml` supplies the matching observation scales/history, joint mapping,
  default pose, PD gains, and action scale. It must come from the same A11
  package as the policy.
- The XML describes the G1 model. It declares `meshdir="meshes"`, so the
  referenced STL files must remain in a sibling `meshes` directory. The XML
  alone is not enough.

On the cluster, the A11 files are in
`/bigwork/nhkbrc2a/isaac/claas/deploy/A11_glatt/`. Download `policy.pt` and
`deploy.yaml` from there. `policy.onnx`, `model_16995.pt`, `env.yaml`, and
`agent.yaml` are not required by this MuJoCo runner.

The local policy binary and model files are ignored by this folder's
`.gitignore`: they are test inputs, not source code to commit.

The model files are in
`/bigwork/nhkbrc2a/isaac/claas/ext/unitree_ros/robots/g1_description/`.
Download `g1_23dof_rev_1_0.xml` **and the complete `meshes` folder**, preserving
that folder name. If the cluster file browser cannot download a directory, make
a temporary archive in the cluster terminal:

```bash
cd /bigwork/nhkbrc2a/isaac/claas/ext/unitree_ros/robots/g1_description
tar -czf ~/g1_23dof_model.tar.gz g1_23dof_rev_1_0.xml meshes
```

Download `~/g1_23dof_model.tar.gz` from the cluster and extract it under
`noel/sim2real/models/`. This archive is just a transfer aid; it is not part
of the policy.

## Run a local MuJoCo test

After the files are in place and the repository's `.venv` has
`torch`, `numpy`, `PyYAML`, and `mujoco`, run from the repository root:

```powershell
.\.venv\Scripts\python.exe noel\sim2real\mujoco_runner.py `
  noel\sim2real\assets\A11_glatt\policy.pt `
  noel\sim2real\assets\A11_glatt\deploy.yaml `
  --xml noel\sim2real\models\g1_23dof_rev_1_0.xml `
  --output noel\sim2real\mujoco_result.json `
  --duration 5 `
  --vx 0 `
  --vy 0 `
  --wz 0
```

Start with the zero-velocity command. After it completes, inspect the printed
result and JSON file; only then test small commands such as `--vx 0.2`.

To make forward movement easier to see, the interactive viewer uses a fixed
camera at the initial pose by default. Try a short forward command first; the
viewer remains open at the final pose until you close its window:

```powershell
.\.venv\Scripts\python.exe noel\sim2real\mujoco_runner.py `
  noel\sim2real\assets\A11_glatt\policy.pt `
  noel\sim2real\assets\A11_glatt\deploy.yaml `
  --xml noel\sim2real\models\g1_23dof_rev_1_0.xml `
  --output noel\sim2real\mujoco_viewer_motion_result.json `
  --duration 8 --vx 0.2 --vy 0 --wz 0 --viewer
```

The result JSON includes the initial and final base positions and their
displacement, so movement can be checked even after the viewer closes. To keep
the robot centered instead, add `--viewer-camera tracking`. The viewer remains
simulation-only; close its window to let the script write the result JSON and
exit.

## Drive the policy in MuJoCo with the keyboard

The interactive mode uses the policy's velocity-command input; it does not
directly move joints. It begins with a 2-second zero-command stand phase,
then requires Enter in the MuJoCo window before accepting movement. It runs
until you close the viewer; an optional `--duration 60` adds a 60-second limit:

```powershell
.\.venv\Scripts\python.exe noel\sim2real\mujoco_runner.py `
  noel\sim2real\assets\A11_glatt\policy.pt `
  noel\sim2real\assets\A11_glatt\deploy.yaml `
  --xml noel\sim2real\models\g1_23dof_rev_1_0.xml `
  --keyboard --viewer
```

- `I` / `K`: forward / backward
- `J` / `L`: left / right
- `U` / `O`: turn left / right
- `X`: smoothly ramp all velocity commands to zero

Key commands are latched until changed; this viewer callback does not report key
release. `X` is a simulated soft stop, not an emergency stop; it leaves the
keyboard armed so you can resume with another direction key. MuJoCo uses
`Space` for its own play/pause command, so it is deliberately not a movement
key. Commands are bounded by the training ranges and ramped gradually. Close
the MuJoCo window to end the run. The result reports the effective control-loop
rate, which helps diagnose slow playback.

If playback looks choppy, try turning off the viewer's **Vertical Sync** toggle
and reducing the window size. The reported control-loop rate is not the same as
rendered FPS; the A11 policy targets 50 Hz.

## Next step toward the physical robot

The physical robot interface is not part of this folder. Unitree's SDK2 includes
G1 high-level locomotion commands and low-level examples that read the remote's
wireless data from `LowState`; which one applies depends on the control mode.
Once a custom low-level policy owns the motors, do not assume the stock remote
will still steer the robot or act as an emergency stop. Confirm the lab's exact
robot mode and remote-stop behavior with the lab supervisor/Unitree before any
hardware test.

Before hardware use, separately review the joint mapping and sensor frames,
start in a zero-velocity stand state, ramp commands from zero, add a command
watchdog and a reviewed stop sequence, and test with the lab's physical
emergency-stop procedure. A software stop must not be treated as a replacement
for the physical emergency stop; simply cutting torque can make a standing
robot fall.

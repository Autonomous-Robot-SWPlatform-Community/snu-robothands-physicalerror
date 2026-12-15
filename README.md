# Dual-Arm Robot Hand Skeleton Toolkit

This repository provides toolchains for physical-error detection on a dual-arm robot hand:

- `MakeSkel/`: generate and visualize the command-side skeleton from URDF and joint commands.
- `DetectJoints/`: extract the vision-side skeleton from images using YOLOv8.
- **Safety Envelope**: a Simplex-based runtime monitor that decides, frame by frame, when to hand control from the learned policy (ACT) to a safe controller, robust to the switching delay.

`MakeSkel` and `DetectJoints` are intended to be used together to compare the theoretical skeleton from control commands with the observed skeleton from camera images. The Safety Envelope acts on the joint state itself and guarantees a safe return when an error is detected.

## Folder Structure

```
.
├── MakeSkel/       # Skeleton generation & visualization from URDF + commands
├── DetectJoints/   # YOLOv8-based joint detection from images
└── SwitchGate/     # Fault switching relay + GPU job admission gate experiments (see SwitchGate/README.md)
```

## Requirements

Typical Python dependencies:

- Python 3.10+
- `numpy`, `matplotlib`
- `urchin` (URDF + FK)
- `opencv-python`, `ultralytics` (YOLOv8)

Example installation:

```
pip install numpy matplotlib urchin opencv-python ultralytics
```

## MakeSkel

`MakeSkel` loads the dual-arm URDF (e.g., `etri_dualarm_robot.urdf`), computes forward kinematics, and renders a 3D skeleton for debugging joint commands.

Main features:

- Joint and pose utilities (`JOINT_NAMES`, `DEFAULT_JOINT_VALUES`, `get_default_pose()`, `make_joint_cfg()`)
- Forward kinematics with `urchin.URDF` and `compute_link_positions(...)`
- Head camera position query via `get_head_link_position(...)`
- 3D skeleton visualization with:
  - line segments between links
  - joint points
  - interactive sliders for camera (`pitch`, `yaw`, `FOV`) and skeleton translation (`tx`, `ty`, `tz`)
- Motion utilities:
  - `animate_joint_motion(...)` for single-joint animation
  - `SkeletonSpamAnimator` for a grasp–move–release demo sequence

Example:

```python
from MakeSkel import load_robot, SkeletonSpamAnimator

robot = load_robot()
animator = SkeletonSpamAnimator(robot, fps=30, view_elev=180.0, view_azim=60.0, init_fov_deg=170.0)
animator.run_spam_sequence()
```

## DetectJoints

`DetectJoints` implements the vision-side pipeline to detect robot hand joints from images using YOLOv8.

Typical components:

- Image acquisition from simulation or real cameras (e.g., head / wrist cameras)
- Pre-processing (resize, format conversion, normalization) for YOLOv8
- YOLOv8 pose inference for robot-hand keypoints
- Utilities for:
  - overlaying detected skeletons on images
  - generating YOLOv8-style annotations for training data
  - matching detected keypoints to the same joint definition used in `MakeSkel`

This allows downstream modules to compare:

- the command-side skeleton from `MakeSkel`, and
- the vision-side skeleton from `DetectJoints`,

for monitoring, debugging, or physical-error detection experiments.

## Safety Envelope (Simplex-based safe switching)

The Safety Envelope monitors the right arm (joints 3–7, Kinova Gen3) while the ACT imitation-learning policy drives it in Isaac Sim. It switches to a safe controller (SC) before the arm can leave the safe region.

### Architecture

- **Advanced controller:** the ACT policy. Its commands pass through a relay node before reaching Isaac Sim.
- **Safe controller (SC):** a PD home-return law `u = Kx` (damping ratio 0.8 for J4, 1.0 for the other joints).
- **Two-layer trigger.** Control switches to the SC when either layer fires.
  - **SAFETY layer:** the union of SOS-certified 4th-order Lyapunov functions V_i. If V_i(x) ≤ 1 for some i, then while the SC returns the arm:
    - the arm and hand stay inside a 6th-order polynomial inner approximation (g ≥ 0) of the 1.05 m shoulder sphere,
    - V_i keeps decreasing, and
    - the SC acceleration stays within the Gen3 joint limits (5.2 rad/s² for J3–J4, 10 rad/s² for J5–J7; velocity 1.396 / 1.222 rad/s).
  - **PATH layer:** the nearest-pose distance to a bank of poses from normal runs (threshold 0.6 rad). It catches faults that drift away from the normal path while still physically safe.

### Delay-robust switching

Switching is not instantaneous: there is a delay R between reading the state and the SC command taking effect.

- During R, the state is pushed along all 32 sign combinations of the per-joint maximum acceleration (velocity clipped at the joint limit). The delay is tolerated if every pushed state lies inside the same certified V_i.
- For every frame, the largest tolerable delay `R_allow(x)` is computed and compared with `R̂ + R_res`:
  - `R̂`: a conservative bound on the system's own switching delay (33 ms)
  - `R_res`: extra waiting time caused by computing-resource contention
- This replaces the global-constant condition `V + L·R ≤ c` with the actual state-dependent change `max_c V_i(x_c(R)) − V_i(x)`. With a global L, the certified region vanished at 33 ms.

### Results (9 normal runs, acceleration cap applied offline)

- Growing the set from 14 to 24 V_i reduced the frames that cannot tolerate 33 ms from 146 to 18 (0.16%).
- With the same set, `R̂ = 20 ms` gives 0 failing frames.
- The PATH layer detected both fault runs. `R_allow` at the moment of detection was 137–148 ms.

### Main components

| File                                 | Description                                                                             |
| ------------------------------------ | --------------------------------------------------------------------------------------- |
| `se_rres.py`, `se_rres_params*.json` | `R_allow(x)`, `budget()`, `ok()` decision module (numpy only)                           |
| `se_sos_iter2.py`                    | SOS-based fitting of V_i                                                                |
| `se_acc_cap.py`                      | Applies the joint acceleration / velocity cap to a rollout log                          |
| `se_cmd_logger.py`                   | ROS 2 node that logs AI commands, relay commands and joint states during Isaac Sim runs |
| `se_cmdlog_eval_acc.py`              | Compares the corner-based decision with the actual future trajectory on capped logs     |

Example:

```python
from se_rres import RResBudget

rb = RResBudget('se_rres_params.json', R_hat=33.0)   # ms
rb.allow(q, qd)            # R_allow(x) [ms]
rb.ok(q, qd, R_res=10.0)   # True if R̂ + R_res is tolerated
```

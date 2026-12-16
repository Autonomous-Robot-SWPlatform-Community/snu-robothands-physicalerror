# Dual-Arm Robot Hand Skeleton Toolkit

This repository provides two complementary toolchains for a dual-arm robot hand:

* `MakeSkel/`: generate and visualize the **command-side skeleton** from URDF and joint commands.
* `DetectJoints/`: extract the **vision-side skeleton** from images using YOLOv8.

They are intended to be used together to compare the theoretical skeleton from control commands with the observed skeleton from camera images.

---

## Folder Structure

```text
.
├── MakeSkel/       # Skeleton generation & visualization from URDF + commands
├── DetectJoints/   # YOLOv8-based joint detection from images
└── SwitchGate/     # Fault switching relay + GPU job admission gate experiments (see SwitchGate/README.md)
```

---

## Requirements

Typical Python dependencies:

* Python 3.10+
* `numpy`, `matplotlib`
* `urchin` (URDF + FK)
* `opencv-python`, `ultralytics` (YOLOv8)

Example installation:

```bash
pip install numpy matplotlib urchin opencv-python ultralytics
```

---

## MakeSkel

`MakeSkel` loads the dual-arm URDF (e.g., `etri_dualarm_robot.urdf`), computes forward kinematics, and renders a 3D skeleton for debugging joint commands.

Main features:

* Joint and pose utilities (`JOINT_NAMES`, `DEFAULT_JOINT_VALUES`, `get_default_pose()`, `make_joint_cfg()`)
* Forward kinematics with `urchin.URDF` and `compute_link_positions(...)`
* Head camera position query via `get_head_link_position(...)`
* 3D skeleton visualization with:

  * line segments between links
  * joint points
  * interactive sliders for camera (`pitch`, `yaw`, `FOV`) and skeleton translation (`tx`, `ty`, `tz`)
* Motion utilities:

  * `animate_joint_motion(...)` for single-joint animation
  * `SkeletonSpamAnimator` for a grasp–move–release demo sequence

Example:

```python
from MakeSkel import load_robot, SkeletonSpamAnimator

robot = load_robot()
animator = SkeletonSpamAnimator(robot, fps=30, view_elev=180.0, view_azim=60.0, init_fov_deg=170.0)
animator.run_spam_sequence()
```

---

## DetectJoints

`DetectJoints` implements the vision-side pipeline to detect robot hand joints from images using YOLOv8.

Typical components:

* Image acquisition from simulation or real cameras (e.g., head / wrist cameras)
* Pre-processing (resize, format conversion, normalization) for YOLOv8
* YOLOv8 pose inference for robot-hand keypoints
* Utilities for:

  * overlaying detected skeletons on images
  * generating YOLOv8-style annotations for training data
  * matching detected keypoints to the same joint definition used in `MakeSkel`

This allows downstream modules to compare:

* the command-side skeleton from `MakeSkel`, and
* the vision-side skeleton from `DetectJoints`,

for monitoring, debugging, or physical-error detection experiments.

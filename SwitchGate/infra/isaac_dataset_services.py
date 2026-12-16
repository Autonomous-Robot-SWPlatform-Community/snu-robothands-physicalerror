"""ROS2 service node to run inside Isaac Sim (Script Editor -> Run). Exposes four
services used during ACT/YOLO data collection:
  - randomize_cans (SetBool): place the 4 cans at constrained-random reachable
    positions (min-separation + tray and robot-base keep-outs); data=False just
    reports current positions without moving anything.
  - evaluate_cans (Trigger): classify each can as standing_in_tray / fell_in_tray /
    not_in_tray (from world pose + uprightness) for per-trial success scoring.
  - reset_sim (Trigger): stop then play the timeline to settle physics.
  - sim_ready (Trigger): success=True once no stop/play sequence is pending and
    physics is actually stepping (optional — the collector can poll this).
Poses are authored while the timeline is stopped so PhysX re-initializes the bodies
at the new positions.

v16 (20260925): fix intermittent "sim frozen after reset" —
  * reset_sim and randomize_cans used two INDEPENDENT stop→play state machines
    with FIXED frame counts. They could interleave (stop issued right after the
    other's play) and a play issued too soon after stop could leave the timeline
    "playing" while PhysX no longer steps (joint_states stamp frozen, robot
    ignores /joint_command; manual Stop→Play fixed it).
  * Now: ONE sequencer (requests are queued, never interleaved), waits until the
    timeline REALLY reports stopped, and after play CONFIRMS that physics steps
    are happening — retries stop→play automatically if not.
  * Watchdog: while idle and playing, if PhysX takes no step for WATCHDOG_FRAMES
    app frames, it performs the stop→play you used to press by hand.
"""
# =============================================================================
# isaac_dataset_services.py  —  RUN THIS INSIDE ISAAC SIM (Script Editor → Run)
# =============================================================================
# Complete, self-contained service node for ACT/YOLO data collection. It reuses
# the EXACT can-move logic from the team's working randomize_cans_location.py
# (op-aware set_translate + fixed reachable zones with colour shuffle) and wraps
# it in the ROS2 services the collector calls:
#
#   • randomize_cans  (std_srvs/SetBool)
#       data=True  → shuffle cans into the 4 zones (with small jitter) & report
#       data=False → don't move anything, just report current positions
#       response.message = JSON: {"randomized": bool, "cans": {name:[x,y,z], ...}}
#
#   • reset_sim  (std_srvs/Trigger)  → timeline stop→play (settle physics)
#   • sim_ready  (std_srvs/Trigger)  → is the sim idle and physics stepping?
#
# Why the earlier attempt failed: these cans are transformed by an xformOp:transform
# MATRIX, which XformCommonAPI.SetTranslate does not touch. The set_translate()
# below edits whichever op the prim actually uses (translate op OR matrix op), so
# the move sticks — exactly like the working manual randomizer.
# =============================================================================

import json
import math
import random

import omni.usd
import omni.timeline
import omni.kit.app
import omni.physx
from pxr import Usd, UsdGeom, Gf

import rclpy
from rclpy.node import Node
from std_srvs.srv import SetBool, Trigger

VERSION = "v17"  # bump each edit so we can tell which copy answers a service call

# ── CONFIG — from the team's working randomize_cans_location.py ───────────────
CAN_PATHS = [
    "/World/objects/coke_can_01",    # red
    "/World/objects/coke_can_02",    # red
    "/World/objects/sprite_can_01",  # green
    "/World/objects/sprite_can_02",  # green
]

# Fuller randomization: each can is placed anywhere in a REACHABLE BOX, subject
# to min-separation, a tray keep-out, and a robot-base keep-out (so cans never
# spawn under the arms — note 3). Tune the box to your table/reach if needed.
CAN_Z        = 0.85421          # world Z (table top + can half-height); kept fixed

# ── 20260911: switched from a shared random box to a per-can FIXED ZONE ──────
# Each can now jitters only within its own small zone (colour + near/far fixed),
# instead of being placed anywhere in a shared box. Old shared-box settings kept
# below (commented) for reference / easy revert.
# X_RANGE      = (0.30, 0.48)
# Y_RANGE      = (-0.23, 0.23)
# MIN_SEP      = 0.16             # LOWERED 20260910 (was 0.20)

CAN_ZONES = {
    "/World/objects/sprite_can_01": {"x": (0.29, 0.30), "y": ( 0.23, 0.238)},  # green, near
    "/World/objects/sprite_can_02": {"x": (0.48, 0.49), "y": ( 0.23, 0.238)},  # green, far
    "/World/objects/coke_can_01":   {"x": (0.29, 0.30), "y": (-0.238, -0.23)}, # red,   near
    "/World/objects/coke_can_02":   {"x": (0.48, 0.49), "y": (-0.238, -0.23)}, # red,   far
}

BASE_KEEPOUT = 0.28             # min XY distance from robot base (origin) → no under-arm spawns

#X_RANGE      = (0.30, 0.48)     
#Y_RANGE      = (-0.23, 0.23)    
# Min gap between can CENTRES. Initial layout's tightest pair was 0.247 m, but the
# tray blocks the centre so 4 cans rarely fit that far apart at random (~34%). 0.20
# reliably fits (100%) and still gives full gripper clearance. Raise toward 0.247
# only if you accept occasional retries / a more structured layout.
#MIN_SEP      = 0.16             # LOWERED 20260910 (was 0.20) — verified placement OK; monitor for grasp-approach clearance issues
#BASE_KEEPOUT = 0.28             # min XY distance from robot base (origin) → no under-arm spawns
# Tray modelled as a RECTANGLE (measured live: center (0.5188,-0.0003),
# half-extents (0.1467,0.1281)). Cans are rejected inside the footprint + margin,
# so they spawn in front of / beside the tray, never on the rim.
TRAY_XY      = (0.5188, 0.0)    # tray centre (world XY, measured)
TRAY_HALF    = (0.1467, 0.1281) # tray half-extents (x, y), measured
# Clear BORDER around the tray: a can centre must be at least this far from the
# tray RECTANGLE (uniform, all sides — front, back, left, right). Calibrated from
# two observed cans — an outer can 0.081 m from the tray tipped/was hit (too
# close); an inner can 0.092 m away grasped safely — so 0.09 rejects the bad case
# and keeps the good one. Raise it for a wider border, lower it to pack tighter.
TRAY_BORDER  = 0.10
MAX_TRIES    = 300              # per-can sampling attempts within one layout
LAYOUT_TRIES = 400              # whole-layout retries (strictly enforce MIN_SEP)
# ── Trial-success evaluation (evaluate_cans service) ─────────────────────────
TRAY_TOL     = 0.04             # XY tolerance for counting a can as "in the tray"
# A can is STANDING while its own +Z axis is within this angle of world up. Measured
# from the prim's world transform, NOT from its bounding box: the AABB of a tilted
# cylinder fattens fast (h=0.123, d=0.066 gives ratio 1.86 upright but only 1.24 at
# 25°), so a bbox test flags a can merely leaning on a tray wall as fallen. A can
# resting on its side is 90°; a lean under 45° is still standing in the tray.
TILT_MAX_DEG = 45.0
# The height axis is identified as the longest axis of the can's LOCAL box; it must
# beat the next-longest by this factor for the pick to be trustworthy (real ratio
# is 0.123/0.066 = 1.86, so this has plenty of margin).
AXIS_MIN_RATIO = 1.15
# Independent cross-check: fraction of the can's true height still spanned by the
# world AABB. Upright = 1.00, on its side = 0.54; 0.80 sits between them (~35° tilt).
HEIGHT_FRAC_MIN = 0.80
STAND_RATIO  = 1.30             # fallback bbox ratio, used only if the xform is degenerate

# ── v16: stop→play sequencer / watchdog timing (in app update frames) ─────────
STOP_TIMEOUT_FRAMES  = 120   # re-issue stop if the timeline hasn't stopped by then
SETTLE_FRAMES        = 10    # frames to stay stopped (poses authored at frame 2)
PLAY_CONFIRM_FRAMES  = 60    # physics must take steps within this many frames after play
PLAY_CONFIRM_STEPS   = 3     # ...at least this many PhysX steps = "really running"
MAX_PLAY_RETRIES     = 3     # stop→play retries before giving up (logged loudly)
WATCHDOG_FRAMES      = 90    # idle + "playing" + no PhysX step for this long → auto heal
# ─────────────────────────────────────────────────────────────────────────────


def _stage():
    return omni.usd.get_context().get_stage()


def _find_op(xf, optype):
    for op in xf.GetOrderedXformOps():
        if op.GetOpType() == optype:
            return op
    return None


def get_translate(prim):
    """Extract position via translate op / transform matrix / fallback."""
    xf = UsdGeom.Xformable(prim)
    t_op = _find_op(xf, UsdGeom.XformOp.TypeTranslate)
    if t_op and t_op.Get() is not None:
        return Gf.Vec3d(t_op.Get())
    m_op = _find_op(xf, UsdGeom.XformOp.TypeTransform)
    if m_op and m_op.Get() is not None:
        return Gf.Matrix4d(m_op.Get()).ExtractTranslation()
    return xf.GetLocalTransformation().ExtractTranslation()


def set_translate(prim, x, y, z):
    """Replace only the translation, preserving the prim's existing op
    type/precision (and any rotation/scale). Works whether the prim uses a
    translate op or a transform matrix — the reason the move now sticks."""
    xf = UsdGeom.Xformable(prim)
    t_op = _find_op(xf, UsdGeom.XformOp.TypeTranslate)
    if t_op:
        if t_op.GetPrecision() == UsdGeom.XformOp.PrecisionFloat:
            t_op.Set(Gf.Vec3f(x, y, z))
        else:
            t_op.Set(Gf.Vec3d(x, y, z))
        return
    m_op = _find_op(xf, UsdGeom.XformOp.TypeTransform)
    if m_op:
        m = Gf.Matrix4d(m_op.Get())
        m.SetTranslateOnly(Gf.Vec3d(x, y, z))   # keep rotation/scale
        m_op.Set(m)
        return
    xf.AddTranslateOp().Set(Gf.Vec3d(x, y, z))   # only if no op exists


def _name(path):
    return path.rsplit("/", 1)[-1]


def _dist_to_tray(x, y):
    """Distance from (x, y) to the tray rectangle (0 if inside)."""
    dx = max(TRAY_XY[0] - TRAY_HALF[0] - x, 0.0, x - (TRAY_XY[0] + TRAY_HALF[0]))
    dy = max(TRAY_XY[1] - TRAY_HALF[1] - y, 0.0, y - (TRAY_XY[1] + TRAY_HALF[1]))
    return (dx * dx + dy * dy) ** 0.5


def _placement_ok(x, y, placed):
    """Reject spots under the arms or inside the tray border. (Min-separation
    between cans is no longer checked here — CAN_ZONES are sized so that
    cross-zone separation is always safely above the old MIN_SEP by design.)"""
    if (x * x + y * y) ** 0.5 < BASE_KEEPOUT:                       # under the arms
        return False
    if _dist_to_tray(x, y) < TRAY_BORDER:                           # inside the tray border
        return False
    return True


def _try_layout():
    """Attempt one full 4-can layout. Each can now samples only within its own
    fixed CAN_ZONES box (colour + near/far fixed), not a shared box. Returns
    {path: (x,y)} or None if any can couldn't be placed."""
    placed = {}
    for path in CAN_PATHS:
        zone = CAN_ZONES[path]
        for _ in range(MAX_TRIES):
            tx = random.uniform(*zone["x"])
            ty = random.uniform(*zone["y"])
            if _placement_ok(tx, ty, list(placed.values())):
                placed[path] = (tx, ty)
                break
        else:
            return None
    return placed


def plan_positions(seed=None):
    """Place all cans at random reachable spots within their fixed zone, that
    also satisfy tray & base keep-outs. Retries the whole layout if any can's
    zone sampling fails. Returns {path:[x,y,z]} WITHOUT moving them."""
    if seed is not None:
        random.seed(seed)
    layout = None
    for _ in range(LAYOUT_TRIES):
        layout = _try_layout()
        if layout is not None:
            break
    if layout is None:
        raise RuntimeError(
            f"could not place {len(CAN_PATHS)} cans in their zones "
            f"in {LAYOUT_TRIES} tries — check CAN_ZONES for overlap with tray/base keep-outs")
    return {path: [float(x), float(y), float(CAN_Z)]
            for path, (x, y) in layout.items()}


def apply_positions(path_to_xyz, log=None):
    """Set each can's translate op (op-aware) and read back to confirm."""
    stage = _stage()
    for path, (x, y, z) in path_to_xyz.items():
        prim = stage.GetPrimAtPath(path)
        before = get_translate(prim)
        set_translate(prim, x, y, z)
        after = get_translate(prim)
        if log:
            log(f"  {_name(path)}: USD ({before[0]:.3f},{before[1]:.3f}) "
                f"-> ({after[0]:.3f},{after[1]:.3f})  target ({x:.3f},{y:.3f})")


def read_positions():
    """Current world positions {name:[x,y,z]} (no movement)."""
    stage = _stage()
    out = {}
    for path in CAN_PATHS:
        t = get_translate(stage.GetPrimAtPath(path))
        out[_name(path)] = [float(t[0]), float(t[1]), float(t[2])]
    return out


def _tilt_deg(bbox):
    """Angle (deg) between the can's HEIGHT axis and world up, from the ORIENTED
    bounding box (local range + to-world matrix).

    Deliberately does NOT assume which local axis is the can's height. These
    assets carry a baked-in rotation: the height axis is local +Y, NOT +Z
    (measured live — an upright can returns up_axis=1, and assuming +Z scored
    every standing can as 90° tilted / "fell over"). Instead the longest axis of
    the local range IS the cylinder's height (0.123 vs 0.066 — a 1.86 ratio,
    never ambiguous), and that axis is measured against world up. Any baked
    asset rotation cancels out, because the axis is identified in the same frame
    the matrix then corrects for — so this keeps working if the assets change.

    Returns (tilt_deg, up_axis_index, local_size) — tilt None if undecidable."""
    try:
        rng = bbox.GetRange()
        if rng.IsEmpty():
            return None, None, None
        sz = rng.GetSize()
        s = [float(sz[0]), float(sz[1]), float(sz[2])]
        order = sorted(range(3), key=lambda i: s[i], reverse=True)
        lo, mid = order[0], order[1]
        if s[mid] <= 1e-9 or s[lo] / s[mid] < AXIS_MIN_RATIO:
            return None, None, s          # too cube-like to name a height axis
        v = Gf.Vec3d(0, 0, 0)
        v[lo] = 1.0
        w = bbox.GetMatrix().TransformDir(v)   # height axis → world (direction only)
        n = w.GetLength()
        if n < 1e-9:
            return None, lo, s
        # abs(): a can flipped end-for-end is still standing, so tilt is 0-90.
        c = max(-1.0, min(1.0, abs(w[2]) / n))
        return math.degrees(math.acos(c)), lo, s
    except Exception:  # noqa: BLE001
        return None, None, None


def evaluate_cans():
    """Classify each can's outcome:
      standing_in_tray  → XY inside the tray footprint AND upright (success)
      fell_in_tray      → XY inside the tray footprint BUT tipped over
      not_in_tray       → XY outside the tray (never placed / fell off)
    Position comes from the world bounding box; uprightness from the can's own
    +Z axis (see TILT_MAX_DEG — the bbox is only a fallback, it cannot tell a
    leaning can from a fallen one).
    Returns {name: {pos, extent, tilt_deg, in_tray, standing, status}}."""
    cache = UsdGeom.BBoxCache(Usd.TimeCode.Default(),
                              [UsdGeom.Tokens.default_, UsdGeom.Tokens.render])
    stage = _stage()
    out = {}
    for path in CAN_PATHS:
        prim = stage.GetPrimAtPath(path)
        bbox = cache.ComputeWorldBound(prim)        # ORIENTED box: range + matrix
        rng = bbox.ComputeAlignedRange()            # world AABB, for position only
        mn, mx = rng.GetMin(), rng.GetMax()
        cx, cy, cz = (mn[0] + mx[0]) / 2, (mn[1] + mx[1]) / 2, (mn[2] + mx[2]) / 2
        dx, dy, dz = mx[0] - mn[0], mx[1] - mn[1], mx[2] - mn[2]
        in_tray = (abs(cx - TRAY_XY[0]) < TRAY_HALF[0] + TRAY_TOL and
                   abs(cy - TRAY_XY[1]) < TRAY_HALF[1] + TRAY_TOL)
        tilt, up_axis, local_size = _tilt_deg(bbox)
        if tilt is None:
            standing = dz > STAND_RATIO * max(dx, dy)   # fallback
        else:
            standing = tilt < TILT_MAX_DEG
        if in_tray and standing:
            status = "standing_in_tray"
        elif in_tray:
            status = "fell_in_tray"
        else:
            status = "not_in_tray"
        # Independent cross-check, immune to the axis question that fooled two
        # earlier attempts: how much of the can's true height survives in the
        # world AABB. Upright ≈ 1.00, flat on its side ≈ 0.54 (0.066/0.123).
        # If this disagrees with the tilt verdict, the report says so rather
        # than silently picking one.
        h_true = max(local_size) if local_size else None
        h_frac = (dz / h_true) if (h_true and h_true > 1e-9) else None
        disagree = (h_frac is not None and tilt is not None
                    and standing != (h_frac > HEIGHT_FRAC_MIN))
        out[_name(path)] = {
            "pos": [float(cx), float(cy), float(cz)],
            "extent": [float(dx), float(dy), float(dz)],
            "tilt_deg": (None if tilt is None else round(float(tilt), 1)),
            "up_axis": up_axis,          # 0=X 1=Y 2=Z — which local axis is the height
            "height_frac": (None if h_frac is None else round(float(h_frac), 3)),
            "methods_disagree": bool(disagree),
            "in_tray": bool(in_tray), "standing": bool(standing), "status": status,
        }
    return out


class IsaacServices(Node):
    def __init__(self):
        super().__init__("isaac_sim_services")
        self.create_service(SetBool, "randomize_cans", self.on_randomize)
        self.create_service(Trigger, "reset_sim", self.on_reset)
        self.create_service(Trigger, "evaluate_cans", self.on_evaluate)
        self.create_service(Trigger, "sim_ready", self.on_ready)

        # ── v16: single stop→play sequencer ──
        # Jobs are {"positions": {path:[x,y,z]} or None, "why": str}. Only ONE job
        # runs at a time, so reset_sim and randomize_cans can never interleave.
        self._jobs = []
        self._job = None
        self._phase = "idle"        # idle | stopping | settle | confirm
        self._wait = 0              # frames spent in current phase
        self._retries = 0
        self._steps_at_play = 0

        # PhysX step counter: the ground truth for "is physics really running".
        self._phys_steps = 0
        self._last_seen_steps = 0
        self._stall_frames = 0
        self._physx_sub = omni.physx.get_physx_interface().subscribe_physics_step_events(
            self._on_physics_step)

        self.get_logger().info(
            "services 'randomize_cans', 'evaluate_cans', 'reset_sim', 'sim_ready' ready")

    # ── PhysX ────────────────────────────────────────────────────────────────
    def _on_physics_step(self, dt):
        self._phys_steps += 1

    def shutdown(self):
        try:
            self._physx_sub.unsubscribe()
        except Exception:  # noqa: BLE001
            pass
        self._physx_sub = None

    # ── services ─────────────────────────────────────────────────────────────
    def _enqueue(self, positions, why):
        if positions is None and self._jobs and self._jobs[-1]["positions"] is None:
            return  # a plain reset is already queued; don't stack duplicates
        self._jobs.append({"positions": positions, "why": why})

    def on_randomize(self, request, response):
        print(f"[isaac_services {VERSION}] randomize_cans called (data={request.data})")
        try:
            if request.data:
                planned = plan_positions()           # coords only; moved by tick()
                self._enqueue(planned, "randomize_cans")
                cans = {_name(p): xyz for p, xyz in planned.items()}
            else:
                cans = read_positions()
            response.success = True
            response.message = json.dumps(
                {"version": VERSION, "randomized": bool(request.data), "cans": cans})
        except Exception as e:  # noqa: BLE001
            response.success = False
            response.message = str(e)
        return response

    def on_reset(self, request, response):
        try:
            self._enqueue(None, "reset_sim")
            response.success = True
            response.message = "stop→play queued"
        except Exception as e:  # noqa: BLE001
            response.success = False
            response.message = str(e)
        return response

    def on_ready(self, request, response):
        tl = omni.timeline.get_timeline_interface()
        busy = self._phase != "idle" or bool(self._jobs)
        ready = (not busy) and tl.is_playing() and self._stall_frames < 5
        response.success = bool(ready)
        response.message = json.dumps({
            "version": VERSION, "ready": bool(ready), "phase": self._phase,
            "queued": len(self._jobs), "playing": bool(tl.is_playing()),
            "stall_frames": self._stall_frames})
        return response

    def on_evaluate(self, request, response):
        # Report each can's outcome (standing_in_tray / fell_in_tray / not_in_tray)
        # and whether ALL 4 are standing in the tray (trial success).
        try:
            cans = evaluate_cans()
            n_ok = sum(1 for c in cans.values() if c["status"] == "standing_in_tray")
            response.success = True
            response.message = json.dumps(
                {"version": VERSION, "success": n_ok == len(cans),
                 "n_standing_in_tray": n_ok, "cans": cans})
        except Exception as e:  # noqa: BLE001
            response.success = False
            response.message = str(e)
        return response

    # ── per-frame sequencer ──────────────────────────────────────────────────
    def tick(self):
        tl = omni.timeline.get_timeline_interface()

        if self._phase == "idle":
            if self._jobs:
                self._job = self._jobs.pop(0)
                self._retries = 0
                self._begin_stop(tl)
                return
            self._watchdog(tl)
            return

        self._wait += 1

        if self._phase == "stopping":
            if tl.is_stopped():
                self._phase, self._wait = "settle", 0
            elif self._wait >= STOP_TIMEOUT_FRAMES:
                print(f"[isaac_services {VERSION}] stop not applied after "
                      f"{STOP_TIMEOUT_FRAMES} frames — re-issuing stop")
                tl.stop()
                self._wait = 0

        elif self._phase == "settle":
            if self._wait == 2 and self._job["positions"]:
                apply_positions(self._job["positions"], log=print)
            if self._wait >= SETTLE_FRAMES:
                tl.play()
                self._steps_at_play = self._phys_steps
                self._phase, self._wait = "confirm", 0

        elif self._phase == "confirm":
            stepped = self._phys_steps - self._steps_at_play
            if tl.is_playing() and stepped >= PLAY_CONFIRM_STEPS:
                print(f"[isaac_services {VERSION}] {self._job['why']}: PLAY confirmed "
                      f"(physics stepping, retries={self._retries})")
                self._finish()
            elif self._wait >= PLAY_CONFIRM_FRAMES:
                self._retries += 1
                if self._retries <= MAX_PLAY_RETRIES:
                    print(f"[isaac_services {VERSION}] {self._job['why']}: physics NOT "
                          f"stepping after play — retry stop→play ({self._retries}/"
                          f"{MAX_PLAY_RETRIES})")
                    self._begin_stop(tl)
                else:
                    print(f"[isaac_services {VERSION}] !!! {self._job['why']}: physics "
                          f"still not stepping after {MAX_PLAY_RETRIES} retries — giving up; "
                          f"watchdog will keep trying")
                    self._finish()

    def _begin_stop(self, tl):
        tl.stop()
        self._phase, self._wait = "stopping", 0

    def _finish(self):
        self._job = None
        self._phase, self._wait = "idle", 0
        self._last_seen_steps = self._phys_steps
        self._stall_frames = 0

    def _watchdog(self, tl):
        # Only while the timeline claims to be playing: a deliberate GUI pause /
        # stop is left alone.
        if not tl.is_playing():
            self._stall_frames = 0
            self._last_seen_steps = self._phys_steps
            return
        if self._phys_steps != self._last_seen_steps:
            self._last_seen_steps = self._phys_steps
            self._stall_frames = 0
            return
        self._stall_frames += 1
        if self._stall_frames >= WATCHDOG_FRAMES:
            print(f"[isaac_services {VERSION}] WATCHDOG: timeline playing but no PhysX "
                  f"step for {WATCHDOG_FRAMES} frames — auto stop→play")
            self._stall_frames = 0
            self._enqueue(None, "watchdog")


# ── Clean up a previous run in the same Isaac session, then start ─────────────
try:
    _update_sub.unsubscribe()
except NameError:
    pass
try:
    if hasattr(_node, "shutdown"):
        _node.shutdown()
    _node.destroy_node()
except NameError:
    pass

if not rclpy.ok():
    rclpy.init()
_node = IsaacServices()
_app = omni.kit.app.get_app()


def _on_update(e):
    rclpy.spin_once(_node, timeout_sec=0.0)   # serve ROS requests each frame
    _node.tick()                              # single stop→(set)→play sequencer + watchdog


_update_sub = _app.get_update_event_stream().create_subscription_to_pop(
    _on_update, name="isaac_services_spin")

print(f"[isaac_services {VERSION}] live — 'randomize_cans', 'evaluate_cans', "
      f"'reset_sim' and 'sim_ready' available")
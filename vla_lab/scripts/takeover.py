"""Takeover demonstrations (team 07, experiment F; plan addendum DEF, section 7).

A trained policy drives the robot from the reset. At a trigger the scripted oracle takes over from
the state the policy has reached and finishes the task. Only the oracle's part is recorded, so the
demonstration starts in a state the policy really visits and its actions are the oracle's commands.

Kinds of takeover (per target object):
  approach : the hand is on its way down to the object, gripper open, within NEAR_APPROACH of the
             grasp point horizontally and no more than h above it; h is drawn per seed from H_RANGE.
             The oracle goes on from there to the object, grasps it and finishes.
  miss     : the policy closed the gripper at the object and raised the hand by RISE_HAND, and the
             object did not come up (less than LIFTED). The oracle opens the gripper, rises, approaches
             again, grasps and finishes.
  held     : same moment, and the object did come up. The policy then carries on for a delay drawn per
             seed from HELD_DELAY, so that the takeover starts somewhere in the policy's own carry;
             then the oracle carries and places the object. If the object leaves the closed hand
             during that delay (moves more than LOST relative to it), the takeover is a "miss"
             instead (re-grasp after a drop). If the policy opens the gripper itself during the
             delay, nothing is taken over and the trigger waits for its next grasp attempt.
"miss"/"held" are decided when the hand has risen, not a fixed time after closing: the oracle (and so
the policy) keeps the gripper closed for 1.2 s before it lifts, so after one second nothing has risen
yet whether the grasp holds or not (plan revision 1, change 2; numbers in diagnosis/decide_improve.py).

This module has the triggers and the oracle plans after a takeover; collect_oracle.py runs them
(--takeover-policy). The plans reuse the oracle's own sub-motions, so what is demonstrated after the
takeover is the course oracle's behaviour.
"""
import numpy as np

import oracle as O
from oracle import UP
from sim_env import FPS

TASKS = ("T2", "T3", "T7", "T10")
TARGETS = {"T2": [("left", "bowl")], "T3": [("left", "ketchup")], "T7": [("left", "bowl")],
           "T10": [("left", "alphabet_soup"), ("right", "tomato_sauce")]}
KINDS = ("approach", "miss", "held")
SEED = 20261202                 # h is drawn from default_rng([layout seed, task number, SEED])
H_RANGE = (0.04, 0.12)          # m above the grasp height at which an approach takeover fires
NEAR_APPROACH = 0.15            # m, horizontal hand-to-grasp-point distance for the approach trigger
NEAR_CLOSE = 0.10               # m, same, for "the policy closed the gripper at the object"
CLOSE_BELOW = 0.08              # m above the grasp height: a close higher up is not a grasp attempt
RISE_HAND = 0.05                # m the hand has risen since closing -> decide miss / held
LIFTED = 0.03                   # m the object has risen since the close -> held
DECIDE_TIMEOUT = 4 * FPS        # steps after the close without a hand rise -> the rollout is dropped
HELD_DELAY = (0.0, 2.0)         # s after the lift at which a "held" takeover happens (drawn per seed)
LOST = 0.05                     # m the object has moved relative to the hand since the lift -> dropped
T7_MIN_OPEN = 0.17              # m of drawer opening below which the oracle pulls the drawer again
T7_FULL_PULL = 0.225            # m, the oracle's own pull of the T7 drawer


class _EnvOnly:
    """The oracle's geometry helpers take an Oracle; before one exists they only need its env."""
    def __init__(self, env):
        self.env = env


def grasp_point(env, task, obj):
    """TCP position at which the oracle closes the gripper on `obj` (same formulas as oracle.py)."""
    c = env.object_center(obj)
    if task in ("T2", "T7"):   # pinch of the near rim: plan_T2 (depth 0.003), plan_T7 (0.02)
        rim = O.size_of(_EnvOnly(env), "bowl")[0] / 2 - 0.006
        return np.array([c[0] - rim, c[1], c[3] - (0.003 if task == "T2" else 0.02)])
    return np.array([c[0], c[1], c[3] - 0.03])   # top-down pinch: T3 ketchup, T10 cans


def in_basket(env, name):
    """Same test as the failure analysis (diagnosis/causes_any.py)."""
    b, c = env.object_center("basket"), env.object_center(name)
    return bool(np.hypot(c[0] - b[0], c[1] - b[1]) < 0.10 and c[2] > 0.72)


def target_for(task, seed):
    """(side, object) the takeover of this seed is about; T10 alternates between its two cans."""
    t = TARGETS[task]
    return t[(int(seed) // 2) % len(t)]


class Trigger:
    """Watches the policy's rollout. check() is called once per step after env.fk(q), before the
    policy acts, and returns None (go on), a kind in KINDS (take over now) or "undecided" (drop)."""

    def __init__(self, env, task, side, obj, want, seed):
        self.env, self.task, self.side, self.obj, self.want = env, task, side, obj, want
        rng = np.random.default_rng([int(seed), int(task[1:]), SEED])
        self.h = float(rng.uniform(*H_RANGE))
        self.delay = int(round(float(rng.uniform(*HELD_DELAY)) * FPS))   # steps between the lift and a "held" takeover
        self.close_step = self.z_obj = self.z_tcp = self.held_step = self.rel = None
        self.dropped = False

    def ready(self):
        """The policy has reached the part of the task that handles this object."""
        if self.task == "T7":
            return self.env.drawer_travel("Drawer001") >= 0.05
        return True

    def check(self, step):
        env, side = self.env, self.side
        if not self.ready():
            return None
        g = grasp_point(env, self.task, self.obj)
        p = env.tcp(side)[0]
        dxy, dz = float(np.linalg.norm(p[:2] - g[:2])), float(p[2] - g[2])
        if self.want == "approach":
            return "approach" if env.grip_open[side] and dxy < NEAR_APPROACH and dz <= self.h else None
        if self.close_step is None:
            if not env.grip_open[side] and dxy < NEAR_CLOSE and dz < CLOSE_BELOW:
                self.close_step, self.z_obj, self.z_tcp = step, float(env.object_center(self.obj)[2]), float(p[2])
            return None
        if env.grip_open[side]:          # the policy let go again by itself: wait for its next attempt
            self.close_step = self.held_step = None
            return None
        c = env.object_center(self.obj)[:3]
        if self.held_step is not None:   # lifted: wait for the drawn moment, watch for a drop
            if np.linalg.norm((c - p) - self.rel) > LOST:
                self.dropped = True
                return "miss"
            return "held" if step - self.held_step >= self.delay else None
        if p[2] - self.z_tcp >= RISE_HAND:
            if c[2] - self.z_obj <= LIFTED:
                return "miss"
            self.held_step, self.rel = step, c - p
            return "held" if self.delay == 0 else None
        return "undecided" if step - self.close_step >= DECIDE_TIMEOUT else None

    def info(self):
        return {"trigger_height_m": round(self.h, 4), "close_step": self.close_step, "lift_step": self.held_step,
                "held_delay_steps": self.delay, "dropped_after_lift": self.dropped}


def feasible(env, task, obj, kind):
    """(ok, reason): states the oracle cannot finish from are dropped before recording."""
    if task == "T7" and kind == "held" and env.drawer_travel("Drawer001") < T7_MIN_OPEN:
        return False, "drawer_short_held"   # the bowl is in the hand, the drawer cannot be pulled further
    return True, None


# ---------------------------------------------------------------------- oracle plans after a takeover
def _hover(o, side, g):
    """First waypoint height above the grasp point for a hand that is already part of the way down."""
    return float(np.clip(o.desired[side][0][2] - g[2], 0.03, 0.10))


def _open_and_rise(o, side, rise=0.10):
    """After a missed grasp: let go and move straight up before approaching again."""
    yield from o.grip(side, False, 0.8, stage="recover:open")
    p = o.desired[side][0]
    yield from o.move(side, p + rise * UP, None, speed=0.08, settle=0.3, stage="recover:up")


def _park(o, side):
    """Bring an arm the policy left away from READY back to it (it would be in the other arm's way)."""
    p, home = o.desired[side][0], o.env.home_pose[side][0]
    if np.linalg.norm(p - home) < 0.08:
        return
    if p[2] < home[2] + 0.05:
        yield from o.move(side, np.r_[p[:2], home[2] + 0.05], None, speed=0.10, settle=0.3, stage="park:up")
    yield from o.joint_home(side, stage="park")


def plan_T2(o, side, obj, kind):
    plate, bowl = o.env.object_center("plate"), o.env.object_center("bowl")
    rest = np.array([plate[0], plate[1], plate[3] + (bowl[3] - bowl[2])])
    if kind == "held":
        yield from O.place_held(o, side, "bowl", rest, o.desired[side][1], 0.10, 0.01)
    else:
        if kind == "miss":
            yield from _open_and_rise(o, side)
        rim = O.size_of(o, "bowl")[0] / 2 - 0.006
        hover = _hover(o, side, grasp_point(o.env, "T2", "bowl")) if kind == "approach" else None
        yield from O.pinch_rim_plan(o, side, "bowl", rest, rim=rim, depth=0.003, hover=hover)
    yield from o.home(side)


def plan_T3(o, side, obj, kind):
    basket = o.env.object_center("basket")
    lift_to = basket[3] + O.size_of(o, obj)[2] + 0.06
    if kind == "held":
        R = o.desired[side][1]
        p = o.desired[side][0]
        if p[2] < lift_to - 0.005:
            yield from o.move(side, np.array([p[0], p[1], lift_to]), R, speed=0.08, stage="lift")
    else:
        if kind == "miss":
            yield from _open_and_rise(o, side)
        _, Rk = o.env.object_pose(o.env.success_key(obj))
        narrow = Rk[:, 1] if O.size_of(o, obj)[1] < O.size_of(o, obj)[0] else Rk[:, 0]
        R = O.vertical_mount_clear(o, side, np.r_[narrow[:2], 0.0], o.env.object_center(obj), basket,
                                   O.size_of(o, "basket")[:2].max() / 2 + 0.01)
        hover = _hover(o, side, grasp_point(o.env, "T3", obj)) if kind == "approach" else None
        yield from O.grasp_top(o, side, obj, R, depth=0.03, lift_to=lift_to, hover=hover)
    yield from O.basket_drop(o, side, obj, basket, R)
    yield from o.home(side)


def plan_T10(o, side, obj, kind):
    cans = [("left", "alphabet_soup", 0.035), ("right", "tomato_sauce", -0.035)]
    order = [c for c in cans if c[1] == obj] + [c for c in cans if c[1] != obj]
    other = "right" if side == "left" else "left"
    if o.env.grip_open[other]:
        yield from _park(o, other)
    for i, (s, name, dy) in enumerate(order):
        if i > 0 and in_basket(o.env, name):
            continue                           # the policy (or the oracle) already put this can in
        k = kind if i == 0 else "fresh"
        basket = o.env.object_center("basket")  # re-read: the first can may have moved the basket
        lift_to = basket[3] + O.size_of(o, name)[2] + 0.06
        if k == "held":
            R = o.desired[s][1]
            p = o.desired[s][0]
            if p[2] < lift_to - 0.005:
                yield from o.move(s, np.array([p[0], p[1], lift_to]), R, speed=0.08, stage=f"{name}:lift")
        else:
            if k == "miss":
                yield from _open_and_rise(o, s)
            R = O.vertical(o, s, [1.0, 0.0, 0.0])
            hover = _hover(o, s, grasp_point(o.env, "T10", name)) if k == "approach" else None
            yield from O.grasp_top(o, s, name, R, depth=0.03, lift_to=lift_to, stage_prefix=f"{name}:", hover=hover)
        yield from O.basket_drop(o, s, name, basket, R, dy=dy, stage_prefix=f"{name}:")
        yield from O.vertical_retreat(o, s, R, stage=f"{name}:retreat")


def plan_T7(o, side, obj, kind):
    travel = o.env.drawer_travel("Drawer001")
    if kind == "held":
        R = o.desired[side][1]
    else:
        if kind == "miss":
            yield from _open_and_rise(o, side)
        short = travel < T7_MIN_OPEN
        if short:   # the policy left the drawer too far in: pull the rest of the way first
            p = o.desired[side][0]
            yield from o.move(side, np.r_[p[:2], 1.15], None, stage="drawer:up")
            yield from O.pull_drawer(o, side, "Drawer001", pull=T7_FULL_PULL - travel, beta=40, gamma=60, stage_prefix="drawer:")
            p = o.desired[side][0]
            yield from o.move(side, np.r_[p[:2], 1.15], stage="drawer:up")
        _, R = O.tilt_frame(o, side, 30, -15, 0)
        g = grasp_point(o.env, "T7", "bowl")
        if kind == "approach" and not short:
            yield from o.move(side, g + min(_hover(o, side, g), 0.06) * UP, R, stage="bowl:approach")
        else:
            yield from o.move(side, np.r_[g[:2], 1.15], R, stage="bowl:approach")
            yield from o.move(side, g + 0.06 * UP, R, stage="bowl:approach")
        yield from o.move(side, g, R, speed=0.06, tol=0.005, settle=1.5, stage="bowl:pregrasp")
        yield from o.grip(side, True, 1.2, stage="bowl:grasp")
    bowl = o.env.object_center("bowl")
    p = o.desired[side][0]
    yield from o.move(side, np.r_[p[:2], 1.15], R, speed=0.08, stage="bowl:lift")
    r = O.size_of(o, "bowl")[0] / 2
    x = o.env.handle_point("Drawer001")[0] + o.env.drawer_travel("Drawer001") + 0.045 - r - 0.007
    inside = o.env.drawer_inside("Drawer001")
    rest = np.array([x, inside[1], inside[2] + (bowl[3] - bowl[2])])
    yield from O.place_held(o, side, "bowl", rest, R, clearance=0.13, place_dz=0.015, stage_prefix="bowl:")
    yield from o.move(side, O.T7_CLEAR, stage="retreat")


PLANS = {"T2": plan_T2, "T3": plan_T3, "T7": plan_T7, "T10": plan_T10}


def takeover_oracle(env, task, side, obj, kind):
    """An Oracle that resumes from the current state: its commanded poses start at the joint targets
    the policy last sent (Oracle.__init__ reads env.target), its plan is the takeover plan."""
    o = O.Oracle(env)
    o.plan = PLANS[task](o, side, obj, kind)
    o.stage = "takeover:" + kind
    return o

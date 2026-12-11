"""Collect successful oracle demonstrations for one task, headless, in the keyboard raw format.

Attempt k uses layout seed (--seed-start + k). Only the first try of each seed is recorded; a seed
whose attempt fails is skipped (its failure is logged, nothing is saved). Raw episodes go to
<output>_raw/episode-<id>/ exactly like collect_keyboard.sh, so export_dataset.sh and --validate
work unchanged. Attempt log: <output>_raw/oracle_attempts.jsonl; summary: oracle_summary.json.

A successful attempt is still rejected (failure stage "self_contact") if any two robot links touched
during it, from the PhysX contact report (sim_env.TaskEnv.self_contact). The two fingers of one
gripper meeting each other when the gripper closes is allowed.

Takeover demonstrations (--takeover-policy, team 07 experiment F; see takeover.py): a trained policy
drives from the reset exactly as in eval_smolvla.py; at a trigger the oracle takes over from that state
and finishes. Only the oracle's part is recorded (frames from the takeover on, actions = the oracle's
commands). A rollout without a usable takeover saves nothing and is logged with its reason
(no_trigger, close_undecided, policy_succeeded, quota_full:<kind>, drawer_short_held).
"""
import argparse
import json
import os
import sys
import time
import traceback
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import project_paths as paths
from fetch_assets import USD_FILES, missing_assets

TASKS = [f"T{i}" for i in range(1, 11)]
# Maximum recorded length of one attempt (s). About 1.5x the slowest oracle demonstration seen.
MAX_SECONDS = {"T1": 30, "T2": 30, "T3": 35, "T4": 30, "T5": 40, "T6": 30, "T7": 60, "T8": 30, "T9": 50, "T10": 65}

p = argparse.ArgumentParser(description=__doc__)
p.add_argument("--task", choices=TASKS, required=True)
p.add_argument("--num-demos", type=int, default=50, help="successful demonstrations to save")
p.add_argument("--seed-start", type=int, default=0, help="layout seed of the first attempt")
p.add_argument("--max-attempts", type=int, help="stop at this many attempts in the output folder, earlier runs included (default: 3 x --num-demos)")
p.add_argument("--output", type=Path, help="LeRobot output folder (default: $RBY1_DATASETS_ROOT/vla_lab/<task>/oracle)")
p.add_argument("--joint-speed", type=float, default=0.8, help="arm joint slew limit rad/s (collector default 0.8)")
p.add_argument("--approach-offset", type=float, default=0.0,
               help="(experiment) lead the executed hand off sideways by up to this many metres on the way to an object grasp; "
                    "the recorded action stays the oracle's unperturbed command. 0 = off (the course default)")
p.add_argument("--t4-pull", type=float, help="(experiment, T4) metres the hand pulls the drawer handle back (default 0.14)")
p.add_argument("--t9-push", type=float, help="(experiment G, T9) metres past the closed position of the last drawer push (default 0.012)")
p.add_argument("--t3-close", type=float,
               help="(experiment N, T3) fixed angle (deg, robot frame: 0 = +x, 90 = +y) of the hand's closing axis; "
                    "default: the closing axis follows the bottle's narrow axis")
p.add_argument("--takeover-policy", type=Path,
               help="(experiment F) pretrained_model folder: this policy drives from the reset and the oracle takes over "
                    "(tasks T2 T3 T7 T10). Replaces --num-demos by the sum of --takeover-quota")
p.add_argument("--takeover-n-action-steps", type=int, default=10, help="re-planning interval of the driving policy (default 10)")
p.add_argument("--takeover-quota", default="approach=20,miss=20,held=10", help="demonstrations to save per takeover kind")
p.add_argument("--takeover-fill", action="store_true",
               help="when a kind cannot be filled (see --max-attempts), let 'approach' take the remaining places")
p.add_argument("--takeover-debug", type=Path, help="folder: head-camera frames 10 steps before and at each takeover")
p.add_argument("--video", type=Path, help="front-camera mp4 of the first saved demonstration")
p.add_argument("--video-all", type=Path, help="(debug) folder: front-camera mp4 of every attempt")
p.add_argument("--video-camera", choices=["front", "head", "grid"], default="front", help="camera for --video/--video-all (grid: front + head + wrists)")
p.add_argument("--dry-run", action="store_true", help="(debug) do not save raw episodes")
a = p.parse_args()
if a.t4_pull is not None and a.task != "T4":
    p.error("--t4-pull applies to T4 only")
if a.t9_push is not None and a.task != "T9":
    p.error("--t9-push applies to T9 only")
if a.t3_close is not None and a.task != "T3":
    p.error("--t3-close applies to T3 only")
TAKEOVER_TASKS = ("T2", "T3", "T7", "T10")
quota = None
if a.takeover_policy is not None:
    if a.task not in TAKEOVER_TASKS:
        p.error(f"--takeover-policy applies to {' '.join(TAKEOVER_TASKS)} only")
    if a.approach_offset > 0:
        p.error("--takeover-policy and --approach-offset are separate experiments")
    if a.t3_close is not None:
        p.error("--takeover-policy and --t3-close are separate experiments (the takeover oracle keeps the aligned grasp)")
    quota = {k: int(v) for k, v in (kv.split("=") for kv in a.takeover_quota.split(","))}
    if set(quota) != {"approach", "miss", "held"}:
        p.error("--takeover-quota needs approach=..,miss=..,held=..")
    a.num_demos = sum(quota.values())
    a.max_attempts = a.max_attempts or 300
    a.takeover_policy = a.takeover_policy.expanduser().resolve()
a.max_attempts = a.max_attempts or 3 * a.num_demos
output = (a.output or paths.DATASETS / "vla_lab" / a.task / "oracle").expanduser().resolve()
rawroot = output.with_name(output.name + "_raw")
paths.prepare_assets()
# Without these files the simulator still starts: objects fall through a missing floor, or the reset fails.
missing = missing_assets(paths.LIGHTWHEEL_CACHE)
if missing:
    sys.exit(f"Lightwheel USD {len(missing)}/{len(USD_FILES)}개 없음: {', '.join(missing)}\n"
             f"위치: {paths.LIGHTWHEEL_CACHE}\n./vla_lab/fetch_assets.sh 를 실행하십시오 (매뉴얼 추가 설치 (5)).")

import pinocchio  # noqa: F401  (import before Isaac Sim, as in the collector)
from isaacsim import SimulationApp

app = SimulationApp({"headless": True, "width": 1440, "height": 900, "renderer": "RayTracedLighting"})
import numpy as np
from keyboard_recorder import EpisodeRecorder
import sim_env
import oracle as oracle_module
from oracle import Oracle
from video import Mp4Writer

if a.t4_pull is not None:
    oracle_module.T4_PULL = a.t4_pull
if a.t9_push is not None:
    oracle_module.T9_PUSH = a.t9_push
if a.t3_close is not None:
    oracle_module.T3_CLOSE = a.t3_close

video_on = bool(a.video or a.video_all)
env = sim_env.TaskEnv(app, a.task, joint_speed=a.joint_speed, front_video_size=(1280, 720) if video_on else None)
rawroot.mkdir(parents=True, exist_ok=True)
import fcntl
lock = (rawroot / ".collection.lock").open("w")
try:
    fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
except BlockingIOError:
    p.error(f"Another collector is using {rawroot}")
log_path = rawroot / "oracle_attempts.jsonl"
previous = [json.loads(l) for l in log_path.read_text().splitlines()] if log_path.exists() else []
if previous and any(r["task"] != a.task for r in previous):
    p.error(f"{rawroot} holds attempts of another task")
for ep in rawroot.glob("episode-*/episode.json"):
    if json.loads(ep.read_text())["task"] != a.task:
        p.error(f"{rawroot} holds episodes of another task")
oracle_info = {"script": "vla_lab/scripts/oracle.py", "joint_speed": a.joint_speed, "recovery": "none (first try only)"}
if a.approach_offset > 0:  # keys only added when the option is used: default metadata stays as in the course
    oracle_info["approach_offset"] = {
        "max_m": a.approach_offset, "fade_band_above_grasp_m": list(oracle_module.OFFSET_BAND), "rng": f"default_rng([seed, task number, {oracle_module.OFFSET_SEED}])",
        "recorded_action": "the oracle's command without the offset (the executed command includes it)"}
if a.t4_pull is not None:
    oracle_info["t4_pull_m"] = a.t4_pull
if a.t9_push is not None:
    oracle_info["t9_push_m"] = a.t9_push
if a.t3_close is not None:
    oracle_info["t3_close_deg"] = a.t3_close
policy = None
if quota is not None:
    # The driving policy, loaded and stepped exactly as in eval_smolvla.py.
    from collections import Counter, deque
    import torch
    from lerobot.policies.factory import make_pre_post_processors
    from lerobot.policies.smolvla.modeling_smolvla import SmolVLAPolicy
    import rby1_format as R
    import fovea
    import takeover
    policy = SmolVLAPolicy.from_pretrained(str(a.takeover_policy))
    policy.to("cuda").eval()
    policy.config.n_action_steps = a.takeover_n_action_steps
    pre, post = make_pre_post_processors(policy.config, pretrained_path=str(a.takeover_policy),
                                         preprocessor_overrides={"device_processor": {"device": "cuda"}})
    arm_idx, _ = R._idx(env.names)
    instruction = env.meta["Language Instruction"]
    horizon = int(json.loads((paths.ROOT / "vla_lab/eval_horizons.json").read_text())[a.task])
    fovea_cfg = fovea.load(a.takeover_policy) if (a.takeover_policy / fovea.FILE).exists() else None
    fovea_window = fovea.window_for(fovea_cfg, a.task) if fovea_cfg is not None else None
    oracle_info["takeover"] = {
        "policy": str(a.takeover_policy), "n_action_steps": a.takeover_n_action_steps, "quota": quota,
        "targets": takeover.TARGETS[a.task], "trigger_height_range_m": list(takeover.H_RANGE),
        "rng": f"default_rng([seed, task number, {takeover.SEED}])",
        "recorded": "frames from the takeover on; actions are the oracle's commands; the policy's part is not recorded"}
    print(f"TAKEOVER policy {a.takeover_policy} (n_action_steps {a.takeover_n_action_steps}), quota {quota}, horizon {horizon}", flush=True)
metadata = env.recorder_metadata(extra={"oracle": oracle_info})
rec = EpisodeRecorder(rawroot, metadata)
saved = sum(1 for r in previous if r["saved"])
saved_kind = {k: sum(1 for r in previous if r["saved"] and r.get("takeover", {}).get("kind") == k) for k in ("approach", "miss", "held")}
seed = (previous[-1]["seed"] + 1) if previous else a.seed_start
attempts = len(previous)
if previous:
    print(f"Resuming: {attempts} attempts, {saved} saved, next seed {seed}", flush=True)
max_frames = int(MAX_SECONDS[a.task] * sim_env.FPS)
t_start = time.monotonic()
first_video_done = a.video is None


def view_image(images=None):
    if a.video_camera == "front":
        return env.front_image()
    if images is None:
        images, _ = env.capture()
    if a.video_camera == "head":
        return images["first_person"]
    from PIL import Image
    front = Image.fromarray(env.front_image()).resize((640, 360))
    canvas = Image.new("RGB", (640 + 240 + 240, 480 + 360))
    canvas.paste(Image.fromarray(images["first_person"]), (0, 0))
    canvas.paste(Image.fromarray(images["left_hand"]).resize((240, 320)), (640, 0))
    canvas.paste(Image.fromarray(images["right_hand"]).resize((240, 320)), (880, 0))
    canvas.paste(front, (0, 480))
    return np.asarray(canvas)


FINGER_PAIRS = {("ee_finger_l1", "ee_finger_l2"), ("ee_finger_r1", "ee_finger_r2")}
self_contacts = {}  # (link, link) -> [frames, max impulse N*s, first frame], current attempt
scene_contacts = {}  # (non-finger link, scene prim) -> same; diagnostics only


def want_kind(seed, attempts_left):
    """What this rollout waits for: an approach takeover, or the policy's own grasp attempt ("close",
    which ends as miss or held). Alternates by seed while both are still needed."""
    need_a = saved_kind["approach"] < quota["approach"]
    need_c = saved_kind["miss"] < quota["miss"] or saved_kind["held"] < quota["held"]
    if a.takeover_fill and not need_a and 2 * (a.num_demos - saved) >= attempts_left:
        return "approach"   # too few attempts left to wait for misses: fill with approach takeovers
    if need_a and need_c:
        return "approach" if seed % 2 == 0 else "close"
    return "approach" if need_a else "close"


def policy_phase(seed, want, side, obj, writer):
    """Reset and let the policy drive until the trigger. Returns (kind or None, reason, steps, info)."""
    env.reset(seed)
    policy.reset()
    torch.manual_seed(seed)
    trig = takeover.Trigger(env, a.task, side, obj, want, seed)
    recent = deque(maxlen=11)
    for step in range(1, horizon + 1):
        env.success.update()
        if env.success.success_original:
            return None, "policy_succeeded", step, trig.info()
        images, _ = env.capture()
        q = env.get_q()
        env.fk(q)
        recent.append(images["first_person"])
        kind = trig.check(step)
        if kind == "undecided":
            return None, "close_undecided", step, trig.info()
        if kind is not None:
            info = trig.info() | {"takeover_time_s": round(env.time, 4), "last_policy_target": env.target.round(5).tolist(),
                                  "grasp_point": takeover.grasp_point(env, a.task, obj).round(4).tolist(),
                                  "tcp": env.tcp(side)[0].round(4).tolist(), "object": env.object_center(obj)[:3].round(4).tolist()}
            if a.takeover_debug is not None:
                from PIL import Image
                a.takeover_debug.mkdir(parents=True, exist_ok=True)
                Image.fromarray(recent[0]).save(a.takeover_debug / f"{a.task}_seed{seed}_{kind}_before{len(recent) - 1}.png")
                Image.fromarray(recent[-1]).save(a.takeover_debug / f"{a.task}_seed{seed}_{kind}_at.png")
            return kind, None, step, info
        batch = {"observation.state": torch.from_numpy(R.state16(q[None], env.names)).float(), "task": [instruction]}
        for cam, key in R.CAMERA_KEYS.items():
            batch[f"observation.images.{key}"] = (torch.from_numpy(np.ascontiguousarray(images[cam])).permute(2, 0, 1).float() / 255.0)[None]
        if fovea_window is not None:
            batch[f"observation.images.{fovea.KEY}"] = (torch.from_numpy(fovea.fovea_image(images["first_person"], fovea_window)).permute(2, 0, 1).float() / 255.0)[None]
        with torch.inference_mode():
            act = post(policy.select_action(pre(batch)))
        act = act.float().cpu().numpy().reshape(-1)
        env.target[arm_idx] = act[:14]
        env.grip_open["right"], env.grip_open["left"] = bool(act[14] > 0.5), bool(act[15] > 0.5)
        env.finger_step()
        if writer is not None:
            writer.frame(view_image(images), f"{a.task} seed {seed} | policy step {step} | waiting for {want}")
        env.apply(env.target.copy())
    return None, "no_trigger", horizon, trig.info()


class NoTakeover:
    """Stands in for the oracle in the attempt log when a rollout ended without a recording."""
    def __init__(self, reason):
        self.stage, self.log, self.offsets_drawn = reason, [], []


def run_takeover(seed, record, writer, attempts_left):
    want = want_kind(seed, attempts_left)
    side, obj = takeover.target_for(a.task, seed)
    kind, reason, steps, info = policy_phase(seed, want, side, obj, writer)
    tk = {"want": want, "side": side, "object_name": obj, "kind": kind, "policy_steps": steps} | info
    if kind is not None and saved_kind[kind] >= quota[kind] and not (a.takeover_fill and kind == "approach"):
        reason = f"quota_full:{kind}"
    if kind is not None and reason is None:
        ok, reason = takeover.feasible(env, a.task, obj, kind)
    if reason is not None:
        self_contacts.clear()
        scene_contacts.clear()
        return False, 0, NoTakeover(reason), tk
    ok, frames, oracle = run_attempt(seed, record, writer, resume=takeover.takeover_oracle(env, a.task, side, obj, kind))
    return ok, frames, oracle, tk


def run_attempt(seed, record, writer, resume=None):
    if resume is None:
        env.reset(seed)
        oracle = Oracle(env, approach_offset=a.approach_offset)
    else:
        # Takeover: the policy already drove from the reset; the oracle resumes from this state.
        # success.reset() is the collector's "start recording" (latch counters only), so that the
        # recorded success journal replays to the same result.
        oracle = resume
        env.success.reset()
    label_target = None  # joint-target track of the recorded command (--approach-offset only)
    self_contacts.clear()
    scene_contacts.clear()
    if record:
        rec.start(env.initial_state())
    frames = 0
    while True:
        env.success.update()
        q = env.get_q()
        ee = env.fk(q)
        goals = oracle.step()
        if a.approach_offset > 0:
            # Recorded action: what the oracle commands from this state WITHOUT the offset (one IK step at
            # the measured q, as always), slew-limited along its own joint-target track so that it moves
            # like the command of an unperturbed run. Executed action: the same with the offset.
            # Without an active offset the two tracks coincide and the recorded action is the executed one.
            executed_target = env.target.copy()
            env.target = executed_target.copy() if label_target is None else label_target
            label = env.action(q, goals)
            label_target = env.target.copy()
            env.target = executed_target
            act = env.action(q, oracle.executed(goals))
        else:
            act = label = env.action(q, goals)
        if record:
            images, camera_times = env.capture()
            rec.append({
                "success_original": np.array([env.success.success_original], dtype=np.int64),
                "observation.state": q.astype(np.float32),
                "observation.velocity": np.asarray(env.robot.get_joint_velocities(), dtype=np.float32),
                "action": label.astype(np.float32),
                "observation.ee_pose": ee,
                "teleop.command": oracle.command_vector(),
                "observation.sim_time": np.array([env.time], dtype=np.float64),
                "observation.camera_time": camera_times,
            }, images, env.success.snapshot())
        frames += 1
        done = env.success.success_original and frames >= 2
        if writer is not None:
            writer.frame(view_image(images if record else None), f"{a.task} seed {seed} | t={env.time:5.1f}s | {oracle.stage}"
                         + (" | success_original" if done else ""))
        env.apply(act)
        for pair, imp in env.self_contact.items():
            if pair not in FINGER_PAIRS:
                c = self_contacts.setdefault(pair, [0, 0.0, frames])
                c[0] += 1
                c[1] = max(c[1], imp)
        for pair, imp in env.scene_contact.items():
            c = scene_contacts.setdefault(pair, [0, 0.0, frames])
            c[0] += 1
            c[1] = max(c[1], imp)
        if done and self_contacts:
            oracle.stage = "self_contact"
            return False, frames, oracle
        if done and not env.success.raw_predicate:
            # success_original latches ~3.5 s after the predicate first holds, even if the task was
            # undone meanwhile (e.g. the object slid off again). Keep only demonstrations whose final
            # state still satisfies the predicate.
            oracle.stage = "latched_then_undone"
            return False, frames, oracle
        if done or frames >= max_frames:
            return done, frames, oracle


def diagnostics():
    """End-of-attempt ground truth for the log: fixture joints, object centres, TCPs (robot frame)."""
    q = env.get_q()
    env.fk(q)
    out = {"tcp": {s: env.tcp(s)[0].round(3).tolist() for s in ["left", "right"]},
           "joints": {k: {n: round(float(v), 4) for n, v in env.fixture_joints(k).items()} for k in env.success.arts}}
    objects = {}
    for o in env.meta["objects"]:
        try:
            objects[o["name"]] = env.object_center(o["name"])[:3].round(3).tolist()
        except Exception:
            pass
    out["objects"] = objects
    out["predicate_parts"] = predicate_parts()
    return out


def predicate_parts():
    """Individual terms of the task's success_original predicate at the current state (for the log)."""
    from vendor import original_predicates as op
    s = env.success
    s.refresh()
    ctx, e = s.context, s.env
    b = lambda t: bool(t.item())
    try:
        if a.task == "T7":
            obj = ctx.objects["akita_black_bowl"]
            d = s.scene.rigid_objects["akita_black_bowl"].data
            pts = obj.get_bbox_points(trans=d.body_com_pos_w[0, 0].numpy(), rot=d.body_com_quat_w[0, 0].numpy()[[1, 2, 3, 0]])
            margins = {}
            for k, (p0, px, py, pz) in ctx.drawer.regions.items():
                m = []
                for q in (px, py, pz):
                    u = q[0] - p0[0]
                    lu = np.linalg.norm(u)
                    proj = pts @ u / lu
                    m.append(round(float(min(proj.min() - (p0[0] @ u / lu - 0.2), (q[0] @ u / lu + 0.2) - proj.max())), 3))
                margins[k] = m
            return {"drawer_open": b(ctx.drawer.is_open(e, [ctx.top_drawer_joint_name], th=0.3)), "region_margins": margins,
                    "inside": b(op.obj_inside_of(e, "akita_black_bowl", "storage_furniture")),
                    "gripper_far": b(op.gripper_obj_far(e, "akita_black_bowl"))}
        if a.task == "T9":
            return {"inside": b(op.obj_inside_of(e, "akita_black_bowl", ctx.drawer)),
                    "gripper_far": b(op.gripper_obj_far(e, "akita_black_bowl")),
                    "closed": b(ctx.drawer.is_closed(e, [ctx.bottom_drawer_joint_name]))}
        return {"predicate": b(ctx._check_success(e))}
    except Exception as ex:  # diagnostics only
        return {"error": repr(ex)}


crashed = False
try:
    while saved < a.num_demos and attempts < a.max_attempts:
        writer = None
        if a.video_all:
            writer = Mp4Writer(a.video_all / f"{a.task}_seed{seed}.mp4", sim_env.FPS)
        elif not first_video_done:
            writer = Mp4Writer(a.video.with_suffix(".tmp.mp4"), sim_env.FPS)
        t0 = time.monotonic()
        tk = None
        if quota is not None:
            ok, frames, oracle, tk = run_takeover(seed, not a.dry_run, writer, a.max_attempts - attempts)
        else:
            ok, frames, oracle = run_attempt(seed, not a.dry_run, writer)
        raw = None
        if ok and not a.dry_run:
            raw = rec.save(success_original=True)
        elif not a.dry_run and not isinstance(oracle, NoTakeover):   # nothing was recorded without a takeover
            rec.discard()
        if writer is not None:
            writer.close()
            if not a.video_all:
                if ok:
                    writer.path.replace(a.video)
                    first_video_done = True
                    print(f"VIDEO {a.video}", flush=True)
                else:
                    writer.path.unlink()
        attempts += 1
        saved += bool(ok)
        entry = {"task": a.task, "seed": seed, "saved": bool(ok), "frames": frames, "seconds": round(frames / sim_env.FPS, 2),
                 "failure_stage": None if ok else oracle.stage, "raw": raw.name if raw else None,
                 "wall_s": round(time.monotonic() - t0, 1), "final_state": diagnostics(),
                 "self_contacts": {f"{p[0]}|{p[1]}": {"frames": c[0], "max_impulse": round(c[1], 5), "first_frame": c[2]}
                                   for p, c in self_contacts.items()},
                 "scene_contacts": {f"{p[0]}|{p[1]}": {"frames": c[0], "max_impulse": round(c[1], 5), "first_frame": c[2]}
                                    for p, c in scene_contacts.items()},
                 "moves": oracle.log}
        if a.approach_offset > 0:
            entry["approach_offsets"] = oracle.offsets_drawn
        if tk is not None:
            entry["takeover"] = tk
            if ok:
                saved_kind[tk["kind"]] += 1
        with log_path.open("a") as f:
            f.write(json.dumps(entry) + "\n")
        print(f"[{a.task}] attempt {attempts} seed {seed}: {'SAVED' if ok else 'FAILED at ' + oracle.stage} "
              + (f"[takeover {tk['kind'] or tk['want']} after {tk['policy_steps']} policy steps] " if tk is not None else "")
              + f"({frames} frames, {entry['wall_s']} s) | saved {saved}/{a.num_demos}"
              + (f" {saved_kind}" if tk is not None else "")
              + (f" | self contact {sorted(entry['self_contacts'])}" if self_contacts else ""), flush=True)
        seed += 1
except Exception:
    traceback.print_exc()
    crashed = True
finally:
    rec.close()
    rows = [json.loads(l) for l in log_path.read_text().splitlines()] if log_path.exists() else []
    fails = {}
    for r in rows:
        if not r["saved"]:
            fails[r["failure_stage"]] = fails.get(r["failure_stage"], 0) + 1
    ok_rows = [r for r in rows if r["saved"]]
    summary = {"task": a.task, "attempts": len(rows), "saved": len(ok_rows),
               "oracle_success_rate": round(len(ok_rows) / max(len(rows), 1), 4),
               "seeds": [rows[0]["seed"], rows[-1]["seed"]] if rows else None,
               "failures_by_stage": fails,
               "mean_seconds_saved": round(float(np.mean([r["seconds"] for r in ok_rows])), 2) if ok_rows else None,
               "wall_minutes_this_run": round((time.monotonic() - t_start) / 60, 1),
               "output": str(output), "raw": str(rawroot)}
    if quota is not None:
        summary["takeover_saved"] = {k: sum(1 for r in ok_rows if r.get("takeover", {}).get("kind") == k) for k in quota}
        summary["takeover_dropped"] = {}
        for r in rows:
            if not r["saved"] and r["frames"] == 0:
                summary["takeover_dropped"][r["failure_stage"]] = summary["takeover_dropped"].get(r["failure_stage"], 0) + 1
    (rawroot / "oracle_summary.json").write_text(json.dumps(summary, indent=2))
    print("SUMMARY", json.dumps(summary), flush=True)
    if crashed:  # app.close() ends the process with exit code 0
        sys.stderr.flush()
        os._exit(1)
    app.close()

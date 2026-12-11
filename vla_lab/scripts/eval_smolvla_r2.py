"""Evaluate a SmolVLA checkpoint on one RB-Y1 task in Isaac Sim (headless), in the oracle's environment.

  ./vla_lab/eval_smolvla_r2.sh --policy-path <RUN_FOLDER>/checkpoints/last/pretrained_model --output <EVAL_DIR> --noise zero

Same scene, cameras, 15 fps control and success_original as collection. Each episode starts from a
fixed layout seed (vla_lab/eval_seeds/Txx.json) and ends at success_original or at the task horizon
(vla_lab/eval_horizons.json: 2 x the longest oracle demonstration). The policy sees the three camera
images, the 16-D RB-Y1 state and the task's language instruction, exactly like the training data, and
its 16-D action is applied as in the collector: arm joint targets directly, gripper 0/1 as the
open/close command of the slew-limited fingers.

Fovea input (team 07, experiment E): when the model folder holds fovea_windows.json, the policy was
trained with a fourth image, a fixed window of the front camera image (scripts/fovea.py). The same
function then cuts that image here, from the front image of this step. The three cameras are
unchanged. A model folder without the file is evaluated exactly as before.

Object readout (team 07, round 2, experiment H): when the model folder holds object_readout.npz, the policy
was trained with four more state numbers, the position of the task's object(s) read from the start frame of
the front camera (scripts/object_readout.py). They are computed here once per episode, from the first front
image, with the same function as for the training data, and appended to the 16-D state.

Evaluation options (round 2, experiment I): eval_options.json in the model folder, {"noise": "zero"}, starts
the flow sampling of every action chunk from zero instead of seeded Gaussian noise; --noise overrides it.
A model folder with neither file is evaluated exactly as before.
"""
import argparse
import json
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import project_paths as paths

TASKS = [f"T{i}" for i in range(1, 11)]
p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
p.add_argument("--policy-path", type=Path, required=True, help="<RUN_FOLDER>/checkpoints/<step|last>/pretrained_model")
p.add_argument("--task", choices=TASKS, required=True)
p.add_argument("--output", type=Path, required=True, help="evaluation folder (one subfolder per task)")
p.add_argument("--episodes", type=int, default=50, help="first N seeds of the task's seed list")
p.add_argument("--seeds-dir", type=Path, default=paths.ROOT / "vla_lab/eval_seeds")
p.add_argument("--horizons", type=Path, default=paths.ROOT / "vla_lab/eval_horizons.json")
p.add_argument("--device", default="cuda")
p.add_argument("--no-video", action="store_true", help="do not keep one success and one failure video")
p.add_argument("--n-action-steps", type=int, help="execute this many actions of each 50-step chunk before re-planning (default: checkpoint config)")
p.add_argument("--noise", choices=["seeded", "zero"],
               help="start of the flow sampling: seeded Gaussian noise or zeros (default: eval_options.json of the model folder, else seeded)")
a = p.parse_args()

seeds = json.loads((a.seeds_dir / f"{a.task}.json").read_text())["seeds"][: a.episodes]
horizon = int(json.loads(a.horizons.read_text())[a.task])
out = (a.output.expanduser().resolve() / a.task)
out.mkdir(parents=True, exist_ok=True)
paths.prepare_assets()

import pinocchio  # noqa: F401  (import before Isaac Sim, as in the collector)
from isaacsim import SimulationApp

app = SimulationApp({"headless": True, "width": 1440, "height": 900, "renderer": "RayTracedLighting"})
import numpy as np
import torch
from lerobot.policies.factory import make_pre_post_processors
from lerobot.policies.smolvla.modeling_smolvla import SmolVLAPolicy
import rby1_format as R
import fovea
import object_readout
import sim_env
from video import Mp4Writer

env = sim_env.TaskEnv(app, a.task, front_video_size=None if a.no_video else (960, 540))
instruction = env.meta["Language Instruction"]
arm_idx, _ = R._idx(env.names)
t_load = time.monotonic()
policy = SmolVLAPolicy.from_pretrained(str(a.policy_path))
policy.to(a.device).eval()
if a.n_action_steps:
    policy.config.n_action_steps = a.n_action_steps
pre, post = make_pre_post_processors(policy.config, pretrained_path=str(a.policy_path),
                                     preprocessor_overrides={"device_processor": {"device": a.device}})
# Fourth image only for a model trained with it (the windows file travels in the model folder).
fovea_cfg = fovea.load(a.policy_path) if (a.policy_path / fovea.FILE).exists() else None
fovea_window = fovea.window_for(fovea_cfg, a.task) if fovea_cfg is not None else None
n_images = sum(1 for k in policy.config.input_features if k.startswith("observation.images."))
if n_images != len(R.CAMERA_KEYS) + (fovea_window is not None):
    sys.exit(f"The model expects {n_images} images but this evaluation provides {len(R.CAMERA_KEYS) + (fovea_window is not None)} "
             f"({fovea.FILE} {'found' if fovea_cfg is not None else 'not found'} in {a.policy_path}).")
# Object readout only for a model trained with it (the weights travel in the model folder).
readout = object_readout.Readout(a.policy_path) if (a.policy_path / object_readout.FILE).exists() else None
state_dim = 16 + (2 * object_readout.SLOTS if readout is not None else 0)
trained_dim = None   # state numbers the model was trained with = length of its normalisation statistics
for step in getattr(pre, "steps", []):
    st = getattr(step, "_tensor_stats", None)
    if isinstance(st, dict) and "mean" in st.get("observation.state", {}):
        trained_dim = int(st["observation.state"]["mean"].shape[-1])
if trained_dim is not None and trained_dim != state_dim:
    sys.exit(f"The model expects a {trained_dim}-D state but this evaluation provides {state_dim} "
             f"({object_readout.FILE} {'found' if readout is not None else 'not found'} in {a.policy_path}).")
options_file = a.policy_path / "eval_options.json"
options = json.loads(options_file.read_text()) if options_file.exists() else {}
noise_mode = a.noise or options.get("noise", "seeded")
if noise_mode not in ("seeded", "zero"):
    sys.exit(f"{options_file}: noise must be 'seeded' or 'zero', not {noise_mode!r}")
# None keeps the policy's own sampling (Gaussian noise from the generator seeded per episode below).
start_noise = (torch.zeros((1, policy.config.chunk_size, policy.config.max_action_dim), dtype=torch.float32, device=a.device)
               if noise_mode == "zero" else None)
# On the POLICY line: eval_smolvla.sh passes only lines starting with POLICY, [T or TASK_SUMMARY.
fovea_note = (f"; FOVEA window {fovea_window} of the front image -> observation.images.{fovea.KEY} ({fovea.SIZE} px)"
              if fovea_window is not None else "")
readout_note = (f"; OBJECT READOUT {[o['name'] for o in readout.objects.get(a.task, [])]} -> state {state_dim}-D"
                if readout is not None else "")
noise_note = "; NOISE zero" if noise_mode == "zero" else ""
print(f"POLICY {a.policy_path} loaded in {time.monotonic() - t_load:.1f} s; chunk {policy.config.chunk_size}, "
      f"n_action_steps {policy.config.n_action_steps}; horizon {horizon} steps{fovea_note}{readout_note}{noise_note}", flush=True)
extra_state = None   # the four readout numbers of the running episode (set at its first observation)


def observation():
    global extra_state
    images, _ = env.capture()
    q = env.get_q()
    state = R.state16(q[None], env.names)
    if readout is not None:
        if extra_state is None:   # start frame of the episode: read the object position once and hold it
            extra_state = readout.values(a.task, images["first_person"], policy)
        state = np.concatenate([state, extra_state[None]], axis=1)
    batch = {"observation.state": torch.from_numpy(state).float(), "task": [instruction]}
    for cam, key in R.CAMERA_KEYS.items():
        img = torch.from_numpy(np.ascontiguousarray(images[cam])).permute(2, 0, 1).float() / 255.0
        batch[f"observation.images.{key}"] = img[None]
    if fovea_window is not None:
        img = torch.from_numpy(fovea.fovea_image(images["first_person"], fovea_window)).permute(2, 0, 1).float() / 255.0
        batch[f"observation.images.{fovea.KEY}"] = img[None]
    return batch, q


def trace_row(q):
    """Observable signals for the failure analysis: TCPs, gripper openings, object centres, fixture joints."""
    env.fk(q)
    row = {"tcp_left": env.tcp("left")[0].tolist(), "tcp_right": env.tcp("right")[0].tolist(),
           "open_right": float(R.opening(q, R._idx(env.names)[1], "right")), "open_left": float(R.opening(q, R._idx(env.names)[1], "left"))}
    for o in env.meta["objects"]:
        try:
            row[o["name"]] = env.object_center(o["name"])[:3].round(4).tolist()
        except Exception:
            pass
    for k in env.success.arts:
        for n, v in env.fixture_joints(k).items():
            if abs(v) > 1e-4 or "Drawer" in n or "micro" in n or "knob" in n:
                row[n] = round(float(v), 4)
    return row


LANDMARKS = {"T4": [("handle", "Drawer001")], "T7": [("handle", "Drawer001")], "T9": [("handle", "Drawer003")],
             "T5": [("handle", "Microwave089_door")]}


def landmarks():
    """Ground-truth targets at reset (robot frame) used by the failure analysis."""
    out = {}
    for name, link in LANDMARKS.get(a.task, []):
        out[name] = env.handle_point(link).round(4).tolist()
    if a.task == "T6":
        out["knob"] = env.knob_center().round(4).tolist()
    return out


results = []
kept = {"success": None, "failure": None}
t_all = time.monotonic()
for i, seed in enumerate(seeds):
    env.reset(seed)
    marks = landmarks()
    policy.reset()
    extra_state = None
    torch.manual_seed(seed)
    writer = None
    if not a.no_video and (kept["success"] is None or kept["failure"] is None):
        writer = Mp4Writer(out / f"_tmp_seed{seed}.mp4", sim_env.FPS)
    t0 = time.monotonic()
    success, steps, trace, actions = False, 0, [], []
    self_contact = {}  # "link|link" -> frames in contact (PhysX contact report; fingers of one hand excluded)
    for steps in range(1, horizon + 1):
        env.success.update()
        if env.success.success_original:
            success = True
            break
        batch, q = observation()
        trace.append(trace_row(q))
        with torch.inference_mode():
            act = post(policy.select_action(pre(batch), noise=start_noise))
        act = act.float().cpu().numpy().reshape(-1)
        actions.append(act.tolist())
        env.target[arm_idx] = act[:14]
        env.grip_open["right"], env.grip_open["left"] = bool(act[14] > 0.5), bool(act[15] > 0.5)
        env.finger_step()
        if writer is not None:
            writer.frame(env.front_image(), f"{a.task} seed {seed} | step {steps}/{horizon} | t={env.time:5.1f}s")
        env.apply(env.target.copy())
        for pair in env.self_contact:
            if pair not in (("ee_finger_l1", "ee_finger_l2"), ("ee_finger_r1", "ee_finger_r2")):
                self_contact["|".join(pair)] = self_contact.get("|".join(pair), 0) + 1
    wall = time.monotonic() - t0
    rec = {"task": a.task, "seed": seed, "success": success, "steps": steps, "sim_seconds": round(steps / sim_env.FPS, 2),
           "wall_seconds": round(wall, 1), "self_contact_frames": self_contact}
    results.append(rec)
    np.savez_compressed(out / f"episode_seed{seed}.npz", actions=np.array(actions, dtype=np.float32),
                        trace=np.array([json.dumps(r) for r in trace]), landmarks=json.dumps(marks), success=success,
                        **({"object_readout": extra_state} if extra_state is not None else {}))
    if writer is not None:
        writer.close()
        key = "success" if success else "failure"
        if kept[key] is None and writer.path.exists():
            dest = out / f"{a.task}_{key}_seed{seed}.mp4"
            writer.path.replace(dest)
            kept[key] = dest.name
        elif writer.path.exists():
            writer.path.unlink()
    done = sum(r["success"] for r in results)
    print(f"[{a.task}] episode {i + 1}/{len(seeds)} seed {seed}: {'SUCCESS' if success else 'fail'} "
          f"({steps} steps, {wall:.0f} s) | {done}/{i + 1}", flush=True)

summary = {"task": a.task, "instruction": instruction, "policy_path": str(a.policy_path), "episodes": len(results),
           "successes": sum(r["success"] for r in results),
           "episodes_with_self_contact": sum(bool(r["self_contact_frames"]) for r in results), "horizon_steps": horizon, "seeds": [seeds[0], seeds[-1]],
           "wall_minutes": round((time.monotonic() - t_all) / 60, 1), "videos": kept,
           "noise": noise_mode, "object_readout": readout is not None, "state_dim": state_dim}
(out / "episodes.json").write_text(json.dumps(results, indent=2))
(out / "summary.json").write_text(json.dumps(summary, indent=2))
print("TASK_SUMMARY", json.dumps(summary), flush=True)
app.close()

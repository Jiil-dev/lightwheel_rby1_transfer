"""Checks of plan addendum R3 (experiment N). No simulator, no GPU. Each prints what it measured and exits non-zero on failure.

  r3_checks.py oracle <oracle.py>                       # the fixed closing direction: rotation, mount side, default unchanged
  r3_checks.py t3 <N T3 dataset> <E T3 dataset> [--max-sd 10 --max-dev 25]
                                                        # N's demonstrations hold ONE wrist pose at the close (plan R3 section 3)
  r3_checks.py merged <merged dataset> <E data root> <inputs.txt>
                                                        # the merged training set: its inputs, 500 episodes, 50 per task, 16-D state
"""
import ast
import json
import math
import sys
from pathlib import Path

import numpy as np

STATE = "observation.state"
WRIST, LEFT_GRIP = 13, 15          # left_arm_6 and left_gripper_0 in the 16-D state / action
UP = np.array([0.0, 0.0, 1.0])


def fail(msg):
    sys.exit(f"FAIL: {msg}")


def table(root):
    import pandas as pd
    return pd.concat([pd.read_parquet(f) for f in sorted((Path(root) / "data").glob("*/*.parquet"))]).sort_values("index").reset_index(drop=True)


def info(root):
    return json.loads((Path(root) / "meta/info.json").read_text())


def oracle(path):
    """Runs the pure functions of oracle.py (the module itself needs the simulator) and reads the default."""
    src = Path(path).read_text()
    tree = ast.parse(src)
    keep = [n for n in tree.body if isinstance(n, ast.FunctionDef) and n.name in ("unit", "frame", "t3_fixed_R")]
    if len(keep) != 3:
        fail(f"{path}: unit, frame, t3_fixed_R not all found")
    default = [n for n in tree.body if isinstance(n, ast.Assign) and getattr(n.targets[0], "id", "") == "T3_CLOSE"]
    if len(default) != 1 or ast.literal_eval(default[0].value) is not None:
        fail(f"{path}: the default of T3_CLOSE must be None (the course's aligned grasp)")
    ns = {"np": np, "math": math, "UP": UP}
    exec(compile(ast.Module(body=keep, type_ignores=[]), str(path), "exec"), ns)
    want = {90: ([0, 1, 0], [-1, 0, 0]), -90: ([0, -1, 0], [1, 0, 0]), 180: ([-1, 0, 0], [0, -1, 0]), 0: ([1, 0, 0], [0, 1, 0])}
    for a, (close, mount) in want.items():
        R = ns["t3_fixed_R"](a)
        if not (np.allclose(R[:, 0], close, atol=1e-9) and np.allclose(R[:, 1], mount, atol=1e-9) and np.allclose(R[:, 2], UP)
                and abs(np.linalg.det(R) - 1) < 1e-9):
            fail(f"t3_fixed_R({a}) = {R.round(3).tolist()}")
        print(f"t3_fixed_R({a:+4d}): closing axis {close}, left-hand mount side {mount}, fingers down")
    if not np.allclose(ns["t3_fixed_R"](180), ns["frame"](-UP, [-1.0, 0.0, 0.0])):
        fail("t3_fixed_R(180) differs from the hand plan_T10 uses")
    body = src.split("def plan_T3(o):")[1].split("\ndef ")[0]
    for piece in ("if T3_CLOSE is None:", "vertical_mount_clear(o, side, np.r_[narrow[:2], 0.0], o.env.object_center(obj), basket, keep_out)",
                  "R = t3_fixed_R(T3_CLOSE)", "t3_close_mount_over_basket"):
        if piece not in body:
            fail(f"plan_T3 lacks: {piece}")
    print("plan_T3: default branch = the aligned grasp with the mount check; fixed branch = one rotation, skipped when the mount is over the basket")


def wrist_at_close(root):
    """Per episode: the left wrist joint (deg) at the first frame whose action closes the left gripper, and its frame."""
    df = table(root)
    out = {}
    for ep, rows in df.groupby("episode_index"):
        act = np.stack(rows["action"].to_numpy()); st = np.stack(rows[STATE].to_numpy())
        closed = np.flatnonzero(act[:, LEFT_GRIP] < 0.5)
        if not len(closed):
            fail(f"{root}: episode {ep} never closes the left gripper")
        out[int(ep)] = (float(np.degrees(st[closed[0], WRIST])), int(closed[0]), len(rows))
    return out


def t3(n_root, e_root, max_sd, max_dev):
    ni, ei = info(n_root), info(e_root)
    if ni["total_episodes"] != 50:
        fail(f"{n_root}: {ni['total_episodes']} episodes, expected 50")
    if ni["features"].keys() != ei["features"].keys() or any(ni["features"][k]["shape"] != ei["features"][k]["shape"] for k in ei["features"]):
        fail(f"{n_root}: features differ from E's T3 set")
    if ni["fps"] != ei["fps"]:
        fail(f"{n_root}: fps {ni['fps']} != {ei['fps']}")
    task = json.loads((Path(n_root) / "meta/keyboard_collection.json").read_text())["task"]
    if task != "T3":
        fail(f"{n_root}: task {task}")
    N, E = wrist_at_close(n_root), wrist_at_close(e_root)
    wn, we = np.array([v[0] for v in N.values()]), np.array([v[0] for v in E.values()])
    dev = np.abs(wn - np.median(wn))
    print(f"E's T3 (aligned grasp):  wrist at the close {we.min():+.0f}..{we.max():+.0f} deg, sd {we.std():.1f}; close at frame {np.median([v[1] for v in E.values()]):.0f}, "
          f"episode length {np.median([v[2] for v in E.values()]):.0f} (median)")
    print(f"N's T3 (fixed direction): wrist at the close {wn.min():+.0f}..{wn.max():+.0f} deg, median {np.median(wn):+.1f}, sd {wn.std():.1f}, "
          f"largest distance from the median {dev.max():.1f}; close at frame {np.median([v[1] for v in N.values()]):.0f}, "
          f"episode length {np.median([v[2] for v in N.values()]):.0f} (median), {ni['total_frames']} frames")
    if wn.std() > max_sd or dev.max() > max_dev:
        fail(f"N's demonstrations do not hold one wrist pose (limits: sd {max_sd} deg, distance {max_dev} deg): no training (plan R3 section 3)")
    print(f"one wrist pose: sd {wn.std():.1f} <= {max_sd} deg and every demonstration within {max_dev} deg of the median")


def merged(root, e_root, inputs_file):
    root, e_root = Path(root), Path(e_root)
    inputs = [Path(l) for l in Path(inputs_file).read_text().split()]
    mi = info(root)
    parts = [info(p) for p in inputs]
    if len(inputs) != 10:
        fail(f"{inputs_file}: {len(inputs)} inputs, expected the ten tasks")
    tasks = [json.loads((p / "meta/keyboard_collection.json").read_text())["task"] for p in inputs]
    if tasks != [f"T{i}" for i in range(1, 11)]:
        fail(f"inputs are not T1..T10 in order: {tasks}")
    changed = [t for t, p in zip(tasks, inputs) if p != e_root / t / "oracle"]
    if any(p["total_episodes"] != 50 for p in parts) or mi["total_episodes"] != 500:
        fail(f"episodes: inputs {[p['total_episodes'] for p in parts]}, merged {mi['total_episodes']} (expected 50 each, 500)")
    if mi["total_frames"] != sum(p["total_frames"] for p in parts) or mi["total_tasks"] != 10:
        fail(f"merged: {mi['total_frames']} frames, {mi['total_tasks']} tasks; inputs hold {sum(p['total_frames'] for p in parts)} frames")
    ei = info(e_root / "merged/RBY1-T1-T10-E")
    if mi["features"].keys() != ei["features"].keys() or any(mi["features"][k]["shape"] != ei["features"][k]["shape"] for k in ei["features"]):
        fail("merged: features differ from E's merged set")
    if mi["features"][STATE]["shape"] != [16] or sum(k.startswith("observation.images.") for k in mi["features"]) != 4:
        fail(f"merged: state {mi['features'][STATE]['shape']}, image streams {[k for k in mi['features'] if 'images' in k]}")
    df = table(root)
    per_task = df.groupby("task_index")["episode_index"].nunique().tolist()
    if per_task != [50] * 10 or len(df) != mi["total_frames"]:
        fail(f"merged: episodes per task {per_task}, {len(df)} rows")
    # the merged frames are the inputs' frames, in order (states and actions)
    off = 0
    for t, p, pi in zip(tasks, inputs, parts):
        if t in changed or t in ("T1", "T10"):       # the changed tasks, and the two ends as a spot check of the unchanged ones
            src = table(p)
            a = np.stack(df[STATE].to_numpy()[off:off + pi["total_frames"]]); b = np.stack(src[STATE].to_numpy())
            c = np.stack(df["action"].to_numpy()[off:off + pi["total_frames"]]); d = np.stack(src["action"].to_numpy())
            if not (np.array_equal(a, b) and np.array_equal(c, d)):
                fail(f"merged: the frames of {t} are not those of {p}")
        off += pi["total_frames"]
    st = json.loads((root / "meta/stats.json").read_text())[STATE]
    s = np.stack(df[STATE].to_numpy()).astype(np.float64)
    if np.abs(np.array(st["mean"]) - s.mean(0)).max() > 2e-3 or np.abs(np.array(st["std"]) - s.std(0)).max() > 5e-3:
        fail("merged: the stored state statistics do not match the frames")
    print(f"merged: 500 episodes (50 per task), {mi['total_frames']} frames (E's set: {ei['total_frames']}), 16-D state, four image streams; "
          f"changed tasks {changed or 'none'}; state statistics match the frames; wrist (left_arm_6) sd over all frames {np.degrees(s[:, WRIST].std()):.1f} deg")


if __name__ == "__main__":
    a = sys.argv[1:]
    opt = lambda name, default: float(a[a.index(name) + 1]) if name in a else default
    if len(a) >= 2 and a[0] == "oracle":
        oracle(a[1])
    elif len(a) >= 3 and a[0] == "t3":
        t3(a[1], a[2], opt("--max-sd", 10.0), opt("--max-dev", 25.0))
    elif len(a) >= 4 and a[0] == "merged":
        merged(a[1], a[2], a[3])
    else:
        sys.exit(__doc__)

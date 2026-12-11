"""Checks of experiment HN (plan change 13: N's training data with the 20-D state of H). No simulator, no GPU.
Each prints what it measured and exits non-zero on failure.

  hn_checks.py seeds <N T3 set (16-D)> <baseline data root> <readout folder>
        which of N's T3 demonstrations share a layout seed with a saved baseline demonstration (same bottle position
        required; their state values will be that demonstration's leave-one-out values) and which do not (their raw
        start frame must exist: the readout is applied to it)
  hn_checks.py t3 <HN T3 set (20-D)> <N T3 set (16-D)> <baseline data root> <readout folder>
        after add_state_readout.py --source seedpng: only the four new numbers differ from N's set, they are constant
        per episode, "seed" episodes hold the baseline's leave-one-out values, and the values are as far from the true
        bottle position as the readout's leave-one-out error (median at most 1.2 cm, plan R2 section 7)
  hn_checks.py merged <HN merged> <N merged> <H merged> <inputs.txt> <C: 0|1>
        the merged training set: N's frames with four more state numbers; the unchanged tasks carry H's numbers
"""
import json
import sys
from pathlib import Path

import numpy as np

import object_readout as OR

STATE = "observation.state"
TASKS = [f"T{i}" for i in range(1, 11)]


def fail(msg):
    sys.exit(f"FAIL: {msg}")


def table(root):
    import pandas as pd
    return pd.concat([pd.read_parquet(f) for f in sorted((Path(root) / "data").glob("*/*.parquet"))]).sort_values("index").reset_index(drop=True)


def info(root):
    return json.loads((Path(root) / "meta/info.json").read_text())


def manifest(root):
    return {m["episode_index"]: m for m in json.loads((Path(root) / "meta/keyboard_episodes.json").read_text())}


def baseline_by_seed(data_root, task):
    """layout seed -> (raw folder name, layout objects) of the saved baseline demonstrations."""
    root = Path(data_root) / task / "oracle_raw"
    out = {}
    for line in (root / "oracle_attempts.jsonl").read_text().splitlines():
        r = json.loads(line) if line.strip() else {"saved": False}
        if r["saved"]:
            out[r["seed"]] = (r["raw"], json.loads((root / r["raw"] / "initial_state.json").read_text())["layout"]["objects_robot_frame"])
    return out


def split(n_root, data_root, readout_dir, task="T3"):
    """Per episode of N's set: ("seed", baseline raw name) or ("png", start frame). Stops on anything else."""
    base = baseline_by_seed(data_root, task)
    loo = json.loads((Path(readout_dir) / OR.LOO_FILE).read_text())[task]
    names = OR.OBJECTS[task][0][2]
    out = {}
    for ep, m in sorted(manifest(n_root).items()):
        lay = m.get("initial_layout") or {}
        seed = lay.get("seed")
        if seed in base:
            raw, blay = base[seed]
            d = np.abs(OR.layout_xy(lay["objects_robot_frame"], names) - OR.layout_xy(blay, names)).max()
            if d > 1e-6:
                fail(f"episode {ep}: seed {seed}, the object lies {d:.4f} m from its place in the baseline demonstration")
            if raw not in loo:
                fail(f"episode {ep}: baseline demonstration {raw} (seed {seed}) has no leave-one-out value")
            out[ep] = ("seed", raw, seed)
        else:
            f = Path(m["raw_directory"]) / "first_person" / "000000.png"
            if not f.exists():
                fail(f"episode {ep}: seed {seed} has no baseline demonstration and no raw start frame ({f})")
            out[ep] = ("png", str(f), seed)
    return out, loo


def seeds(n_root, data_root, readout_dir):
    if info(n_root)["features"][STATE]["shape"] != [16]:
        fail(f"{n_root}: state {info(n_root)['features'][STATE]['shape']}, expected the 16-D set")
    s, _ = split(n_root, data_root, readout_dir)
    png = sorted(v[2] for v in s.values() if v[0] == "png")
    print(f"{n_root}: {len(s)} demonstrations; {sum(v[0] == 'seed' for v in s.values())} share a layout seed (and the bottle position) with a saved "
          f"baseline demonstration -> its leave-one-out value; {len(png)} do not (seeds {png}) -> the readout of their own start frame")


def t3(h_root, n_root, data_root, readout_dir):
    hi, ni = info(h_root), info(n_root)
    if hi["features"][STATE]["shape"] != [20] or hi["features"][STATE]["names"][-4:] != OR.STATE_NAMES:
        fail(f"{h_root}: state feature {hi['features'][STATE]['shape']}")
    for k in ("total_episodes", "total_frames", "fps"):
        if hi[k] != ni[k]:
            fail(f"{h_root}: {k} {hi[k]} != {ni[k]}")
    H, N = table(h_root), table(n_root)
    sh, sn = np.stack(H[STATE].to_numpy()), np.stack(N[STATE].to_numpy())
    if sh.shape != (len(N), 20) or not np.array_equal(sh[:, :16], sn):
        fail(f"{h_root}: the first 16 state numbers differ from {n_root}")
    for col in ("action", "episode_index", "frame_index", "timestamp", "task_index"):
        if not np.array_equal(np.stack(H[col].to_numpy()), np.stack(N[col].to_numpy())):
            fail(f"{h_root}: column {col} differs from {n_root}")
    want, loo = split(n_root, data_root, readout_dir)
    rec = {e["episode_index"]: e for e in json.loads((Path(h_root) / "meta/state_readout.json").read_text())["episodes"]}
    obj = OR.Readout(readout_dir).objects["T3"][0]
    man = manifest(n_root)
    err = {"seed": [], "png": []}
    for ep, rows in H.groupby("episode_index"):
        x = np.stack(rows[STATE].to_numpy())[:, 16:]
        kind = want[ep][0]
        if not (x == x[0]).all():
            fail(f"episode {ep}: the extra numbers change within the episode")
        if rec[ep]["source"] != kind:
            fail(f"episode {ep}: source {rec[ep]['source']}, expected {kind}")
        if kind == "seed" and not np.array_equal(x[0], np.asarray(loo[want[ep][1]], np.float32)):
            fail(f"episode {ep}: holds {x[0]}, the baseline's leave-one-out value is {loo[want[ep][1]]}")
        if np.abs(x[0, 2:]).max() != 0:
            fail(f"episode {ep}: the second object's numbers are not zero in T3")
        true = OR.layout_xy(man[ep]["initial_layout"]["objects_robot_frame"], obj["layout_names"]) - np.asarray(obj["centre"])
        err[kind].append(float(np.hypot(*(x[0, :2] - true))) * 100)
    allerr = np.array(err["seed"] + err["png"])
    line = lambda v: f"median {np.median(v):.2f} cm, largest {np.max(v):.2f} cm (n {len(v)})" if len(v) else "none"
    print(f"T3 of HN: {hi['total_episodes']} episodes, {hi['total_frames']} frames; first 16 state numbers and actions equal N's")
    print(f"  distance of the state value from the true bottle position: seed episodes {line(err['seed'])}; start-frame episodes {line(err['png'])}; "
          f"all {line(allerr)} (the readout's leave-one-out error for this bottle: median 1.08 cm, 90th percentile 2.02 cm)")
    if np.median(allerr) > OR.PREMISE_CM:
        fail(f"the state values are farther from the bottle than the readout's premise ({OR.PREMISE_CM} cm median)")
    if len(err["png"]) and np.max(err["png"]) > 100 * OR.CLIP_M:
        fail("a start-frame value is beyond the clip")


def merged(hn, n, h, inputs_file, c_in):
    hn, n, h = Path(hn), Path(n), Path(h)
    hi, ni, hhi = info(hn), info(n), info(h)
    inputs = [Path(l) for l in Path(inputs_file).read_text().split()]
    if len(inputs) != 10:
        fail(f"{inputs_file}: {len(inputs)} inputs")
    if hi["features"][STATE]["shape"] != [20] or hi["features"][STATE]["names"][-4:] != OR.STATE_NAMES:
        fail(f"{hn}: state feature {hi['features'][STATE]['shape']}")
    for k in ("total_episodes", "total_frames", "total_tasks", "fps"):
        if hi[k] != ni[k]:
            fail(f"{hn}: {k} {hi[k]} != N's {ni[k]}")
    if hi["total_episodes"] != 500 or set(hi["features"]) != set(hhi["features"]):
        fail(f"{hn}: {hi['total_episodes']} episodes, features differ from H's: {sorted(set(hi['features']) ^ set(hhi['features']))}")
    if sum(k.startswith("observation.images.") for k in hi["features"]) != 4:
        fail(f"{hn}: image streams {[k for k in hi['features'] if 'images' in k]}")
    A, B, C = table(hn), table(n), table(h)
    sa, sb = np.stack(A[STATE].to_numpy()), np.stack(B[STATE].to_numpy())
    if sa.shape != (len(B), 20) or not np.array_equal(sa[:, :16], sb):
        fail("the first 16 state numbers differ from N's merged set")
    for col in ("action", "episode_index", "task_index", "frame_index"):
        if not np.array_equal(np.stack(A[col].to_numpy()), np.stack(B[col].to_numpy())):
            fail(f"column {col} differs from N's merged set")
    sc = np.stack(C[STATE].to_numpy())
    ta, tc = A["task_index"].to_numpy(), C["task_index"].to_numpy()
    if sorted(set(ta)) != list(range(10)) or A.groupby("task_index")["episode_index"].nunique().tolist() != [50] * 10:
        fail("not 50 episodes for each of the ten tasks")
    changed = ["T3"] + (["T4"] if str(c_in) == "1" else [])
    for i, t in enumerate(TASKS):
        xa = sa[ta == i, 16:]
        if t in changed:
            if t == "T4" and np.abs(xa).max() != 0:
                fail("T4 (C's demonstrations) holds non-zero extra numbers")
            continue
        xc = sc[tc == i, 16:]
        if xa.shape != xc.shape or not np.array_equal(xa, xc):
            fail(f"{t}: the extra numbers differ from H's merged set (this task is unchanged)")
    ep = A.groupby("episode_index")
    if not all((np.stack(r[STATE].to_numpy())[:, 16:] == np.stack(r[STATE].to_numpy())[0, 16:]).all() for _, r in ep):
        fail("an extra number changes within an episode")
    st = json.loads((hn / "meta/stats.json").read_text())[STATE]
    s = sa.astype(np.float64)
    if len(st["mean"]) != 20 or np.abs(np.array(st["mean"]) - s.mean(0)).max() > 2e-3 or np.abs(np.array(st["std"]) - s.std(0)).max() > 5e-3:
        fail("the stored state statistics do not match the frames")
    if min(st["std"][16:]) < 1e-3:
        fail("an extra state number has (almost) no spread: its normalisation would blow up")
    hs = json.loads((h / "meta/stats.json").read_text())[STATE]
    print(f"merged HN: 500 episodes (50 per task), {hi['total_frames']} frames = N's; first 16 state numbers and actions equal N's merged set; "
          f"extra numbers of the unchanged tasks equal H's; changed tasks {changed}")
    print(f"  extra numbers: sd {np.round(np.array(st['std'][16:]) * 100, 2).tolist()} cm (H's merged set: {np.round(np.array(hs['std'][16:]) * 100, 2).tolist()} cm)")


if __name__ == "__main__":
    a = sys.argv[1:]
    if len(a) == 4 and a[0] == "seeds":
        seeds(a[1], a[2], a[3])
    elif len(a) == 5 and a[0] == "t3":
        t3(a[1], a[2], a[3], a[4])
    elif len(a) == 6 and a[0] == "merged":
        merged(a[1], a[2], a[3], a[4], a[5])
    else:
        sys.exit(__doc__)

"""Copy of a per-task LeRobot v3 dataset with the object readout appended to observation.state
(team 07, round 2, experiment H: 16 numbers -> 20; see object_readout.py).

  ./run_python.sh vla_lab/scripts/add_state_readout.py --input <task dataset> --output <new folder> \
      --readout <folder with object_readout.npz and object_readout_loo.json> [--source auto] [--policy <pretrained_model>]

The four numbers are constant over an episode (read at its start frame). Where they come from (--source):
  loo     the value predicted WITHOUT this demonstration (object_readout_loo.json); the baseline demonstrations
  png     the readout applied to the raw start frame (<raw folder>/first_person/000000.png)
  video   the readout applied to frame 0 of the dataset's front video (demonstrations whose raw frames were pruned)
  layout  the recorded start position of the object plus Gaussian noise of the readout's leave-one-out error
          (takeover demonstrations: they are recorded from the takeover on, so they hold no start frame)
  seed    the leave-one-out value of the BASELINE demonstration with the same layout seed (needs --data-root).
          For demonstrations re-collected on the baseline's layouts (experiment G): their start frames are the
          frames the readout was fitted on, so applying the readout to them would give a smaller error than an
          evaluation scene gets. The object positions of the two layouts must be equal, else the script stops.
  seedpng seed where the baseline holds a saved demonstration of that layout seed, else png (experiment HN, N's T3
          demonstrations: re-collected on the baseline's seeds, but the fixed closing direction also succeeds on
          seeds where the baseline's oracle failed; those layouts were never in the fit, so the readout of their
          start frame carries the error of an unseen scene, as in an evaluation). Needs --data-root and --policy.
  auto    (default) loo if the demonstration is in the file, else png if the raw frame exists, else video
A task that grasps no object (T4 T5 T6) gets zeros whatever the source. png and video need --policy (a GPU,
about 2 GB, for a minute); the vision encoder is frozen, so any of our models gives the same tokens.

Only the state changes: actions, images (hard links to the same video files), tasks and episode order are those
of the input. Per-episode and dataset statistics of observation.state are recomputed with LeRobot's functions.
The input must be a per-task export (one video file per episode); merge the outputs with merge_datasets.py.
"""
import argparse
import json
import os
import shutil
import sys
from pathlib import Path

import numpy as np
import pandas as pd

import object_readout as OR

STATE = "observation.state"
FRONT = "observation.images.front"

p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
p.add_argument("--input", type=Path, required=True)
p.add_argument("--output", type=Path, required=True)
p.add_argument("--readout", type=Path, required=True)
p.add_argument("--source", choices=["auto", "loo", "png", "video", "layout", "seed", "seedpng"], default="auto")
p.add_argument("--data-root", type=Path, help="baseline data root holding <task>/oracle_raw (needed for the seed source)")
p.add_argument("--policy", type=Path, help="pretrained_model folder (needed for the png and video sources)")
p.add_argument("--device", default="cuda")
p.add_argument("--video-check", type=int, default=0, metavar="N",
               help="for the first N episodes that have a raw start frame, also read the video's frame 0 and print the difference")
a = p.parse_args()

inp, out = a.input.expanduser().resolve(), a.output.expanduser().resolve()
if out.exists():
    p.error(f"{out} exists; choose a new --output")
info = json.loads((inp / "meta/info.json").read_text())
if tuple(info["features"][STATE]["shape"]) != (16,):
    p.error(f"{inp}: {STATE} has shape {info['features'][STATE]['shape']}, expected [16]")
task = json.loads((inp / "meta/keyboard_collection.json").read_text())["task"]
manifest = {m["episode_index"]: m for m in json.loads((inp / "meta/keyboard_episodes.json").read_text())}
episodes = pd.concat([pd.read_parquet(f) for f in sorted((inp / "meta/episodes").glob("*/*.parquet"))]).set_index("episode_index")
if sorted(manifest) != sorted(episodes.index.tolist()) or len(manifest) != info["total_episodes"]:
    p.error(f"{inp}: export manifest and episode metadata disagree ({len(manifest)} vs {len(episodes)} episodes)")
readout_dir = a.readout.expanduser().resolve()
readout_dir = readout_dir if readout_dir.is_dir() else readout_dir.parent
readout = OR.Readout(readout_dir)
loo = json.loads((readout_dir / OR.LOO_FILE).read_text()).get(task, {})

_policy = None


def policy():
    global _policy
    if _policy is None:
        if a.policy is None:
            p.error("this input needs the readout applied to frames: give --policy")
        from lerobot.policies.smolvla.modeling_smolvla import SmolVLAPolicy
        _policy = SmolVLAPolicy.from_pretrained(str(a.policy.expanduser()))
        _policy.to(a.device).eval()
    return _policy


def video_front0(ep):
    """Frame 0 of the episode's front video, (480, 640, 3) uint8."""
    import av
    row = episodes.loc[ep]
    if float(row[f"videos/{FRONT}/from_timestamp"]) != 0.0:
        sys.exit(f"episode {ep}: its video does not start at 0 s; give a per-task export, not a merged dataset")
    path = inp / info["video_path"].format(video_key=FRONT, chunk_index=int(row[f"videos/{FRONT}/chunk_index"]),
                                           file_index=int(row[f"videos/{FRONT}/file_index"]))
    with av.open(str(path)) as c:
        img = next(c.decode(video=0)).to_ndarray(format="rgb24")
    assert img.shape == (480, 640, 3), (path, img.shape)
    return img


def raw_png(ep):
    f = Path(manifest[ep]["raw_directory"]) / "first_person" / "000000.png"
    return f if f.exists() else None


_by_seed = None


def baseline_by_seed():
    """layout seed -> (raw folder name, layout objects) of the saved baseline demonstrations of this task."""
    global _by_seed
    if _by_seed is None:
        if a.data_root is None:
            p.error("--source seed needs --data-root")
        root = a.data_root.expanduser() / task / "oracle_raw"
        _by_seed = {}
        for line in (root / "oracle_attempts.jsonl").read_text().splitlines():
            r = json.loads(line) if line.strip() else {"saved": False}
            if r["saved"]:
                lay = json.loads((root / r["raw"] / "initial_state.json").read_text())["layout"]
                assert lay["seed"] == r["seed"], (r["raw"], lay["seed"], r["seed"])
                _by_seed[r["seed"]] = (r["raw"], lay["objects_robot_frame"])
    return _by_seed


def value(ep):
    """(source used, (4,) float32) for one episode."""
    if not readout.has(task):
        return "zero", np.zeros(2 * OR.SLOTS, np.float32)
    src = a.source
    name = Path(manifest[ep]["raw_directory"]).name
    if src in ("seed", "seedpng"):
        lay = manifest[ep].get("initial_layout") or {}
        if lay.get("seed") not in baseline_by_seed():
            if src == "seedpng":       # a layout the readout was not fitted on
                f = raw_png(ep)
                if f is None:
                    sys.exit(f"episode {ep}: layout seed {lay.get('seed')} has no baseline demonstration and no raw start frame")
                return "png", readout.values(task, OR.front_png(f.parent.parent), policy())
            sys.exit(f"episode {ep}: layout seed {lay.get('seed')} is not a saved baseline demonstration of {task}")
        base_name, base_lay = baseline_by_seed()[lay["seed"]]
        for o in readout.objects[task]:
            d = np.abs(OR.layout_xy(lay["objects_robot_frame"], o["layout_names"]) - OR.layout_xy(base_lay, o["layout_names"])).max()
            if d > 1e-6:
                sys.exit(f"episode {ep}: {o['name']} lies {d:.4f} m from its place in the baseline demonstration of seed {lay['seed']}")
        if base_name not in loo:
            sys.exit(f"episode {ep}: baseline demonstration {base_name} is not in {OR.LOO_FILE}")
        return "seed", np.asarray(loo[base_name], np.float32)
    if src == "auto":
        src = "loo" if name in loo else "png" if raw_png(ep) is not None else "video"
    if src == "loo":
        if name not in loo:
            sys.exit(f"episode {ep} ({name}) is not in {OR.LOO_FILE}; use --source auto, png, video or layout")
        return src, np.asarray(loo[name], np.float32)
    if src == "png":
        f = raw_png(ep)
        if f is None:
            sys.exit(f"episode {ep}: no raw start frame under {manifest[ep]['raw_directory']}; use --source video")
        return src, readout.values(task, OR.front_png(f.parent.parent), policy())
    if src == "video":
        return src, readout.values(task, video_front0(ep), policy())
    lay = (manifest[ep].get("initial_layout") or {}).get("objects_robot_frame")
    if lay is None:
        sys.exit(f"episode {ep}: the export manifest holds no initial layout")
    rng = np.random.default_rng([20261204, int(task[1:]), int(ep)])
    v = np.zeros(2 * OR.SLOTS, np.float32)
    for o in readout.objects[task]:
        xy = OR.layout_xy(lay, o["layout_names"]) + rng.normal(0.0, o["loo_residual_sd_m"])
        v[2 * o["slot"]:2 * o["slot"] + 2] = xy - np.asarray(o["centre"])
    return "layout", np.clip(v, -OR.CLIP_M, OR.CLIP_M)


values, sources = {}, {}
for ep in sorted(manifest):
    sources[ep], values[ep] = value(ep)
used = sorted(set(sources.values()))
print(f"{inp} ({task}, {len(values)} episodes): sources {dict((s, list(sources.values()).count(s)) for s in used)}")
V = np.stack([values[e] for e in sorted(values)])
print(f"  extra state: mean {np.round(V.mean(0) * 100, 2).tolist()} cm, sd {np.round(V.std(0) * 100, 2).tolist()} cm, "
      f"max |v| {np.abs(V).max() * 100:.2f} cm")
if a.video_check:
    done = [e for e in sorted(manifest) if raw_png(e) is not None and readout.has(task)][: a.video_check]
    d = [np.abs(readout.values(task, OR.front_png(raw_png(e).parent.parent), policy()) - readout.values(task, video_front0(e), policy())) for e in done]
    if d:
        nz = np.array(d)[:, [2 * o["slot"] + k for o in readout.objects[task] for k in (0, 1)]] * 1000
        print(f"  VIDEO CHECK ({len(d)} episodes): readout from the video frame vs the raw frame differs by median {np.median(nz):.2f} mm, max {nz.max():.2f} mm")

import datasets
import pyarrow.parquet as pq
from lerobot.datasets.compute_stats import aggregate_feature_stats, get_feature_stats
from lerobot.datasets.utils import get_hf_features_from_features, load_stats, write_stats

features = {k: dict(v, shape=tuple(v["shape"])) for k, v in info["features"].items()}   # tuples, as LeRobot's metadata class
features[STATE] = dict(features[STATE], shape=(16 + 2 * OR.SLOTS,), names=list(features[STATE]["names"]) + OR.STATE_NAMES)
hf_features = get_hf_features_from_features(features)

out.mkdir(parents=True)
ep_states, frames = {}, 0
for src in sorted((inp / "data").glob("*/*.parquet")):
    df = pd.read_parquet(src).reset_index(drop=True)
    st = np.stack(df[STATE].to_numpy()).astype(np.float32)
    assert st.shape[1] == 16, (src, st.shape)
    eps = df["episode_index"].to_numpy()
    new = np.concatenate([st, np.stack([values[int(e)] for e in eps])], axis=1).astype(np.float32)
    df[STATE] = list(new)
    for e in np.unique(eps):
        ep_states[int(e)] = np.concatenate([ep_states[int(e)], new[eps == e]]) if int(e) in ep_states else new[eps == e]
    dst = out / src.relative_to(inp)
    dst.parent.mkdir(parents=True, exist_ok=True)
    table = datasets.Dataset.from_dict(df.to_dict(orient="list"), features=hf_features, split="train").with_format("arrow")[:]
    pq.write_table(table, dst, compression="snappy", use_dictionary=True)   # as lerobot.datasets.dataset_tools._write_parquet
    frames += len(df)
assert frames == info["total_frames"], (frames, info["total_frames"])
assert sorted(ep_states) == sorted(manifest), "episodes in the data files and in the manifest differ"

ep_stats = {e: get_feature_stats(s, axis=0, keepdims=False) for e, s in ep_states.items()}
for src in sorted((inp / "meta/episodes").glob("*/*.parquet")):
    ep = pd.read_parquet(src)
    assert int(ep["length"].sum()) == sum(len(ep_states[int(e)]) for e in ep["episode_index"]), src
    for col in [c for c in ep.columns if c.startswith(f"stats/{STATE}/")]:
        k = col.rsplit("/", 1)[1]
        ep[col] = pd.Series([np.asarray(ep_stats[int(e)][k]) for e in ep["episode_index"]], index=ep.index)
    dst = out / src.relative_to(inp)
    dst.parent.mkdir(parents=True, exist_ok=True)
    ep.to_parquet(dst, index=False)

stats = load_stats(inp)
stats[STATE] = aggregate_feature_stats([ep_stats[e] for e in sorted(ep_stats)])
write_stats(stats, out)
new_info = json.loads(json.dumps(info))
new_info["features"][STATE]["shape"] = [16 + 2 * OR.SLOTS]
new_info["features"][STATE]["names"] = list(info["features"][STATE]["names"]) + OR.STATE_NAMES
(out / "meta/info.json").write_text(json.dumps(new_info, indent=4))
for f in sorted((inp / "meta").iterdir()):
    if f.is_file() and f.name not in ("info.json", "stats.json"):
        shutil.copy2(f, out / "meta" / f.name)
(out / "meta/state_readout.json").write_text(json.dumps(
    {"what": "observation.state[16:20] = object readout (object_readout.py), constant per episode, metres",
     "readout": str(readout.path), "state_names": OR.STATE_NAMES, "input": str(inp),
     "episodes": [{"episode_index": e, "source": sources[e], "values": [round(float(x), 5) for x in values[e]]} for e in sorted(values)]}, indent=1))
if (inp / "README.md").exists():
    shutil.copy2(inp / "README.md", out / "README.md")
linked = copied = 0
for f in sorted((inp / "videos").rglob("*")):
    if f.is_file():
        dst = out / f.relative_to(inp)
        dst.parent.mkdir(parents=True, exist_ok=True)
        try:
            os.link(f, dst); linked += 1
        except OSError:
            shutil.copy2(f, dst); copied += 1

# read back: LeRobot must accept the copy, and only the four new numbers may differ from the input
from lerobot.datasets.lerobot_dataset import LeRobotDatasetMetadata
meta = LeRobotDatasetMetadata(f"local/{out.parent.name}-{out.name}", root=out)
assert tuple(meta.features[STATE]["shape"]) == (20,) and meta.total_frames == info["total_frames"] and meta.total_episodes == info["total_episodes"]
assert np.asarray(meta.stats[STATE]["mean"]).shape == (20,), np.asarray(meta.stats[STATE]["mean"]).shape
old = pd.concat([pd.read_parquet(f) for f in sorted((inp / "data").glob("*/*.parquet"))]).reset_index(drop=True)
new = pd.concat([pd.read_parquet(f) for f in sorted((out / "data").glob("*/*.parquet"))]).reset_index(drop=True)
assert list(old.columns) == list(new.columns) and len(old) == len(new)
so, sn = np.stack(old[STATE].to_numpy()), np.stack(new[STATE].to_numpy())
assert sn.dtype == np.float32 and np.array_equal(so, sn[:, :16]), "the first 16 state numbers changed"
assert np.array_equal(sn[:, 16:], np.stack([values[int(e)] for e in new["episode_index"]])), "extra state numbers differ from the table"
for c in old.columns:
    if c != STATE:
        assert np.array_equal(np.stack(old[c].to_numpy()), np.stack(new[c].to_numpy())), c
print(f"WROTE {out}: {meta.total_episodes} episodes, {meta.total_frames} frames, state 20-D, videos {linked} linked / {copied} copied; read-back OK")

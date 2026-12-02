"""Checks of plan addendum DEF, wave 2a (numbers a test must meet; run through test_def.sh).

  python vla_lab/exp/def_checks.py e_pixels <windows.json> <raw episode folder> [...]
        the fovea frames the export writes are pixel-identical to fovea.fovea_image(front PNG, window),
        the function the evaluator calls on its front image (W2a-3, first half)
  python vla_lab/exp/def_checks.py e_numbers <E dataset> <baseline dataset>
        actions and states of the fovea export equal the baseline export row by row (W2a-2)
  python vla_lab/exp/def_checks.py takeover <raw root (..._raw)> [joint speed rad/s, default 0.8]
        every saved takeover episode starts at its takeover time (nothing of the policy's part is
        recorded) and its first action is within one slew step of the policy's last joint target (W2a-5)
  python vla_lab/exp/def_checks.py same_raw <raw episode A> <raw episode B>
        recorded actions and states of two raw episodes are identical (options off = baseline, W2a-5)
"""
import json, sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "scripts"))
FPS = 15


def e_pixels(windows, raws):
    from PIL import Image
    import fovea
    import rby1_format as R
    from export_keyboard_episode import rby1_frames
    cfg = fovea.load(windows)
    for raw in map(Path, raws):
        m = json.loads((raw / "episode.json").read_text())
        a = dict(np.load(raw / "trajectory.npz"))
        features, n, frames, info = rby1_frames(raw, m, a, cfg)
        assert features["observation.images.fovea"]["shape"] == (fovea.SIZE, fovea.SIZE, 3)
        win = fovea.window_for(cfg, m["task"])
        obs_idx, _ = R.resample_indices(len(a["observation.state"]), m["fps"])
        worst = 0
        for j, f in enumerate(frames()):
            if j not in (0, n // 2, n - 1):
                continue
            with Image.open(raw / "first_person" / f"{obs_idx[j]:06d}.png") as im:
                ref = fovea.fovea_image(np.asarray(im.convert("RGB")), win)
            worst = max(worst, int(np.abs(f["observation.images.fovea"].astype(int) - ref.astype(int)).max()))
            assert np.array_equal(f["observation.images.front"], np.asarray(Image.open(raw / "first_person" / f"{obs_idx[j]:06d}.png").convert("RGB")))
        print(f"{m['task']} {raw.name}: window {win} box {fovea.box(win)}, max pixel difference {worst}")
        assert worst == 0, "export and evaluator fovea differ"
    print("e_pixels OK")


def e_numbers(new, base):
    import pandas as pd
    a = pd.read_parquet(Path(new) / "data").sort_values("index")
    b = pd.read_parquet(Path(base) / "data").sort_values("index")
    assert len(a) == len(b), (len(a), len(b))
    for k in ("action", "observation.state"):
        assert np.array_equal(np.stack(a[k].to_numpy()), np.stack(b[k].to_numpy())), k
    assert np.array_equal(a["episode_index"].to_numpy(), b["episode_index"].to_numpy())
    info = json.loads((Path(new) / "meta/info.json").read_text())
    cams = sorted(k for k, f in info["features"].items() if f["dtype"] == "video")
    assert "observation.images.fovea" in cams and len(cams) == 4, cams
    print(f"e_numbers OK: {len(a)} frames, {a['episode_index'].nunique()} episodes equal; image streams {cams}")


def takeover(rawroot, joint_speed=0.8):
    rawroot = Path(rawroot)
    rows = [json.loads(l) for l in (rawroot / "oracle_attempts.jsonl").read_text().splitlines()]
    kinds, bad = {}, 0
    for r in rows:
        tk = r.get("takeover")
        assert tk is not None, "not a takeover collection"
        if not r["saved"]:
            continue
        kinds[tk["kind"]] = kinds.get(tk["kind"], 0) + 1
        ep = rawroot / r["raw"]
        m = json.loads((ep / "episode.json").read_text())
        a = np.load(ep / "trajectory.npz")
        t0 = float(a["observation.sim_time"][0, 0])
        arms = [i for i, n in enumerate(m["joint_names"]) if "arm" in n]
        step = float(np.abs(a["action"][0][arms] - np.asarray(tk["last_policy_target"])[arms]).max())
        ok = abs(t0 - tk["takeover_time_s"]) < 1e-3 and step <= joint_speed / FPS + 1e-4 and tk["policy_steps"] >= 2
        bad += not ok
        print(f"{r['raw']} seed {r['seed']} {tk['kind']:8s} {tk['object_name']:14s} policy steps {tk['policy_steps']:4d} "
              f"first recorded time {t0:6.2f} s (takeover {tk['takeover_time_s']:6.2f} s), first action - last policy target {step:.4f} rad, "
              f"{r['frames']} frames {'OK' if ok else 'BAD'}")
    dropped = {}
    for r in rows:
        if not r["saved"]:
            dropped[r["failure_stage"]] = dropped.get(r["failure_stage"], 0) + 1
    print(f"saved by kind {kinds}; not saved {dropped}; attempts {len(rows)}")
    assert bad == 0, f"{bad} episodes fail the takeover checks"
    print("takeover OK")


def same_raw(x, y):
    a, b = np.load(Path(x) / "trajectory.npz"), np.load(Path(y) / "trajectory.npz")
    for k in ("action", "observation.state"):
        assert a[k].shape == b[k].shape and np.array_equal(a[k], b[k]), (k, a[k].shape, b[k].shape)
    print(f"same_raw OK: {len(a['action'])} frames, actions and states identical")


if __name__ == "__main__":
    cmd = sys.argv[1] if len(sys.argv) > 1 else ""
    if cmd == "e_pixels":
        e_pixels(sys.argv[2], sys.argv[3:])
    elif cmd == "e_numbers":
        e_numbers(sys.argv[2], sys.argv[3])
    elif cmd == "takeover":
        takeover(sys.argv[2], *(float(v) for v in sys.argv[3:4]))
    elif cmd == "same_raw":
        same_raw(sys.argv[2], sys.argv[3])
    else:
        sys.exit(__doc__)

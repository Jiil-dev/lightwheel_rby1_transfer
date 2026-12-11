"""Checks behind r2_test.sh (plan addendum R2, wave 2b). Each prints what it measured and exits non-zero on failure.

  r2_checks.py readout <readout folder> [--max-dtype-mm 3.0]          # files of the fit, premise 1, number-format sensitivity
  r2_checks.py hdata <H task dataset> <E task dataset> <readout folder>   # H data = E data + four numbers (CPU)
  r2_checks.py merged <H merged dataset> <E merged dataset>
  r2_checks.py policy <pretrained_model> <raw episode> <windows json>  # no simulator, GPU ~3 GB: select_action with
                                                                       # noise=None equals the old call; zero noise is deterministic
  r2_checks.py h_eval <evaluation folder>/<task> <task>                # an evaluation made with the object readout
  r2_checks.py e_eval <evaluation folder>/<task> <reference folder>/<task> seeded|zero   # E model through the round-2 evaluator
"""
import json
import re
import sys
from pathlib import Path

import numpy as np

import object_readout as OR

STATE = "observation.state"
# Natural run-to-run spread of the FIRST predicted chunk (arm joints, rad) between the three baseline evaluations,
# same model and seed, 50 seeds x T2 T3 T7 T10 (measured 12-04): first step median 0.006-0.011, max 0.020;
# whole chunk median 0.02-0.13, max 0.88. The simulator's images are not bit-reproducible, so equality cannot be asked.
STEP0_LIMIT = 0.04
CHUNK_LIMIT = 0.5


def fail(msg):
    sys.exit(f"FAIL: {msg}")


def same_stats(a, b, what, rel=0.01, abs_mean=2e-3, abs_sd=5e-3):
    """Two sets of normalisation statistics (mean, sd) agree: each difference <= rel * sd + an absolute allowance.
    The allowance is LeRobot's own rounding: it averages float32 frames episode by episode, so for a joint that
    hardly moves E's stored statistics differ from an exact computation by up to 5e-4 in the mean and 4e-3 in the
    sd (measured on E's T3 set, 12-04). A swapped or wrongly recomputed column differs by 0.1 or more."""
    am, asd, bm, bsd = (np.asarray(x, dtype=np.float64) for x in (a[0], a[1], b[0], b[1]))
    dm, ds = np.abs(am - bm), np.abs(asd - bsd)
    if (dm > rel * bsd + abs_mean).any() or (ds > rel * bsd + abs_sd).any():
        fail(f"{what}: means differ by up to {dm.max():.4f}, standard deviations by up to {ds.max():.4f}")
    return f"{what}: means within {dm.max():.1e}, standard deviations within {ds.max():.1e}"


def readout(folder, max_dtype_mm):
    folder = Path(folder)
    rd = OR.Readout(folder)
    summary = json.loads((folder / "summary.json").read_text())
    loo = json.loads((folder / OR.LOO_FILE).read_text())
    want = {(t, o[1]) for t, objs in OR.OBJECTS.items() for o in objs}
    got = {(t, o["name"]) for t, objs in rd.objects.items() for o in objs}
    if got != want:
        fail(f"objects in the file {sorted(got)} != {sorted(want)}")
    worst = 0.0
    print(f"{'object':22s} slot  ridge  loo median  p90   max (cm)   weights")
    for t, objs in rd.objects.items():
        for o in objs:
            e = o["loo_error_cm"]
            worst = max(worst, e["median"])
            if o["W"].ndim != 2 or o["W"].shape[1] != 2 or o["b"].shape != (2,) or not np.isfinite(o["W"]).all():
                fail(f"{t} {o['name']}: weights {o['W'].shape}, {o['b'].shape}")
            print(f"{t + '|' + o['name']:22s} {o['slot']:4d}  {o['lam']:5.3f}  {e['median']:10.2f}  {e['p90']:4.2f}  {e['max']:4.2f}       {o['W'].shape}")
        if sorted(loo.get(t, {})) != sorted(d.name for d, _ in OR.baseline_demos(Path.home() / "datasets/vla_lab", t)):
            fail(f"{t}: the leave-one-out file does not hold exactly the saved baseline demonstrations")
        V = np.array(list(loo[t].values()))
        used = sorted(2 * o["slot"] + k for o in objs for k in (0, 1))
        if V.shape != (50, 2 * OR.SLOTS) or np.abs(V).max() > OR.CLIP_M + 1e-9 or np.abs(np.delete(V, used, axis=1)).max(initial=0) != 0:
            fail(f"{t}: leave-one-out values {V.shape}, max {np.abs(V).max()}")
        if (V[:, used].std(0) < 0.003).any():
            fail(f"{t}: a position input hardly varies over the 50 demonstrations (sd {V[:, used].std(0)})")
    print(f"median leave-one-out error: worst object {worst:.2f} cm (premise 1: every object <= {OR.PREMISE_CM} cm; the plan's earlier measurement: 0.44-1.10 cm)")
    if not summary["premise_ok"] or worst > OR.PREMISE_CM:
        fail("premise 1 (plan R2 section 7): H is not run")
    if not 0.3 <= worst <= 1.2:
        print("NOTE: outside the range measured for the plan; write the table into the runbook")
    log = (folder / "fit.log").read_text() if (folder / "fit.log").exists() else ""
    m = re.search(r"DTYPE CHECK .*median ([0-9.]+) mm, max ([0-9.]+) mm", log)
    if m:   # information only (implementation note 10): float32 changes the tokens as much as a different scene does
        print(f"number-format sensitivity (vision tower bfloat16 vs float32, information only): median {m.group(1)} mm, max {m.group(2)} mm")
    pc = folder / "pixel_check.log"
    mp = re.search(r"PIXEL CHECK: .* median ([0-9.]+) mm, max ([0-9.]+) mm", pc.read_text()) if pc.exists() else None
    if not mp:
        fail(f"no PIXEL CHECK line in {pc} (vla_lab/exp/r2_pixel_check.py <readout folder> | tee {pc})")
    print(f"image-noise sensitivity (+-1 gray level): median {mp.group(1)} mm, max {mp.group(2)} mm (limit: median {max_dtype_mm} mm)")
    if float(mp.group(1)) > max_dtype_mm:
        fail(f"the readout moves by more than {max_dtype_mm} mm under one gray level of image noise")


def table(root):
    import pandas as pd
    df = pd.concat([pd.read_parquet(f) for f in sorted((Path(root) / "data").glob("*/*.parquet"))]).sort_values("index").reset_index(drop=True)
    return df


def hdata(h, e, folder):
    h, e = Path(h), Path(e)
    hi, ei = (json.loads((x / "meta/info.json").read_text()) for x in (h, e))
    task = json.loads((h / "meta/keyboard_collection.json").read_text())["task"]
    if hi["features"][STATE]["shape"] != [20] or hi["features"][STATE]["names"][-4:] != OR.STATE_NAMES:
        fail(f"{h}: state feature {hi['features'][STATE]}")
    for k in ("total_episodes", "total_frames", "fps"):
        if hi[k] != ei[k]:
            fail(f"{h}: {k} {hi[k]} != {ei[k]}")
    H, E = table(h), table(e)
    sh, se = np.stack(H[STATE].to_numpy()), np.stack(E[STATE].to_numpy())
    if sh.shape != (len(E), 20) or not np.array_equal(sh[:, :16], se):
        fail(f"{h}: the first 16 state numbers differ from {e}")
    for col in ("action", "episode_index", "frame_index", "timestamp", "task_index"):
        if not np.array_equal(np.stack(H[col].to_numpy()), np.stack(E[col].to_numpy())):
            fail(f"{h}: column {col} differs from {e}")
    loo = json.loads((Path(folder) / OR.LOO_FILE).read_text()).get(task, {})
    manifest = {m["episode_index"]: Path(m["raw_directory"]).name for m in json.loads((h / "meta/keyboard_episodes.json").read_text())}
    for ep, rows in H.groupby("episode_index"):
        x = np.stack(rows[STATE].to_numpy())[:, 16:]
        want = np.asarray(loo[manifest[ep]], np.float32) if task in OR.OBJECTS else np.zeros(4, np.float32)
        if not (x == x[0]).all() or not np.array_equal(x[0], want):
            fail(f"{h}: episode {ep} holds {x[0]}, expected {want} for the whole episode")
    stats, es = (json.loads((x / "meta/stats.json").read_text())[STATE] for x in (h, e))
    if len(stats["mean"]) != 20:
        fail(f"{h}: dataset statistics of the state hold {len(stats['mean'])} numbers")
    note = same_stats((stats["mean"][:16], stats["std"][:16]), (es["mean"], es["std"]), "statistics of the first 16 numbers vs E's")
    used = sorted(16 + 2 * o[0] + k for o in OR.OBJECTS.get(task, []) for k in (0, 1))
    rest = [i for i in range(16, 20) if i not in used]
    if np.abs(np.asarray(stats["mean"])[rest]).max(initial=0) > 1e-9 or np.abs(np.asarray(stats["std"])[rest]).max(initial=0) > 1e-9:
        fail(f"{h}: statistics of an unused extra number are not zero")
    if used:
        note += "; " + same_stats((np.asarray(stats["mean"])[used], np.asarray(stats["std"])[used]), (sh[:, used].astype(np.float64).mean(0), sh[:, used].astype(np.float64).std(0)),
                                  "statistics of the extra numbers vs the data", rel=0.02, abs_mean=2e-4, abs_sd=2e-4)
    vh, ve = (sorted(p.relative_to(x) for p in (x / "videos").rglob("*.mp4")) for x in (h, e))
    if vh != ve or any((h / p).stat().st_size != (e / p).stat().st_size for p in vh):
        fail(f"{h}: video files differ from {e}")
    print(f"{task}: {hi['total_episodes']} episodes, {hi['total_frames']} frames; first 16 state numbers, actions and videos equal E's; "
          f"extra numbers sd {np.round(sh[:, 16:].std(0) * 100, 2).tolist()} cm\n  {note}")


def merged(h, e):
    hi, ei = (json.loads((Path(x) / "meta/info.json").read_text()) for x in (h, e))
    hs, es = (json.loads((Path(x) / "meta/stats.json").read_text())[STATE] for x in (h, e))
    if hi["features"][STATE]["shape"] != [20] or len(hs["mean"]) != 20:
        fail(f"{h}: state {hi['features'][STATE]['shape']}, statistics of {len(hs['mean'])} numbers")
    for k in ("total_episodes", "total_frames", "total_tasks"):
        if hi[k] != ei[k]:
            fail(f"{h}: {k} {hi[k]} != {ei[k]}")
    print("  " + same_stats((hs["mean"][:16], hs["std"][:16]), (es["mean"], es["std"]), "statistics of the first 16 numbers vs E's merged set"))
    if set(hi["features"]) != set(ei["features"]):
        fail(f"{h}: features {sorted(set(hi['features']) ^ set(ei['features']))} differ from E's")
    print(f"merged: {hi['total_episodes']} episodes, {hi['total_frames']} frames, state 20-D; extra numbers mean "
          f"{np.round(np.array(hs['mean'][16:]) * 100, 2).tolist()} cm, sd {np.round(np.array(hs['std'][16:]) * 100, 2).tolist()} cm")
    if min(hs["std"][16:]) < 1e-3:
        fail("an extra state number has (almost) no spread in the merged data: its normalisation would blow up")


def policy_check(model, raw, windows):
    """The only changed call of the evaluator: select_action(batch, noise=...). No simulator."""
    import torch
    from PIL import Image
    from lerobot.policies.factory import make_pre_post_processors
    from lerobot.policies.smolvla.modeling_smolvla import SmolVLAPolicy
    import fovea
    import rby1_format as R

    raw = Path(raw)
    pol = SmolVLAPolicy.from_pretrained(str(model))
    pol.to("cuda").eval()
    pre, post = make_pre_post_processors(pol.config, pretrained_path=str(model), preprocessor_overrides={"device_processor": {"device": "cuda"}})
    z = np.load(raw / "trajectory.npz")
    names = json.loads((raw / "episode.json").read_text())["joint_names"]
    task = "T" + str(int(re.search(r"/T(\d+)/", str(raw)).group(1)))
    imgs = {key: np.asarray(Image.open(raw / cam / "000000.png").convert("RGB")) for cam, key in R.CAMERA_KEYS.items()}
    batch = {STATE: torch.from_numpy(R.state16(z["observation.state"][:1], names)).float(), "task": ["pick the object"]}
    for key, im in imgs.items():
        batch[f"observation.images.{key}"] = torch.from_numpy(np.ascontiguousarray(im)).permute(2, 0, 1).float()[None] / 255.0
    front = imgs[R.CAMERA_KEYS["first_person"]]
    batch[f"observation.images.{fovea.KEY}"] = torch.from_numpy(fovea.fovea_image(front, fovea.window_for(fovea.load(windows), task))).permute(2, 0, 1).float()[None] / 255.0

    def chunk(seed, **kw):
        pol.reset()
        torch.manual_seed(seed)
        with torch.inference_mode():
            b = pre(dict(batch))
            return np.stack([post(pol.select_action(b, **kw)).float().cpu().numpy().reshape(-1) for _ in range(pol.config.n_action_steps)])

    zero = torch.zeros((1, pol.config.chunk_size, pol.config.max_action_dim), dtype=torch.float32, device="cuda")
    old, new, other = chunk(7), chunk(7, noise=None), chunk(8)
    z1, z2 = chunk(7, noise=zero), chunk(8, noise=zero)
    print(f"seeded: old call vs noise=None, same seed: max |diff| {np.abs(old - new).max():.2e}; another seed: {np.abs(old - other)[:, :14].max():.4f} rad")
    print(f"zero noise: two different seeds: max |diff| {np.abs(z1 - z2).max():.2e}; zero vs seeded: {np.abs(z1 - old)[:, :14].max():.4f} rad")
    if not np.array_equal(old, new):
        fail("select_action(batch, noise=None) differs from select_action(batch)")
    if np.abs(old - other)[:, :14].max() < 1e-4:
        fail("the start noise has no effect on the prediction: the check does not test anything")
    if not np.array_equal(z1, z2):
        fail("with zero start noise the prediction still depends on the random seed")
    if np.abs(z1 - old)[:, :14].max() < 1e-4:
        fail("zero start noise gives the seeded prediction: the option has no effect")


def h_eval(folder, task):
    folder = Path(folder)
    s = json.loads((folder / "summary.json").read_text())
    if not s.get("object_readout") or s.get("state_dim") != 20:
        fail(f"{folder}: summary says object_readout {s.get('object_readout')}, state_dim {s.get('state_dim')}")
    rd = OR.Readout(Path(s["policy_path"]))
    files = sorted(folder.glob("episode_seed*.npz"))
    if not files:
        fail(f"{folder}: no episodes")
    for f in files:
        z = np.load(f)
        if "object_readout" not in z.files:
            fail(f"{f}: no object_readout")
        v = z["object_readout"]
        used = sorted(2 * o["slot"] + k for o in rd.objects.get(task, []) for k in (0, 1))
        if v.shape != (2 * OR.SLOTS,) or np.abs(v).max() > OR.CLIP_M + 1e-6 or np.abs(np.delete(v, used)).max(initial=0) != 0:
            fail(f"{f}: object_readout {v}")
        if used and not np.abs(v[used]).min() > 0:
            fail(f"{f}: a used position input is exactly zero ({v})")
        row = json.loads(str(z["trace"][0]))
        for o in rd.objects.get(task, []):
            pred = np.asarray(o["centre"]) + v[2 * o["slot"]:2 * o["slot"] + 2]
            name = next((n for n in [o["name"]] + list(o["layout_names"]) if n in row), None)
            if name is None:
                continue
            d = (pred - np.asarray(row[name][:2])) * 100
            note = "" if np.hypot(*d) < 6 else "   <-- WARN: more than 6 cm (look at the frame; a clipped value or a wrong window)"
            print(f"{f.name}: {o['name']}: readout ({pred[0]:.3f}, {pred[1]:.3f}) - recorded centre at step 0 = ({d[0]:+.1f}, {d[1]:+.1f}) cm{note}")
    print(f"{folder}: {len(files)} episodes with the object readout in the state (20-D), values within +-{OR.CLIP_M * 100:.0f} cm")


def e_eval(folder, ref, mode):
    folder, ref = Path(folder), Path(ref)
    s = json.loads((folder / "summary.json").read_text())
    if s.get("noise") != mode or s.get("object_readout") or s.get("state_dim") != 16:
        fail(f"{folder}: summary says noise {s.get('noise')}, object_readout {s.get('object_readout')}, state_dim {s.get('state_dim')}")
    for f in sorted(folder.glob("episode_seed*.npz")):
        a, b = np.load(f)["actions"][:50, :14], np.load(ref / f.name)["actions"][:50, :14]
        n = min(len(a), len(b))
        d0, d = float(np.abs(a[0] - b[0]).max()), float(np.abs(a[:n] - b[:n]).max())
        print(f"{f.name}: first chunk vs {ref.parent.name} (arm joints): first step {d0:.4f} rad, whole chunk {d:.4f} rad")
        if mode == "seeded" and (d0 > STEP0_LIMIT or d > CHUNK_LIMIT):
            fail(f"more than the run-to-run spread of the old evaluator (first step {STEP0_LIMIT}, chunk {CHUNK_LIMIT} rad)")
        if mode == "zero" and d > 1.5:
            fail("zero start noise gives a wildly different first chunk")
    print(f"{folder}: noise {mode}, state 16-D; " + ("first chunks within the run-to-run spread of the old evaluator"
                                                      if mode == "seeded" else "zero start noise ran (differences above are informative)"))


if __name__ == "__main__":
    cmd, args = (sys.argv[1] if len(sys.argv) > 1 else ""), sys.argv[2:]
    if cmd == "readout" and args:
        readout(args[0], float(args[2]) if len(args) > 2 and args[1] == "--max-dtype-mm" else 3.0)
    elif cmd == "hdata" and len(args) == 3:
        hdata(*args)
    elif cmd == "merged" and len(args) == 2:
        merged(*args)
    elif cmd == "policy" and len(args) == 3:
        policy_check(*args)
    elif cmd == "h_eval" and len(args) == 2:
        h_eval(*args)
    elif cmd == "e_eval" and len(args) == 3 and args[2] in ("seeded", "zero"):
        e_eval(*args)
    else:
        sys.exit(__doc__)

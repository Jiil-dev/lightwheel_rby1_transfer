"""Object position read from the policy's own frozen vision tokens (team 07, round 2, experiment H).

The position (x, y on the table, robot frame) of the object a task grasps is read from the START frame of
the front camera: a fixed window around the object's usual place (scripts/fovea.py, the same crop as the
policy's fourth image) goes through the frozen vision encoder + connector of SmolVLA (64 tokens x 960),
and a linear ridge regression maps the tokens to the position. The value given to the policy is the
deviation from the object's mean position in the training demonstrations, in metres:

    observation.state[16:18] = (dx, dy) of the task's first grasped object      (slot 0)
    observation.state[18:20] = (dx, dy) of T10's second can, tomato_sauce       (slot 1; zero elsewhere)
    T4, T5, T6 grasp no object: all four are zero.

It is computed once per episode, from the first frame, and held (the readout was validated on start frames
only, where the hand does not hide the object). The same functions serve the fit (training demonstrations
only), the dataset conversion (add_state_readout.py) and the evaluator (eval_smolvla.py), so all three
compute identical values for a given frame.

Fit (labels: the layout recorded at reset of each baseline training demonstration, seeds 0-49):

  ./run_python.sh vla_lab/scripts/object_readout.py fit --policy <pretrained_model> \
      --windows vla_lab/exp/fovea_windows.json --data-root ~/datasets/vla_lab --out <folder>

writes <folder>/object_readout.npz (weights; travels in the model folder like fovea_windows.json),
<folder>/object_readout_loo.json (per demonstration: the value predicted WITHOUT that demonstration, used as
its training input so that training inputs carry the same error as evaluation inputs) and summary.json.
The vision encoder is frozen in all our trainings (freeze_vision_encoder, train_expert_only), so the tokens
of any of our models are those of lerobot/smolvla_base.
"""
import argparse
import json
import sys
from pathlib import Path

import numpy as np

FILE = "object_readout.npz"       # name inside a pretrained_model folder
LOO_FILE = "object_readout_loo.json"
SLOTS = 2
STATE_NAMES = ["object1_dx", "object1_dy", "object2_dx", "object2_dy"]
TOMATO_WINDOW = [479.5, 320.8, 160]   # T10 tomato_sauce in the front image (diagnosis/fovea_choice/choice.json)
# task -> [(slot, object name, names it can have in the recorded layout, window or None = the task's fovea window)]
OBJECTS = {
    "T1": [(0, "bowl", ("bowl",), None)],
    "T2": [(0, "bowl", ("bowl", "cookie_box"), None)],
    "T3": [(0, "ketchup", ("ketchup",), None)],
    "T7": [(0, "bowl", ("bowl",), None)],
    "T8": [(0, "middle_bowl", ("middle_bowl",), None)],
    "T9": [(0, "bowl", ("bowl",), None)],
    "T10": [(0, "alphabet_soup", ("alphabet_soup",), None), (1, "tomato_sauce", ("tomato_sauce",), TOMATO_WINDOW)],
}
LAMBDAS = (1e-3, 1e-2, 1e-1, 1.0)   # ridge strengths tried, relative to trace(K) / N (as diagnosis/zoom_probe.py)
PREMISE_CM = 1.2                    # plan R2 section 7, premise 1: median leave-one-out error of every object
CLIP_M = 0.06                       # values are clipped to +-6 cm (objects are placed within about +-4 cm of their mean):
                                    # a readout that fails on some frame cannot feed the policy an absurd position


def layout_xy(objects_robot_frame, names):
    """(x, y) of the first of `names` present in a recorded layout (initial_state.json: layout.objects_robot_frame)."""
    for n in names:
        if n in objects_robot_frame:
            return np.array([objects_robot_frame[n]["x"], objects_robot_frame[n]["y"]], dtype=np.float64)
    raise KeyError(f"none of {names} in the layout ({sorted(objects_robot_frame)})")


def tokens(policy, images):
    """List of (H, W, 3) uint8 images -> (N, 64 * 960) float32: the tokens the policy computes for an image
    input (resize with padding to the policy's input size, [-1, 1], vision encoder, connector). One image per
    forward pass, as in the evaluator, so that fit and evaluation run the identical computation."""
    import torch
    from lerobot.policies.smolvla.modeling_smolvla import resize_with_pad

    vw = policy.model.vlm_with_expert
    device = next(policy.parameters()).device
    size = policy.config.resize_imgs_with_padding
    out = []
    with torch.inference_mode():
        for im in images:
            x = torch.from_numpy(np.ascontiguousarray(im)).permute(2, 0, 1).float().div(255.0)[None].to(device)
            if size is not None:
                x = resize_with_pad(x, *size, pad_value=0)
            out.append(vw.embed_image(x * 2.0 - 1.0).float().flatten(1).cpu().numpy())
    return np.concatenate(out).astype(np.float32)


def fit_ridge(X, Y, floor=0.0):
    """Kernel ridge with leave-one-out predictions (same procedure as diagnosis/zoom_probe.py: features
    standardised over the N demonstrations, strength chosen by the median leave-one-out error).
    Returns dict(W, b, loo, lam, centre): prediction for new tokens x is x @ W + b (absolute x, y in metres);
    loo[i] is the prediction for demonstration i from the other N - 1.
    floor > 0 adds floor * |mean| to each feature's scale: features that vary less across scenes than that
    fraction of their size (number-format noise) then count less. 0 reproduces zoom_probe.py."""
    X = np.asarray(X, dtype=np.float64)
    Y = np.asarray(Y, dtype=np.float64)
    n = len(Y)
    mean = X.mean(0)
    scale = X.std(0) + 1e-6 + floor * np.abs(mean)
    Xs = (X - mean) / scale
    K = Xs @ Xs.T
    best = None
    for lam in LAMBDAS:
        reg = lam * np.trace(K) / n
        P = np.zeros_like(Y)
        for i in range(n):
            m = np.ones(n, bool)
            m[i] = False
            a = np.linalg.solve(K[np.ix_(m, m)] + reg * np.eye(n - 1), Y[m] - Y[m].mean(0))
            P[i] = K[i, m] @ a + Y[m].mean(0)
        err = float(np.median(np.hypot(*(P - Y).T)))
        if best is None or err < best[0]:
            best = (err, lam, reg, P)
    _, lam, reg, P = best
    a = np.linalg.solve(K + reg * np.eye(n), Y - Y.mean(0))
    W = (Xs.T @ a) / scale[:, None]                 # folds the standardisation into the weights
    b = Y.mean(0) - mean @ W
    return {"W": W, "b": b, "loo": P, "lam": lam, "centre": Y.mean(0)}


class Readout:
    """Loaded object_readout.npz: values(task, front image, policy) -> the four extra state numbers."""

    def __init__(self, path):
        path = Path(path)
        if path.is_dir():
            path = path / FILE
        z = np.load(path, allow_pickle=False)
        self.spec = json.loads(str(z["spec"]))
        self.objects = {}
        for o in self.spec["objects"]:
            key = f"{o['task']}|{o['name']}"
            self.objects.setdefault(o["task"], []).append(
                o | {"W": z[key + "|W"].astype(np.float64), "b": z[key + "|b"].astype(np.float64)})
        self.path = path

    def has(self, task):
        return task in self.objects

    def predict(self, obj, front, policy):
        """Absolute (x, y) of one object entry from a front image (H, W, 3) uint8."""
        import fovea
        tok = tokens(policy, [fovea.fovea_image(front, obj["window"])])[0].astype(np.float64)
        return tok @ obj["W"] + obj["b"]

    def values(self, task, front, policy):
        """(4,) float32: deviations (dx, dy) from the training mean position, per slot; zeros for a task
        without objects."""
        v = np.zeros(2 * SLOTS, dtype=np.float32)
        for o in self.objects.get(task, []):
            v[2 * o["slot"]:2 * o["slot"] + 2] = self.predict(o, front, policy) - np.asarray(o["centre"])
        return np.clip(v, -CLIP_M, CLIP_M)


def baseline_demos(data_root, task):
    """Saved baseline demonstrations of a task: [(raw folder, layout objects)], in collection order."""
    root = Path(data_root) / task / "oracle_raw"
    out = []
    for line in (root / "oracle_attempts.jsonl").read_text().splitlines():
        r = json.loads(line)
        if r["saved"]:
            d = root / r["raw"]
            out.append((d, json.loads((d / "initial_state.json").read_text())["layout"]["objects_robot_frame"]))
    return out


def front_png(raw, t=0):
    from PIL import Image
    with Image.open(Path(raw) / "first_person" / f"{t:06d}.png") as im:
        return np.asarray(im.convert("RGB"))


def fit_main(a):
    import torch
    from lerobot.policies.smolvla.modeling_smolvla import SmolVLAPolicy
    import fovea

    out = a.out.expanduser().resolve()
    if (out / FILE).exists():
        sys.exit(f"{out / FILE} exists; choose a new --out")
    out.mkdir(parents=True, exist_ok=True)
    win = fovea.load(a.windows.expanduser())
    policy = SmolVLAPolicy.from_pretrained(str(a.policy.expanduser()))
    policy.to(a.device).eval()
    arrays, spec, loo_values, rows, ok = {}, [], {}, [], True
    print(f"{'object':22s}  n  ridge  loo error median  p90   max (cm)   predict-the-mean median (cm)")
    for task, objs in OBJECTS.items():
        demos = baseline_demos(a.data_root.expanduser(), task)
        if len(demos) != a.expect:
            sys.exit(f"{task}: {len(demos)} saved baseline demonstrations, expected {a.expect}")
        fronts = [front_png(d) for d, _ in demos]
        loo_values[task] = {d.name: [0.0] * (2 * SLOTS) for d, _ in demos}
        for slot, name, layout_names, window in objs:
            window = list(window if window is not None else fovea.window_for(win, task))
            Y = np.stack([layout_xy(lay, layout_names) for _, lay in demos])
            X = tokens(policy, [fovea.fovea_image(f, window) for f in fronts])
            r = fit_ridge(X, Y, a.scale_floor)
            err = np.hypot(*(r["loo"] - Y).T) * 100
            base = np.hypot(*(Y - Y.mean(0)).T) * 100
            sigma = (r["loo"] - Y).std(0)
            key = f"{task}|{name}"
            arrays[key + "|W"] = r["W"].astype(np.float32)
            arrays[key + "|b"] = r["b"].astype(np.float64)
            spec.append({"task": task, "name": name, "slot": slot, "layout_names": list(layout_names), "window": window,
                         "centre": r["centre"].tolist(), "lam": r["lam"], "n": len(Y),
                         "loo_error_cm": {"median": float(np.median(err)), "p90": float(np.percentile(err, 90)), "max": float(err.max())},
                         "loo_residual_sd_m": sigma.tolist()})
            for (d, _), p in zip(demos, r["loo"]):
                v = np.clip(p - r["centre"], -CLIP_M, CLIP_M).tolist()
                loo_values[task][d.name][2 * slot:2 * slot + 2] = v
            rows.append((key, float(np.median(err))))
            ok &= float(np.median(err)) <= PREMISE_CM
            print(f"{key:22s} {len(Y):2d}  {r['lam']:5.3f}  {np.median(err):16.2f}  {np.percentile(err, 90):4.2f}  {err.max():4.2f}"
                  f"       {np.median(base):.2f}", flush=True)
            # the stored float32 weights must reproduce the fit on the training tokens
            chk = X.astype(np.float64) @ arrays[key + "|W"].astype(np.float64) + arrays[key + "|b"]
            full = X.astype(np.float64) @ r["W"] + r["b"]
            assert np.abs(chk - full).max() < 1e-4, (key, float(np.abs(chk - full).max()))
    meta = {"what": "ridge readout of object (x, y) from the frozen vision tokens of a fovea crop of the front start frame",
            "feature": "vlm_with_expert.embed_image of the crop (fovea.fovea_image -> resize_with_pad -> [-1, 1]), flattened",
            "labels": "layout.objects_robot_frame of the baseline training demonstrations (initial_state.json)",
            "policy": str(a.policy), "windows_file": str(a.windows), "state_names": STATE_NAMES, "clip_m": CLIP_M,
            "scale_floor": a.scale_floor, "objects": spec}
    np.savez(out / FILE, spec=json.dumps(meta), **arrays)
    (out / LOO_FILE).write_text(json.dumps(loo_values))
    (out / "summary.json").write_text(json.dumps(meta | {"premise_cm": PREMISE_CM, "premise_ok": bool(ok)}, indent=2))
    print(f"wrote {out / FILE}, {out / LOO_FILE}")
    print(f"PREMISE 1 {'PASS' if ok else 'FAIL'}: median leave-one-out error of every object <= {PREMISE_CM} cm "
          f"(worst {max(rows, key=lambda r: r[1])[0]} {max(r[1] for r in rows):.2f} cm)")
    if a.dtype_check:
        # How much does the readout move when the vision tower runs in float32 instead of its loaded dtype?
        # (another machine may round differently; this is the sensitivity, not an expected error)
        rd = Readout(out / FILE)
        vm = policy.model.vlm_with_expert.get_vlm_model()
        dt = vm.vision_model.dtype
        picks = [(t, front_png(baseline_demos(a.data_root.expanduser(), t)[k][0])) for t in OBJECTS for k in (0, 25)]
        before = [rd.values(t, f, policy) for t, f in picks]
        vm.vision_model.to(torch.float32); vm.connector.to(torch.float32)
        after = [rd.values(t, f, policy) for t, f in picks]
        vm.vision_model.to(dt); vm.connector.to(dt)
        d = np.abs(np.array(before) - np.array(after)) * 1000
        print(f"DTYPE CHECK ({dt} vs float32, {len(picks)} frames): readout moves by median {np.median(d[d > 0]) if (d > 0).any() else 0:.2f} mm, max {d.max():.2f} mm")
    sys.exit(0 if ok else 1)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = p.add_subparsers(dest="cmd", required=True)
    f = sub.add_parser("fit", help="fit the readout on the baseline training demonstrations")
    f.add_argument("--policy", type=Path, required=True, help="pretrained_model folder of any of our SmolVLA runs (frozen vision encoder)")
    f.add_argument("--windows", type=Path, required=True, help="fovea windows JSON (the E model's)")
    f.add_argument("--data-root", type=Path, required=True, help="baseline data root holding <task>/oracle_raw")
    f.add_argument("--out", type=Path, required=True)
    f.add_argument("--device", default="cuda", help="use the device type of the evaluation (default cuda)")
    f.add_argument("--expect", type=int, default=50, help="saved demonstrations per task (default 50)")
    f.add_argument("--scale-floor", type=float, default=0.0,
                   help="relative floor of the feature scale (default 0 = as zoom_probe.py); see fit_ridge")
    f.add_argument("--dtype-check", action="store_true", help="also report the readout's sensitivity to the vision tower's number format")
    a = p.parse_args()
    fit_main(a)

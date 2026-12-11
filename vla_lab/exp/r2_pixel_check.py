"""Readout move under realistic image differences (plan addendum R2, implementation note 10): +-1 gray level noise on the
front frame and a 1-pixel shift, 10 baseline start frames per task. Criterion: median move under the noise <= 3 mm.
  ./run_python.sh vla_lab/exp/r2_pixel_check.py <readout folder>      (GPU ~3 GB, 1 minute)"""
import sys
from pathlib import Path
import numpy as np, torch
REPO = Path.home() / "lightwheel_rby1_transfer"
sys.path[:0] = [str(REPO / "scripts"), str(REPO / "vla_lab/scripts")]
import object_readout as OR
from lerobot.policies.smolvla.modeling_smolvla import SmolVLAPolicy
E = Path.home() / "vla_lab_runs/expE_fovea/checkpoints/last/pretrained_model"
pol = SmolVLAPolicy.from_pretrained(str(E)); pol.to("cuda").eval()
rd = OR.Readout(sys.argv[1])
rng = np.random.default_rng(0)
data = Path.home() / "datasets/vla_lab"
allm = []
for t in OR.OBJECTS:
    demos = OR.baseline_demos(data, t)
    dn, ds = [], []
    for k in range(0, 50, 5):
        f = OR.front_png(demos[k][0])
        v0 = rd.values(t, f, pol)
        noisy = np.clip(f.astype(int) + rng.integers(-1, 2, f.shape), 0, 255).astype(np.uint8)
        shift = np.roll(f, 1, axis=1)
        dn.append(np.abs(rd.values(t, noisy, pol) - v0).max() * 1000); ds.append(np.abs(rd.values(t, shift, pol) - v0).max() * 1000)
    allm += dn
    print(f"{t:4s} +-1 gray noise: median {np.median(dn):5.2f} max {np.max(dn):5.2f} mm | 1-px shift: median {np.median(ds):5.2f} max {np.max(ds):5.2f} mm", flush=True)
m = float(np.median(allm))
print(f"PIXEL CHECK: +-1 gray noise moves the readout by median {m:.2f} mm, max {np.max(allm):.2f} mm (limit: median 3 mm) -> {'PASS' if m <= 3 else 'FAIL'}")
sys.exit(0 if m <= 3 else 1)

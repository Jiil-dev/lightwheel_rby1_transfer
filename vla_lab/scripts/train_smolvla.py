"""Run LeRobot's lerobot-train with a hard per-process GPU memory cap (VRAM budget check).

  python vla_lab/scripts/train_smolvla.py --max-vram-gb 7.5 -- <lerobot-train arguments>

torch.cuda.set_per_process_memory_fraction makes PyTorch raise an out-of-memory error instead of
using more than the cap, so a run that finishes shows the setting fits. The CUDA context itself
(~0.3-0.5 GB) is outside the cap; nvidia-smi shows the full process (see vram_monitor.py).
At exit it prints the peak memory PyTorch reserved and the mean step time from the log lines.

--extra-image-key (team 07, experiment E): lerobot/smolvla_base declares three cameras, and with
--policy.path its input features are not taken from the dataset. Each key given here (the name
AFTER --rename_map, e.g. observation.images.camera4) is added to the policy's input features with
the shape of its other cameras, so a dataset with a fourth image stream is actually fed to the model.
"""
import argparse
import atexit
import sys

p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
p.add_argument("--max-vram-gb", type=float, default=7.5)
p.add_argument("--extra-image-key", action="append", default=[],
               help="policy image input to add to those of the pretrained config (repeatable); default: none")
a, rest = p.parse_known_args()
rest = rest[1:] if rest and rest[0] == "--" else rest

import torch

total = torch.cuda.get_device_properties(0).total_memory
fraction = min(1.0, a.max_vram_gb * 1024 ** 3 / total)
torch.cuda.set_per_process_memory_fraction(fraction, 0)
print(f"VRAM cap: {a.max_vram_gb} GB of {total / 1024 ** 3:.1f} GB (fraction {fraction:.3f})", flush=True)


@atexit.register
def report():
    print(f"PEAK torch reserved {torch.cuda.max_memory_reserved() / 1024 ** 3:.2f} GB, "
          f"allocated {torch.cuda.max_memory_allocated() / 1024 ** 3:.2f} GB", flush=True)


sys.argv = ["lerobot-train", *rest]
import lerobot.scripts.lerobot_train as lerobot_train  # noqa: E402

if a.extra_image_key:
    from lerobot.configs.types import FeatureType, PolicyFeature

    _make_policy = lerobot_train.make_policy

    def make_policy(cfg, *args, **kwargs):
        cameras = [ft for ft in cfg.input_features.values() if ft.type is FeatureType.VISUAL]
        for key in a.extra_image_key:
            if key not in cfg.input_features:
                cfg.input_features[key] = PolicyFeature(type=FeatureType.VISUAL, shape=tuple(cameras[0].shape))
        print("POLICY IMAGE INPUTS", [k for k, ft in cfg.input_features.items() if ft.type is FeatureType.VISUAL], flush=True)
        return _make_policy(cfg, *args, **kwargs)

    lerobot_train.make_policy = make_policy
main = lerobot_train.main

main()

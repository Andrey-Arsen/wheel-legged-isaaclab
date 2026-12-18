"""Partial model loading: weights whose name and shape match are transferred, the rest are skipped.

Why this is needed. A model trained on flat ground (Flat) has the same actor as Rough:
the same 25 inputs and the same layers. The critic differs: on Rough it also sees the height map (216 inputs instead of 29).
A plain runner.load() fails with a shape error in that case. load_compatible transfers
the actor and its input normalizer, and leaves the critic new; it catches up during the first iterations.

Used in train.py (--init_from) and in play.py / play_keyboard.py (when the normal load fails).
"""

import torch


def load_compatible(runner, path: str, device: str = "cpu") -> None:
    """Load into runner.alg.policy every weight from the file `path` that matches by name and shape.

    The model_N.pt file is a dictionary; the network weights are in ckpt["model_state_dict"]
    (keys like "actor.0.weight", "critic.2.bias", "actor_obs_normalizer._mean", "std").
    """
    ckpt = torch.load(path, map_location=device, weights_only=False)
    src = ckpt["model_state_dict"]
    model = runner.alg.policy
    dst = model.state_dict()
    loaded, skipped = [], []
    # policy noise: old models store "std", new ones (noise_std_type="log") store "log_std" = ln(std).
    # Convert one into the other so that any model loads into any configuration.
    if "std" in src and "log_std" in dst and "log_std" not in src:
        src = dict(src)
        src["log_std"] = torch.log(src.pop("std").clamp(min=1e-3))
    elif "log_std" in src and "std" in dst and "std" not in src:
        src = dict(src)
        src["std"] = torch.exp(src.pop("log_std"))
    for k, v in src.items():
        if k in dst and dst[k].shape == v.shape:
            dst[k] = v
            loaded.append(k)
        else:
            skipped.append(k)
    model.load_state_dict(dst)
    groups = lambda keys: sorted({k.split(".")[0] for k in keys})  # noqa: E731
    print(f"[INFO] Partial load from {path}")
    print(f"[INFO]   transferred: {groups(loaded)}")
    print(f"[INFO]   skipped    : {groups(skipped) or '-'} (shapes differ -> trained from scratch)")

"""Shared helpers for the detection scripts."""

import os


def find_weights(cfg):
    """Locate trained weights, checking the stable copy first, then the run dir.

    Raises a clear error rather than letting Ultralytics try to download a
    model called 'best.pt' from the internet.
    """
    out_dir = cfg["output"]["dir"]
    weights_dir = os.path.join(out_dir, cfg["output"]["run_name"], "weights")
    for cand in (os.path.join(out_dir, "best.pt"),
                 os.path.join(weights_dir, "best.pt"),
                 os.path.join(weights_dir, "last.pt")):
        if os.path.exists(cand):
            return cand
    raise FileNotFoundError(
        f"No trained weights found in {out_dir} or {weights_dir}. Run src/train.py first."
    )

"""Section 5.2 diagnostics on a finished multi-seed run (keysel/run_phi_seed.py folder), at the GM poisons, k0 = 32.

Stages (each resumable, outputs in <run>/diag/):
  diverge   amplification kappa of a random parameter perturbation added to Alice at the START of epoch k (her
            state after the poison step of epoch k-1) and followed for WINDOW = 4 epochs (k .. k+3) of clean training,
            for every k of KS, at two sizes: consecutive points tile the training (4-7, 8-11, ..., 36-39).
            kappa_k(e) = ||theta'_e - pre_e|| / ||delta|| just before the poison step of epoch e
            (keysel/phi_diverge.perturbed_profile)                                  -> kappa_w4.json
  unroll    as diverge, but followed to the end of training (epoch 39, then the final parameters; not in the default
            list: queue preset diag_full)                                           -> kappa_full.json
  gapdiag   real / predicted gain of one re-centred step from the GM poisons at each radius of RADII, split into
            dynamics x curvature of J, plus the kink test at eps/32 (keysel/phi_gapdiag.py) -> gapdiag.json
  evenpart  even part of the real SGD map, one step and one epoch, at epoch 33 (keysel/phi_evenpart.py) -> even_part.json
  switches  ReLU switches at one state and along one epoch (keysel/phi_switches.py; SiLU runs: smooth control) -> switches.json
  split     dynamics error of the same re-centred steps split into propagation and kick residuals
            (keysel/phi_split.py; not in the default list: queue preset split)  -> split.json
The GM poisons are the run's poisons.pt; the four stages share them, so ReLU and SiLU twins of a seed (same keys,
same poison positions, same data order) are compared at the same point.
"""
import json
import time
from pathlib import Path

import torch

from .phi import set_deterministic
from .phi_diverge import make_delta, perturbed_profile
from .phi_evenpart import run_evenpart
from .phi_gapdiag import run_gapdiag
from .phi_split import run_split
from .phi_switches import run_switches
from .phi_transport import replay_from_run

KS = (4, 8, 12, 16, 20, 24, 28, 32, 36)
WINDOW = 4
SIZES = (("random", 0.145), ("random", 0.0145))
RADII = (1 / 2, 1 / 4, 1 / 8, 1 / 16, 1 / 32, 1 / 128, 1 / 512)
STAGES = ("diverge", "gapdiag", "evenpart", "switches")  # the default list; also "unroll"


def diverge(run, ks, device, log, window=WINDOW):
    """kappa from the start of each epoch k of ks, over `window` epochs (0: to the end of training); resumable."""
    set_deterministic()
    rp, P, _ = replay_from_run(run, device)
    f = run / "diag" / (f"kappa_w{window}.json" if window else "kappa_full.json")
    res = json.loads(f.read_text()) if f.exists() else {}
    for k in ks:
        for direction, norm in SIZES:
            key = f"k{k}_{direction}_{norm}"
            if key in res:
                continue
            t0 = time.time()
            delta = make_delta(rp, P, k - 1, direction, norm, seed=1000 + k)
            prof = perturbed_profile(rp, k - 1, delta, window)  # start(k-1) = start of epoch k; epochs k .. k+3
            kappa = {str(e): d / norm for e, d in prof.items()}
            res[key] = {"k": k, "direction": direction, "norm": norm, "window": window, "kappa": kappa,
                        "kappa_end": kappa["end"] if "end" in kappa else kappa[str(max(map(int, kappa)))], "sec": time.time() - t0}
            f.write_text(json.dumps(res, indent=1))
            log(f"[diag] kappa k={k} {direction} |delta|={norm}: " + " ".join(f"{e}:{v:.3g}" for e, v in kappa.items()))
    return res


def run_stage(run, stage, device="cuda", log=print, ks=KS, radii=RADII, k0=32, epoch=33):
    run = Path(run)
    cfg = json.loads((run / "config.json").read_text())
    out = run / "diag"
    out.mkdir(exist_ok=True)
    gm = run / "poisons.pt"
    if stage == "diverge":
        diverge(run, ks, device, log)
    elif stage == "unroll":
        diverge(run, ks, device, log, window=0)
    elif stage == "gapdiag":
        run_gapdiag(run, k0, radii=tuple(radii), eps=cfg["eps"] / 255, kink_epoch=epoch, device=device, log=log,
                    poisons_path=gm, out_dir=out, kink_radius=1 / 32 if 1 / 32 in radii else None)
    elif stage == "evenpart":
        run_evenpart(run, k0, epoch, device=device, log=log, poisons_path=gm, out_dir=out)
    elif stage == "split":
        run_split(run, k0, radii=tuple(radii), eps=cfg["eps"] / 255, poisons_path=gm, out_dir=out, device=device, log=log)
    elif stage == "switches":
        run_switches(run, k0, epoch, device=device, log=log, poisons_path=gm, out_dir=out)
    else:
        raise ValueError(f"unknown stage {stage!r}")


if __name__ == "__main__":
    import argparse
    ap = argparse.ArgumentParser()
    ap.add_argument("--run", required=True)
    ap.add_argument("--stage", required=True, choices=STAGES + ("unroll", "split"))
    a = ap.parse_args()
    run_stage(a.run, a.stage, device="cuda" if torch.cuda.is_available() else "cpu", log=lambda s: print(s, flush=True))

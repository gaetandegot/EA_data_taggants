"""Split the dynamics error of one re-centred GS step into its propagation and kick residuals (course article,
Appendix B notation; plain SGD only).

Reference poisons delta_bar (the GM poisons, trajectory theta_bar_k), candidate delta crafted at radius r as in
keysel/phi_gapdiag.py. With e_k = theta_k(delta) - theta_bar_k (Bob retrained with delta, run in lockstep),
  u_k(theta)   = -gamma_k [grad L_k^delta(theta) - grad L_k^delta_bar(theta)]          (kick, poison steps only)
  e_lin        : e_lin_{k+1} = M_k e_lin_k + u_k(theta_bar_k)                          (GS first-order model)
  R_kick_k     = u_k(theta_bar_k + e_k) - u_k(theta_bar_k)
  eps_kick     : eps_kick_{k+1} = M_k eps_kick_k + R_kick_k
  eps_prop     = e_N - e_lin_N - eps_kick_N
The error e - e_lin obeys eps_{k+1} = M_k eps_k + R_prop_k + R_kick_k (M_k linear), so eps_prop is exactly the
propagated sum of the propagation residuals R_prop_k = f_k(theta_bar_k + e_k; delta_bar) - f_k(theta_bar_k; delta_bar)
- M_k e_k, and
  dynamics factor q.e_N / q.e_lin = 1 + q.eps_prop / q.e_lin + q.eps_kick / q.e_lin.
Checks: q.e_lin = pred (adjoint identity) and the lockstep Bob ends where an independent replay of Bob ends.
Output: <run>/diag/split.json (resumable per radius).
"""
import json
import time
from pathlib import Path

import torch

from .phi import _load, batch_grad, epoch_plan, set_deterministic
from .phi_dyn import craft_B, keys_report
from .phi_metrics import cos
from .phi_recenter import adjoint_bob, bob_traj
from .phi_transport import replay_from_run


def lockstep(rp, k0, Xo, Xn):
    """Reference (Xo) and candidate (Xn) trajectories side by side, with e_lin and eps_kick by forward tangents.

    Returns (theta_bar_N, theta_N, e_lin_N, eps_kick_N, per-epoch profile just before each poison step)."""
    assert not rp.mom, "plain SGD only"
    pd = rp.pidx.to(rp.device)
    y_p = rp.ytr[pd]
    Xo, Xn = Xo.to(rp.device, rp.dtype), Xn.to(rp.device, rp.dtype)
    th = rp.start(k0 - 1)
    thn = th.clone()
    ev = torch.zeros_like(th)
    ek = torch.zeros_like(th)
    started, prof = False, {}
    for e in range(k0, rp.epochs):
        plan = epoch_plan(len(rp.Xf), rp.pidx, e, rp.seed, rp.bs)
        for j in range(len(plan)):
            lr_t = rp.lr_step(e, j)
            last = j == len(plan) - 1
            x, y = (Xo, y_p) if last else rp.batch(e, j, plan)  # batch of f_k(.; delta_bar)
            if last:
                d = thn - th
                ep = d - ev - ek
                prof[e] = {"norm_e": float(d.norm()), "norm_elin": float(ev.norm()), "norm_eps_kick": float(ek.norm()),
                           "norm_eps_prop": float(ep.norm()), "cos_e_elin": cos(d, ev) if started else None}
            if started:  # e = e_lin = eps = 0 before the first poison step
                ev = rp.tangent_step(th, ev, x, y, lr_t)
                ek = rp.tangent_step(th, ek, x, y, lr_t)
            if last:
                u_ref = -lr_t * (batch_grad(rp.model, th, Xn, y_p) - batch_grad(rp.model, th, Xo, y_p))
                ev = ev + u_ref
                if started:
                    u_new = -lr_t * (batch_grad(rp.model, thn, Xn, y_p) - batch_grad(rp.model, thn, Xo, y_p))
                    ek = ek + (u_new - u_ref)
                th, thn = rp.sgd(th, Xo, y_p, lr_t), rp.sgd(thn, Xn, y_p, lr_t)
                started = True
            else:
                th = rp.sgd(th, x, y, lr_t)
                thn = rp.sgd(thn, x, y, lr_t) if started else th.clone()
    return th, thn, ev, ek, prof


def split_one(rp, k0, X_cur, X_new, pred, thB, thN_ref, q, J0, kx, ky, log=print):
    th, thn, ev, ek, prof = lockstep(rp, k0, X_cur, X_new)
    eN = thn - th
    ep = eN - ev - ek
    dJ = keys_report(rp.model, thn, kx, ky)["ce"] - J0
    q_lin, q_e, q_k, q_p = (float(q @ v) for v in (ev, eN, ek, ep))
    out = {"pred": pred, "q_dot_elin": q_lin, "identity_rel_err": abs(q_lin - pred) / max(1e-12, abs(pred)),
           "q_dot_e": q_e, "q_dot_eps_kick": q_k, "q_dot_eps_prop": q_p, "dJ": dJ,
           "real_over_pred": dJ / pred, "dynamics_factor": q_e / q_lin, "curvature_factor": dJ / q_e,
           "kick_term": q_k / q_lin, "prop_term": q_p / q_lin,
           "norm_e": float(eN.norm()), "norm_elin": float(ev.norm()), "norm_eps_kick": float(ek.norm()),
           "norm_eps_prop": float(ep.norm()), "cos_eps_kick_eps_prop": cos(ek, ep),
           "ref_replay_dev": float((th - thB).norm()), "bob_replay_dev": float((thn - thN_ref).norm()),
           "per_epoch": {str(e): r for e, r in prof.items()}}
    log(f"[split] pred {pred:.4g} (q.e_lin {q_lin:.4g}, identity rel err {out['identity_rel_err']:.1e}); real q.e "
        f"{q_e:.4g}; replay dev ref {out['ref_replay_dev']:.1e} Bob {out['bob_replay_dev']:.1e}")
    log(f"[split] dynamics {out['dynamics_factor']:.4f} = 1 + prop {out['prop_term']:+.4f} + kick {out['kick_term']:+.4f}"
        f"; |e_lin| {out['norm_elin']:.3g} |eps_prop| {out['norm_eps_prop']:.3g} |eps_kick| {out['norm_eps_kick']:.3g}")
    return out


def run_split(run, k0=32, radii=(1 / 32, 1 / 128, 1 / 512), steps=120, eps=16 / 255, poisons_path=None,
              out_dir=None, device="cuda", log=print, dtype=torch.float32):
    set_deterministic()
    run = Path(run)
    rp, P, cfg = replay_from_run(run, device, dtype=dtype)
    kx, ky = P["keys"]
    kx, ky = kx.to(device, rp.dtype), ky.to(device)
    pd = rp.pidx.to(device)
    X, y = rp.Xf[pd].clone(), rp.ytr[pd]
    groups = [(P["key_of"] == k).nonzero().flatten().to(device) for k in range(len(ky))]
    out = Path(out_dir) if out_dir else run / "diag"
    out.mkdir(parents=True, exist_ok=True)
    X_cur = _load(Path(poisons_path) if poisons_path else run / "poisons.pt")["X_signed"].to(device, rp.dtype)
    tag = "" if dtype == torch.float32 else "_f64"
    res_f = out / f"split{tag}.json"
    res = json.loads(res_f.read_text()) if res_f.exists() else {}
    thB, starts, pres = bob_traj(rp, k0, X_cur)
    J0 = keys_report(rp.model, thB, kx, ky)["ce"]
    q = batch_grad(rp.model, thB, kx, ky)
    Pb = adjoint_bob(rp, k0, X_cur, q, starts, log, offload=True)
    for f in radii:
        if f"radius_{f}" in res:
            continue
        t1 = time.time()
        r = f * eps
        c = craft_B(rp, Pb, k0, X, y, groups, eps, steps, 1, tau=r / 2, gen=torch.Generator().manual_seed(7),
                    thetas=pres, delta0=X_cur - X, radius=r, log=log)
        X_new = (X + c["delta"]).clamp(0, 1)
        pred = sum(c["F_best"]) - sum(c["F_init"])
        thN_ref, _, _ = bob_traj(rp, k0, X_new, head=(starts[k0], pres[k0]))
        log(f"[split] radius {f}eps")
        o = split_one(rp, k0, X_cur, X_new, pred, thB, thN_ref, q, J0, kx, ky, log)
        o["sec"] = time.time() - t1
        res[f"radius_{f}"] = o
        res_f.write_text(json.dumps(res, indent=1))
    return res


if __name__ == "__main__":
    import argparse
    ap = argparse.ArgumentParser()
    ap.add_argument("--run", required=True)
    ap.add_argument("--k0", type=int, default=32)
    ap.add_argument("--radii", default="0.03125,0.0078125,0.001953125")
    ap.add_argument("--steps", type=int, default=120)
    ap.add_argument("--out-dir", default=None)
    ap.add_argument("--float64", action="store_true")
    a = ap.parse_args()
    run_split(a.run, a.k0, tuple(float(x) for x in a.radii.split(",")), steps=a.steps, out_dir=a.out_dir,
              device="cuda" if torch.cuda.is_available() else "cpu", log=lambda s: print(s, flush=True),
              dtype=torch.float64 if a.float64 else torch.float32)

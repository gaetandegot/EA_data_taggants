"""CPU tests of keysel.phi_split (propagation / kick split of the dynamics error), float64, tiny smooth net."""
import torch

from keysel.phi import batch_grad, epoch_plan
from keysel.phi_gapdiag import linear_response
from keysel.phi_recenter import bob_traj
from keysel.phi_split import lockstep
from tests.test_phi import D
from tests.test_phi_dyn import setup, signed_small


def candidate(Xo, size, seed=9):
    g = torch.Generator().manual_seed(seed)
    return (Xo + size * torch.randn(Xo.shape, generator=g, dtype=D)).clamp(0, 1)


def explicit_prop(rp, k0, Xo, Xn):
    """sum_k (M_{N-1}..M_{k+1}) R_prop_k with R_prop_k = f_k(th+e; Xo) - f_k(th; Xo) - M_k e computed explicitly."""
    pd = rp.pidx
    y_p = rp.ytr[pd]
    th = rp.start(k0 - 1)
    thn, ep, started = th.clone(), torch.zeros_like(th), False
    for e in range(k0, rp.epochs):
        plan = epoch_plan(len(rp.Xf), rp.pidx, e, rp.seed, rp.bs)
        for j in range(len(plan)):
            lr_t, last = rp.lr_step(e, j), j == len(plan) - 1
            x, y = (Xo, y_p) if last else rp.batch(e, j, plan)
            if started:
                d = thn - th
                Rp = rp.sgd(thn, x, y, lr_t) - rp.sgd(th, x, y, lr_t) - rp.tangent_step(th, d, x, y, lr_t)
                ep = rp.tangent_step(th, ep, x, y, lr_t) + Rp
            th, thn = rp.sgd(th, x, y, lr_t), rp.sgd(thn, Xn if last else x, y, lr_t)
            started = started or last
    return ep


def test_lockstep_matches_replays_and_split_is_exact(tmp_path):
    rp, kx, ky, final, q, X = setup(tmp_path)
    k0 = 1
    Xo = signed_small(X, 0.01)
    Xn = candidate(Xo, 1e-2)
    th, thn, ev, ek, prof = lockstep(rp, k0, Xo, Xn)
    thB, _, _ = bob_traj(rp, k0, Xo)
    thN, _, _ = bob_traj(rp, k0, Xn)
    assert float((th - thB).norm()) < 1e-12 and float((thn - thN).norm()) < 1e-12   # same two trainings
    _, ev_ref, _ = linear_response(rp, k0, Xo, Xn)
    assert float((ev - ev_ref).norm() / ev_ref.norm()) < 1e-10                      # same first-order model
    ep = (thn - th) - ev - ek
    ep_ref = explicit_prop(rp, k0, Xo, Xn)
    assert float((ep - ep_ref).norm() / ep_ref.norm()) < 1e-6                       # eps_prop = propagated R_prop
    assert float(ek.norm()) > 0 and float(ep.norm()) > 0
    assert set(prof) == set(range(k0, rp.epochs))


def test_residuals_are_second_order_on_smooth_net(tmp_path):
    """Smooth net: both residuals shrink like the step squared, so relative to e_lin they halve with the step."""
    rp, kx, ky, final, q, X = setup(tmp_path)
    k0 = 1
    Xo = signed_small(X, 0.01)
    rel = []
    for s in (1e-2, 5e-3):
        th, thn, ev, ek, _ = lockstep(rp, k0, Xo, Xo + s / 1e-2 * (candidate(Xo, 1e-2) - Xo))
        ep = (thn - th) - ev - ek
        rel.append((float(ek.norm() / ev.norm()), float(ep.norm() / ev.norm())))
    for a, b in zip(rel[0], rel[1]):
        assert abs(b / a - 0.5) < 0.05, rel

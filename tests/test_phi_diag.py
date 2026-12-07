"""CPU smoke test of keysel.phi_diag (section 5.2 diagnostics) on a tiny run_phi_seed run."""
import argparse
import json

import torch

import keysel.data as kd
import keysel.phi_transport as pt
from keysel import phi_diag, run_phi_seed
from tests.test_phi_seed import fake_data


def test_diag_stages_on_tiny_run(tmp_path, monkeypatch):
    data = fake_data()
    data_f = tmp_path / "data.pt"
    torch.save(data, data_f)
    monkeypatch.setattr(kd, "load_cifar100", lambda device="cpu", **k: torch.load(data_f, weights_only=False))
    for arch in ("tinycnn_gn", "tinysmooth_gn"):  # ReLU and smooth twins
        out = tmp_path / arch
        sets = [f"arch={arch}", "epochs=5", "n_keys=2", "per_key=6", "steps=2", "restarts=1", "k0s=2", "ablation=0"]
        for st in ("alice", "gm"):
            run_phi_seed.main(argparse.Namespace(out=str(out), seed=1, stage=st, data=str(data_f), set=sets))
        kw = dict(device="cpu", log=lambda m: None, ks=(1, 3), radii=(1 / 2, 1 / 32), k0=2, epoch=3)
        for st in phi_diag.STAGES + ("unroll",):
            phi_diag.run_stage(out, st, **kw)
        full = json.loads((out / "diag" / "kappa_full.json").read_text())
        assert list(full["k1_random_0.145"]["kappa"]) == ["1", "2", "3", "4", "end"]  # to the end of training
        assert full["k1_random_0.145"]["kappa_end"] == full["k1_random_0.145"]["kappa"]["end"]
        d = out / "diag"
        kap = json.loads((d / f"kappa_w{phi_diag.WINDOW}.json").read_text())
        assert {"k1_random_0.145", "k1_random_0.0145", "k3_random_0.145"} <= set(kap)
        assert list(kap["k1_random_0.145"]["kappa"]) == ["1", "2", "3", "4"]  # from the start of epoch 1, 4 epochs
        assert list(kap["k3_random_0.145"]["kappa"]) == ["3", "4"]  # cut at the last epoch (5 epochs here)
        g = json.loads((d / "gapdiag.json").read_text())
        assert {"radius_0.5", "radius_0.03125", "kink_span", "kink_poison_step"} <= set(g)
        mt = (d / "gapdiag.json").stat().st_mtime_ns
        phi_diag.run_stage(out, "gapdiag", **kw)  # resumable: nothing recomputed
        assert (d / "gapdiag.json").stat().st_mtime_ns == mt
        assert set(json.loads((d / "even_part.json").read_text())) >= {"poison_step", "span"}
        phi_diag.run_stage(out, "split", **kw)
        sp = json.loads((d / "split.json").read_text())
        assert set(sp) == {"radius_0.5", "radius_0.03125"}
        for r in sp.values():  # dynamics factor = 1 + prop + kick; both trainings reproduced by the lockstep replay
            assert abs(r["dynamics_factor"] - 1 - r["prop_term"] - r["kick_term"]) < 1e-4
            assert r["identity_rel_err"] < 1e-3 and r["ref_replay_dev"] < 1e-6 and r["bob_replay_dev"] < 1e-6
        assert (d / "switches.json").exists()  # ReLU and SiLU (smooth control)
        if arch == "tinycnn_gn":  # the status script reads the diagnostics (dashboard)
            import importlib.util
            spec = importlib.util.spec_from_file_location("phi_status", "scripts/phi_status.py")
            ps = importlib.util.module_from_spec(spec)
            spec.loader.exec_module(ps)
            res = ps.summary(1, out, "diag", False)["diag"]
            assert len(res["kappa"]) == 4 and set(res["gap"]) == {"0.5", "0.03125"} and res["switches"]
            stages, remaining = ps.diag_stages(out)
            assert [s["name"] for s in stages] == [f"diag_{s}" for s in phi_diag.STAGES] and remaining > 0

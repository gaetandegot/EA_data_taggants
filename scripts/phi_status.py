#!/usr/bin/env python3
"""Machine-readable state of one multi-seed phi run (scripts/queue_phi_seed.sh), as ONE JSON line on stdout.

    phi_status.py <run dir> [--relaunched]
    phi_status.py --none                 -> {"active": false, ...}

Consumed by the laptop watchdog through scripts/phi_tick.sh. Schema 2 (kind "phi"); the ImageNet supervisor runs use
schema 1 (scripts/run_status.py). Stdlib only (system python3): torch files are never opened, progress comes from the
logs and JSON files.
"""
import json
import os
import re
import socket
import subprocess
import sys
import time
from datetime import datetime
from pathlib import Path

SCHEMA = 2
MAX_FAILURES = 8
HERE = Path(__file__).resolve().parent
# rough GPU minutes, for the ETA only (tarse, RTX 4000 Ada, 10 keys x 50 images)
EST_MIN = {"alice": 15, "gm": 12, "ablation": 40, "ladder": {32: 40, 28: 48, 24: 58, 20: 65, 16: 78, 12: 92, 8: 105}}


def iso(ts):
    return datetime.fromtimestamp(ts).astimezone().isoformat(timespec="seconds") if ts else None


def read(p, default=None):
    try:
        return Path(p).read_text().strip()
    except OSError:
        return default


def jload(p):
    try:
        return json.loads(Path(p).read_text())
    except (OSError, ValueError):
        return None


def mtime(p):
    try:
        return os.path.getmtime(p)
    except OSError:
        return None


def tail(p, n=1):
    try:
        with open(p, "rb") as f:
            f.seek(0, 2)
            f.seek(max(0, f.tell() - 16384))
            lines = [l for l in f.read().decode("utf8", "replace").replace("\r", "\n").splitlines() if l.strip()]
        return lines[-n:]
    except OSError:
        return []


def count(p, pattern):
    try:
        return len(re.findall(pattern, Path(p).read_text(errors="replace"), re.M))
    except OSError:
        return 0


CURRENT = re.compile(r"\[recenter k0=\d+\] current poisons: hits \[([^\]]*)\] margins \[[^\]]*\] ce ([0-9.eE+-]+)")


def first_current(log):
    """(ce, hits, n) of the first 'current poisons' line of a ladder log = the GM starting point (later runs log the
    poisons they resume from)."""
    try:
        with open(log, errors="replace") as f:
            for line in f:
                m = CURRENT.search(line)
                if m:
                    h = [int(x) for x in m.group(1).split(",") if x.strip()]
                    return float(m.group(2)), sum(h), len(h)
    except OSError:
        pass
    return None


def window():
    try:
        out = subprocess.run([sys.executable, str(HERE / "gpu_window.py"), "status"], capture_output=True, text=True,
                             timeout=20).stdout.split()
        return {"state": out[0], "until": iso(int(out[1])), "seconds": int(out[2])}
    except Exception as e:  # noqa: BLE001
        return {"state": "unknown", "error": str(e)}


def gpu_mem():
    try:
        out = subprocess.run(["nvidia-smi", "--query-gpu=memory.used,utilization.gpu,memory.free",
                              "--format=csv,noheader,nounits"],
                             capture_output=True, text=True, timeout=20).stdout.split("\n")[0].split(",")
        return int(out[0]), int(out[1]), int(out[2])
    except Exception:  # noqa: BLE001
        return None, None, None


def queue_running(r):
    pid = read(r / "state" / "queue.pid")
    if not pid:
        return False
    try:
        cmd = Path(f"/proc/{int(pid)}/cmdline").read_bytes().decode(errors="replace")
    except (OSError, ValueError):
        return False
    return "queue_phi_seed" in cmd


def imagenet_cron():
    try:
        return "# data-taggants-supervisor" in subprocess.run(["crontab", "-l"], capture_output=True, text=True,
                                                               timeout=20).stdout
    except Exception:  # noqa: BLE001
        return None


PRESETS = {"labelfree": "label-free, 10 keys x 50, eps 16", "hard": "same-label, 20 keys x 25, eps 8",
           "select": "adjoint image selection (k0=32)",
           "select2": "normalised image selection (k0=32)",
           "deit_auto": "DeiT-tiny, same-label, 20 keys x 25, eps 8, lr search",
           "relu_auto": "fit-matched ReLU twin of the label-free run: lr search (0.1/0.2/0.4, train loss <= 0.25), GM, "
                        "4-iteration ladder at k0=32, section 5.2 diagnostics",
           "relu_auto_decide": "fit-matched ReLU twin (decides the shared lr): lr search, GM, ladder k0=32, diagnostics",
           "deit_auto_decide": "DeiT-tiny, same-label, 20 keys x 25, eps 8, lr search (decides)",
           "export": "export poisons to the shared folder", "robust": "robustness of ResNet poisons: shuffle / DeiT / both",
           "robust_deit": "robustness of DeiT poisons: shuffle / ResNet / both",
           "robust_spread": "robustness, poisons spread over the epoch (shuffled Bob, GM, from k0 and epoch 0)",
           "robust_same": "label-free run's same-label GM poisons, shuffled Bob: last batch vs spread",
           "robust_lf": "label-free run's GM (any-label) and ladder poisons, shuffled Bob",
           "budget": "data budget, DeiT-tiny, 10 keys x 50, k0=28",
           "budget_e16": "data budget, DeiT-tiny, 10 keys x 50, eps 16, GM + ladder at 2/5/10/25/50, k0=28",
           "budget100": "data budget, DeiT-tiny, 10 keys x 100 (merged poison step), GM at 50/75/100, k0=28", "hard_deit": "DeiT-tiny, same-label, 20 keys x 25, eps 8",
           "robust_white0": "label-free GM and ladder poisons from epoch 0, white-box Bob (Alice's init and order)",
           "real": "real-image targets (Witches' Brew), 10 targets x 50, eps 16, k0=28",
           "backdoor": "backdoor (Sleeper Agent), 1 source -> target, 250 poisons, eps 16, k0=28",
           "hard_mom": "SGD + momentum 0.9 (lr 0.01), same-label, 20 keys x 25, eps 8, k0=28",
           "avail": "availability poisoning, 2,500 poisons (5%), eps 8, k0=28 (J = -CE on 1,000 held-out test images)",
           "avail_ho": "availability, held-out acceptance: gradient from 4,000 test images, steps accepted on 1,000 others, "
                       "2,500 poisons, eps 8, k0=28",
           "avail_cls": "class-targeted availability: 5 classes, all 2,500 of their training images poisoned (5%), eps 8, "
                        "gradient from 200 of their test images, acceptance on 100, accuracy on the other 200, k0=28",
           "relu": "ReLU twin of the label-free run (ResNet18-GN, 10 keys x 50, eps 16): Alice, GM, 4-iteration ladder at k0=32",
           "diag": "section 5.2 diagnostics at the GM poisons, k0=32: amplification (4 epochs), real/predicted gain vs "
                   "radius, even part, ReLU switches",
           "diag_full": "amplification followed to the end of training (SiLU), from the start of epochs 4..36",
           "switches_rerun": "switch counter again (ReLU switches at one state and along one epoch; SiLU: smooth control)",
           "split": "dynamics error of one re-centred step split into propagation and kick residuals, 7 radii, k0=32",
           "avail_cls_any": "class-targeted availability: 5 classes, 2,500 poisons (5%) from ANY class, eps 8, "
                            "gradient from 200 of their test images, acceptance on 100, accuracy on the other 200, k0=28"}


def select_stages(r, job="select"):
    """Progress of keysel.phi_select on run r (k0=32); job select2 = with the normalised selections."""
    o = r / "select_k32"
    res = jload(o / "results.json") or {}
    log = r / f"{job}.log"
    if job == "select2":
        nb = sum(1 for k in ("aligned", "gainnorm") if k in res.get("bob", {}))
        n_al = count(log, r"\[select\] alignment epoch ")
        nf = (o / "scores_normalized.pt").exists()
        done = (r / "state" / "select2.done").exists()
        stages = [{"name": "select2", "done": done, "count": int(nf) + nb, "total": 3,
                   "text": f"normalised scores {'done' if nf else f'{n_al}/8 epochs'}, B + real Bob {nb}/2 sets",
                   "updated": iso(mtime(log))}]
        return stages, 0 if done else 35 * (1 - (int(nf) + nb) / 3)
    n_ep = count(log, r"\[select\] scored epoch ")
    nb = sum(1 for k in ("any", "same", "selected") if k in res.get("bob", {}))
    adj, sc = (o / "adjoint.pt").exists(), (o / "scores.pt").exists()
    stages = [{"name": "select", "done": bool(res.get("done")), "count": int(adj) + int(sc) + nb, "total": 5,
               "text": f"adjoint {'done' if adj else 'pending'}, scores {'done' if sc else f'{n_ep}/8 epochs'}, "
                       f"B + real Bob {nb}/3 sets", "updated": iso(mtime(log))}]
    remaining = 0 if res.get("done") else 50 * (1 - (int(adj) + int(sc) + nb) / 5)
    return stages, remaining


EPOCH_RE = r'^\{"epoch"'


def deit_auto_stages(r):
    """lr search (one Alice per candidate folder r/lr*) then the run in r/chosen."""
    cands = sorted(r.glob("lr*"), key=lambda p: float(p.name[2:]) if p.name[2:].replace(".", "").isdigit() else 0)
    ch = r / "chosen"
    lr = ch.resolve().name[2:] if ch.exists() else None
    txt = ", ".join(f"lr {c.name[2:]}: {count(c / 'R0' / 'log.jsonl', EPOCH_RE)}/40" for c in cands)
    search = {"name": "lr_search", "done": lr is not None, "count": int(lr is not None), "total": 1,
              "text": (f"chosen lr {lr} | " if lr else "") + (txt or "pending"), "updated": None}
    if lr is None:
        n = sum(count(c / "R0" / "log.jsonl", EPOCH_RE) for c in cands)
        return [search], 60 * (1 - n / 120) + 330, {}, {}, None
    stages, remaining, ab, cfg = run_stages(ch.resolve())
    if (ch.resolve() / "state" / "gm.done").exists() and not any(x in cfg.get("arch", "deit") for x in ("silu", "deit")):
        dst, drem = diag_stages(ch.resolve())  # relu_auto: the section 5.2 diagnostics after the ladder
        stages, remaining = stages + dst, remaining + drem
    return [search] + stages, remaining, ab, cfg, ch.resolve()


def robust_stages(r, preset="robust"):
    res = jload(r / "results.json") or {}
    k0s = res.get("k0s", [32, 28, 24])
    if preset == "robust_spread":  # GM only, from each k0 and from epoch 0
        vs, total = ["shuffle_spread"], 1 + len(set(k0s) | {0})
        what = f"clean + GM spread from {len(set(k0s) | {0})} starts"
    elif preset == "robust_lf":
        vs, total = ["shuffle"], 1 + 2 * len(k0s)
        what = f"clean + GM/ladder at {len(k0s)} k0"
    elif preset == "robust_same":
        vs, total = ["shuffle", "shuffle_spread"], 2 + len(k0s) + len(set(k0s) | {0})
        what = "GM last batch / spread, clean + each start"
    elif preset == "robust_white0":  # clean replay of Alice + GM + one ladder set per k0, all from epoch 0
        vs, total = ["white0"], 2 + len(k0s)
        what = f"Alice replay + GM + {len(k0s)} ladder sets, from epoch 0"
    else:
        vs, total = ["shuffle", "arch", "both"], 3 * (1 + 2 * len(k0s))
        what = f"3 variants x (clean + GM/ladder at {len(k0s)} k0)"
    n = sum(("clean" in res.get(v, {})) + sum(len(row) for row in res.get(v, {}).get("k0", {}).values()) for v in vs)
    done = (r / "state" / "all.done").exists()
    return [{"name": "robust", "done": done, "count": n, "total": total,
             "text": f"{n}/{total} trainings from scratch ({what})",
             "updated": iso(mtime(r / "robust.log"))}], 0 if done else {"robust_spread": 60, "robust_same": 75, "robust_lf": 45, "robust_white0": 120}.get(preset, 130) * (1 - n / total), res


def done_marker(preset):
    """Completion marker (in <run>/state) of a job of the chain, as in scripts/phi_tick.sh."""
    if preset in ("select", "select2", "export", "diag", "diag_full", "switches_rerun", "split") or re.fullmatch(r"ladder\d+(\+\d+)*", preset):
        return f"{preset}.done"
    if re.fullmatch(r"hardrep\d+", preset):
        return f"ladder{preset[7:]}.done"
    return "retry.done" if preset.endswith("_retry") else "all.done"


def preset_label(preset):
    if preset.endswith("_retry"):
        return preset_label(preset[:-6]) + " (retry of the stopped ladders)"
    if preset.startswith("budget_e16_"):
        return f"data budget, DeiT-tiny, 10 keys x 50, eps 16, GM + ladder at {preset[11:].replace('_', '/')}, k0=28"
    if re.fullmatch(r"ladder\d+(\+\d+)*", preset):
        return f"4-iteration ladder at k0={preset[6:].replace('+', ', ')} on the finished run (early windows)"
    if re.fullmatch(r"hardrep\d+", preset):
        return (f"hard same-label run rebuilt here (Alice + GM, checked against the exported poisons), then 4-iteration "
                f"ladder at k0={preset[7:]}")
    return PRESETS.get(preset, preset)


def budget_stages(r, preset="budget"):
    stages, _, _, cfg = run_stages(r)
    stages = [s for s in stages if s["name"] in ("alice", "gm")]
    res = jload(r / "budget" / "results.json") or {}
    base = preset.removesuffix("_retry")
    dflt = [int(b) for b in base[11:].split("_")] if base.startswith("budget_e16_") else [2, 5, 10, 25, 50]
    budgets = res.get("budgets", dflt)
    ng = len(res.get("gm", {}))
    stages.append({"name": "budget_gm", "done": bool(res.get("done")), "count": ng, "total": len(budgets),
                   "text": f"GM + real Bob at {ng}/{len(budgets)} budgets", "updated": iso(mtime(r / "budget_gm.log"))})
    rem = 0 if res.get("done") else 30
    lad = tuple(budgets) if cfg.get("eps") == 16 else (2, 5, 10)  # eps 16 runs: a ladder at every budget of the run
    for b in (lad if cfg.get("per_key", 50) <= 50 else ()):  # the 10 x 100 run is GM only
        h = jload(r / "e2" / "k28" / f"budget_b{b}" / "history.json") or {}
        acc = h.get("accepted", [])
        stop = h.get("stopped")
        pending = preset.endswith("_retry") and stop == "no radius improved"  # will be reopened with the smaller radii
        if pending and not (r / "state" / "retry.done").exists():
            stop = "no radius improved, retry with 2 smaller radii pending"
        else:
            pending = False
        e = {"name": f"budget_ladder_b{b}", "done": (bool(stop) and not pending) or len(acc) >= 4, "count": len(acc), "total": 4,
             "stopped": stop, "text": f"{len(acc)}/4 iterations" + (f", stopped ({stop})" if stop and len(acc) < 4 else ""), "updated": iso(mtime(r / f"budget_ladder_b{b}.log"))}
        if acc and "ce" in acc[-1]:
            e.update(ce=acc[-1]["ce"], hits=sum(acc[-1]["hits"]), n_keys=len(acc[-1]["hits"]),
                     min_margin=min(acc[-1]["margin"]))
        stages.append(e)
        rem += 0 if e["done"] else 60 * (4 - len(acc)) / 4
    return stages, rem, res, cfg


def run_stages(r):
    cfg = jload(r / "config.json") or {}
    epochs, n_keys, k0s = cfg.get("epochs", 40), cfg.get("n_keys", 10), list(cfg.get("k0s", [32, 28, 24]))
    k0s += sorted((int(p.parent.name[1:]) for p in (r / "e2").glob("k*/recenter_gm") if p.parent.name[1:].isdigit()
                   and int(p.parent.name[1:]) not in k0s), reverse=True)  # extra ladders (presets ladder<k>, hardrep<k>)
    iters = int(os.environ.get("ITERS", 4))
    st = r / "state"
    stages, remaining = [], 0.0

    # alice
    ep = count(r / "R0" / "log.jsonl", r'^\{"epoch"')
    done = (r / "R0" / "final.pt").exists() and (st / "alice.done").exists()
    stages.append({"name": "alice", "done": done, "count": ep, "total": epochs, "text": f"{ep}/{epochs} epochs",
                   "updated": iso(mtime(r / "R0" / "log.jsonl"))})
    remaining += 0 if done else EST_MIN["alice"] * (1 - ep / epochs)
    # gm
    k = count(r / "gm.log", r"^\[gm (any|target)\] key ")
    done = (st / "gm.done").exists()
    stages.append({"name": "gm", "done": done, "count": n_keys if done else k, "total": n_keys,
                   "text": f"{n_keys if done else k}/{n_keys} keys", "updated": iso(mtime(r / "gm.log"))})
    remaining += 0 if done else EST_MIN["gm"] * (1 - k / n_keys)
    # ablation
    ab = jload(r / "ablation" / "results.json") or {}
    kc = count(r / "ablation.log", r"^\[gm target\] key ")
    nk = sum(1 for row in ab.get("k0", {}).values() if len(row) >= 3)  # k0 with all three arms
    done = (st / "ablation.done").exists() and (st / "ablation3.done").exists()
    if cfg.get("pick") == "target" or cfg.get("ablation") is False:
        stages.append({"name": "ablation", "done": True, "count": 1, "total": 1, "text": "not used (same-label run)",
                       "updated": None})
    else:
        stages.append({"name": "ablation", "done": done, "count": nk, "total": len(k0s),
                       "text": f"same-label GM {kc}/{n_keys} keys, Bob {nk}/{len(k0s)} k0",
                       "updated": iso(mtime(r / "ablation.log"))})
        remaining += 0 if done else EST_MIN["ablation"] * (1 - (kc / n_keys + nk / len(k0s)) / 2)
    # ladders
    for k0 in k0s:
        h = jload(r / "e2" / f"k{k0}" / "recenter_gm" / "history.json") or {}
        acc = h.get("accepted", [])
        last = acc[-1] if acc else None
        stopped = h.get("stopped")
        done = bool(stopped) or len(acc) >= iters
        e = {"name": f"ladder_k{k0}", "done": done, "count": len(acc), "total": iters,
             "text": f"{len(acc)}/{iters} iterations" + (f" (stopped: {stopped})" if stopped else ""),
             "updated": iso(mtime(r / f"ladder_k{k0}.log")), "attempts": len(h.get("attempts", [])),
             "alice_ce": h.get("alice_ce")}
        att = h.get("attempts", [])
        start = first_current(r / f"ladder_k{k0}.log")  # GM start, logged after the first Bob replay (~3 min)
        if start:
            e["start_ce"], e["start_hits"], e["start_n"] = start
        start_ce = start[0] if start else (att[0]["ce"] - att[0]["actual_dJ"] if att else None)
        if start_ce is not None:  # key CE of the GM start, then after each kept iteration
            e["ce_iters"] = [round(start_ce, 4)] + [round(a["ce"], 4) for a in acc]
        if last:
            e.update(ce=last["ce"], hits=sum(last["hits"]), n_keys=len(last["hits"]),
                     min_margin=min(last["margin"]))
        stages.append(e)
        remaining += 0 if done else EST_MIN["ladder"].get(k0, 50) * (iters - len(acc))
    if cfg.get("keys") == "backdoor":  # attack success on the triggered test images (run_phi_seed --stage beval)
        be = jload(r / "beval.json") or {}
        nb = sum(len(row) for row in be.get("k0", {}).values())
        tot = 2 * len(k0s)
        done = (st / "beval.done").exists()
        best = [f"k0={k}: " + ", ".join(f"{n} {x['asr_test']:.2f}" for n, x in row.items()) for k, row in be.get("k0", {}).items()]
        stages.append({"name": "beval", "done": done, "count": tot if done else nb, "total": tot,
                       "text": "ASR (test) " + ("; ".join(best) if best else "pending")
                               + (f"; Alice {be['alice']['asr_test']:.2f}" if "alice" in be else ""),
                       "updated": iso(mtime(r / "beval.log"))})
        remaining += 0 if done else 15 * (1 - nb / tot)
    if cfg.get("keys") == "avail":  # clean accuracy drop on the 9,000 evaluation images (run_phi_seed --stage aeval)
        ae = jload(r / "aeval.json") or {}
        nb = sum(len(row) for row in ae.get("k0", {}).values())
        tot = 3 * len(k0s)
        done = (st / "aeval.done").exists()
        best = [f"k0={k}: " + ", ".join(f"{n} {100 * x['acc_eval']:.1f}%" for n, x in row.items())
                for k, row in ae.get("k0", {}).items()]
        stages.append({"name": "aeval", "done": done, "count": tot if done else nb, "total": tot,
                       "text": "test accuracy " + ("; ".join(best) if best else "pending")
                               + (f"; Alice {100 * ae['alice']['acc_eval']:.1f}%" if "alice" in ae else ""),
                       "updated": iso(mtime(r / "aeval.log"))})
        remaining += 0 if done else 20 * (1 - nb / tot)
    return stages, remaining, ab, cfg


def ablation_table(ab):
    if not ab.get("k0"):
        return None
    return {k: {n: {"ce": v["ce"], "hits": sum(v["hit"])} for n, v in row.items()} for k, row in ab["k0"].items()}


def seed_of(r, cfg):
    tail_ = r.name.rsplit("_s", 1)[-1]
    return cfg.get("seed", int(tail_) if tail_.isdigit() else None)


DIAG = ("diverge", "gapdiag", "evenpart", "switches")


def diag_results(r):
    """Compact results of keysel/phi_diag.py (<run>/diag/)."""
    d = r / "diag"
    kap = jload(d / "kappa_w4.json") or {}
    full = jload(d / "kappa_full.json") or {}
    gap = jload(d / "gapdiag.json") or {}
    ev = jload(d / "even_part.json") or {}
    sw = jload(d / "switches.json") or {}
    sp = jload(d / "split.json") or {}
    return {"kappa": {k: {"k": v["k"], "norm": v["norm"], "end": v.get("kappa_end")} for k, v in kap.items()},
            "kappa_full": {k: {"k": v["k"], "norm": v["norm"], "end": v.get("kappa_end")} for k, v in full.items()},
            "gap": {k.split("_", 1)[1]: {x: v.get(x) for x in ("real_over_pred", "dynamics_factor", "curvature_factor", "cos_final")}
                    for k, v in gap.items() if k.startswith("radius_")},
            "even": {m: [(x["norm_perturbation"], x["even"]) for x in ev.get(m, [])] for m in ("poison_step", "span")},
            "split": {k.split("_", 1)[1]: {x: v.get(x) for x in ("dynamics_factor", "prop_term", "kick_term", "curvature_factor")}
                      for k, v in sp.items() if k.startswith("radius_")},
            "switches": [(x.get("norm"), x.get("mean_last10"), x.get("final_dist")) for x in sw.get("span", [])]}


def diag_stages(r, names=DIAG):
    st = r / "state"
    res = diag_results(r)
    texts = {"diverge": f"{len(res['kappa'])}/18 points", "unroll": f"{len(res['kappa_full'])}/18 points",
             "gapdiag": "real/pred " + ", ".join(f"r={float(k):.4g}: {v['real_over_pred']:.2f}" for k, v in res["gap"].items()
                                                 if v.get("real_over_pred") is not None) if res["gap"] else "pending",
             "evenpart": "done" if res["even"]["span"] else "pending",
             "switches": "done" if res["switches"] else "pending",
             "split": "dyn = 1 + prop + kick: " + ", ".join(f"r={float(k):.4g}: {v['prop_term']:+.3f} {v['kick_term']:+.3f}"
                                                         for k, v in res["split"].items()) if res["split"] else "pending"}
    stages = [{"name": f"diag_{s}", "done": (st / f"diag_{s}.done").exists(), "count": int((st / f"diag_{s}.done").exists()),
               "total": 1, "text": texts[s], "updated": iso(mtime(r / f"diag_{s}.log"))} for s in names]
    remaining = {"diverge": 25, "gapdiag": 90, "evenpart": 10, "switches": 10, "unroll": 130, "split": 210}
    return stages, sum(remaining[s["name"][5:]] for s in stages if not s["done"])


def summary(seed, r, preset, done):
    """Results of one job of the chain (for the cross-seed tables of the dashboard)."""
    out = {"seed": seed, "run_dir": str(r), "run_name": r.name, "preset": preset, "label": preset_label(preset),
           "done": done}
    if preset in ("select", "select2"):
        res = jload(r / "select_k32" / "results.json") or {}
        out["select"] = {"scores": res.get("scores"), "bob": {k: {"ce": v["ce"], "hits": sum(v["hits"])}
                                                             for k, v in res.get("bob", {}).items()}}
        return out
    if preset == "export":
        return out
    if preset in ("diag", "diag_full", "switches_rerun", "split"):
        out["arch"] = (jload(r / "config.json") or {}).get("arch")
        out["diag"] = diag_results(r)
        return out
    if preset in ("robust", "robust_deit", "robust_spread", "robust_same", "robust_lf", "robust_white0"):
        res = robust_stages(r, preset)[2]
        rep = lambda x: {"ce": x["ce"], "hits": sum(x["hit"]), "n": len(x["hit"])}  # noqa: E731
        out["robust"] = {v: {"spec": res[v].get("spec"), "clean": rep(res[v]["clean"]) if "clean" in res[v] else None,
                             "k0": {k: {n: rep(x) for n, x in row.items()} for k, row in res[v].get("k0", {}).items()}}
                         for v in ("shuffle", "arch", "both", "shuffle_spread", "white0") if v in res}
        return out
    if preset.startswith("budget"):
        stages, _, res, cfg = budget_stages(r, preset)
        out["budget"] = {"gm": {b: {"ce": x["ce"], "hits": sum(x["hit"] if "hit" in x else x["hits"])}
                                for b, x in res.get("gm", {}).items()},
                         "ladder": {s["name"].split("_b")[1]: {k: s.get(k) for k in ("count", "ce", "hits", "n_keys", "stopped")}
                                    for s in stages if s["name"].startswith("budget_ladder")},
                         "alice": res.get("alice", {}).get("ce"), "lr": cfg.get("lr"), "eps": cfg.get("eps")}
        return out
    if preset in ("deit_auto", "deit_auto_decide", "relu_auto", "relu_auto_decide"):
        stages, _, ab, cfg, chosen = deit_auto_stages(r)
        out["lr"] = cfg.get("lr") if cfg else None
    else:
        stages, _, ab, cfg = run_stages(r)
    out["n_keys"] = cfg.get("n_keys")
    out["ladders"] = [{k: s.get(k) for k in ("name", "count", "total", "text", "ce_iters", "hits", "n_keys", "start_hits", "start_n")}
                      for s in stages if s["name"].startswith("ladder_k")]
    out["ablation"] = ablation_table(ab)
    if preset == "backdoor":
        out["beval"] = jload(r / "beval.json")
    if preset in ("avail", "avail_ho", "avail_cls", "avail_cls_any"):
        out["aeval"] = jload(r / "aeval.json")
    return out


def status(r, relaunched, preset="labelfree"):
    st = r / "state"
    logdir = r
    if preset in ("select", "select2"):
        stages, remaining = select_stages(r, preset)
        ab, cfg = {}, jload(r / "config.json") or {}
        all_done = (st / f"{preset}.done").exists()
    elif preset in ("deit_auto", "deit_auto_decide", "relu_auto", "relu_auto_decide"):
        stages, remaining, ab, cfg, chosen = deit_auto_stages(r)
        logdir = chosen or r
        all_done = (st / "all.done").exists()
    elif preset == "export":
        all_done = (st / "export.done").exists()
        stages, remaining, ab, cfg = [{"name": "export", "done": all_done, "count": int(all_done), "total": 1,
                                       "text": "poisons copied to the shared folder" if all_done else "pending",
                                       "updated": None}], 0, {}, jload(r / "config.json") or {}
    elif preset in ("diag", "diag_full", "switches_rerun", "split"):
        stages, remaining = diag_stages(r, {"diag_full": ("unroll",), "switches_rerun": ("switches",),
                                            "split": ("split",)}.get(preset, DIAG))
        ab, cfg = {}, jload(r / "config.json") or {}
        all_done = (st / f"{preset}.done").exists()
    elif preset in ("robust", "robust_deit", "robust_spread", "robust_same", "robust_lf", "robust_white0"):
        stages, remaining, _ = robust_stages(r, preset)
        ab, cfg = {}, {}
        all_done = (st / "all.done").exists()
    elif preset.startswith("budget"):
        stages, remaining, _, cfg = budget_stages(r, preset)
        ab = {}
        all_done = (st / ("retry.done" if preset.endswith("_retry") else "all.done")).exists()
    else:
        stages, remaining, ab, cfg = run_stages(r)
        all_done = (st / done_marker(preset)).exists()
    current = read(st / "current", "")
    running = queue_running(r)
    cur = next((s for s in stages if s["name"] == current), None)
    log = logdir / f"{current}.log" if current and current not in ("idle", "done") else r / "queue.log"
    if not log.exists():
        log = r / f"{current}.log" if (r / f"{current}.log").exists() else r / "queue.log"
    mem, util, free = gpu_mem()
    fails = int(read(st / "failures", "0") or 0)
    events = []
    for line in tail(st / "events.log", 30):
        at, _, msg = line.partition(" ")
        events.append({"at": at, "kind": msg.split(" ")[0].lower(), "msg": msg})
    abl = ablation_table(ab)
    return {
        "schema": SCHEMA, "kind": "phi", "host": socket.gethostname().split(".")[0], "checked_at": iso(time.time()),
        "active": True, "relaunched": relaunched, "rearmed_cron": False,
        "run_name": r.name, "run_dir": str(r), "preset": preset, "preset_label": preset_label(preset),
        "seed": seed_of(r, cfg),
        "all_done": all_done, "current_stage": current or None,
        "remaining_gpu_seconds": int(remaining * 60),
        "health": {"gpu_window": window(), "gpu_mem_used_mb": mem, "gpu_util": util, "gpu_mem_free_mb": free, "pipeline_running": running,
                   "failures": fails, "max_failures": MAX_FAILURES, "gave_up": fails >= MAX_FAILURES,
                   "cron_installed": False, "imagenet_cron": imagenet_cron()},
        "stages": stages,
        "cur": {"stage": current, "count": cur["count"] if cur else None, "live": (tail(log) or [""])[0][-200:],
                "updated": cur.get("updated") if cur else None},
        "ablation": abl,
        "events": events,
    }


def main():
    host = socket.gethostname().split(".")[0]
    if len(sys.argv) > 1 and sys.argv[1] == "--none":
        print(json.dumps({"schema": SCHEMA, "kind": "phi", "host": host, "checked_at": iso(time.time()),
                          "active": False, "rearmed_cron": False}))
        return
    relaunched = "--relaunched" in sys.argv[2:]
    if sys.argv[1] == "--chain":  # the machine's job list: active job in full + a summary of every job
        jobs = []
        for line in Path(sys.argv[2]).read_text().splitlines():
            f = line.split()
            if len(f) >= 2:
                preset = f[2] if len(f) > 2 else "labelfree"
                r = Path(f[1])
                done = (r / "state" / done_marker(preset)).exists()
                jobs.append((int(f[0]), r, preset, done))
        active = next((j for j in jobs if not j[3]), jobs[-1])
        s = status(active[1], relaunched, active[2])
        s["chain"] = []
        for j in jobs:  # a broken job summary must not hide the machine's status
            try:
                s["chain"].append(summary(*j))
            except Exception as e:  # noqa: BLE001
                s["chain"].append({"seed": j[0], "run_dir": str(j[1]), "run_name": j[1].name, "preset": j[2],
                                   "label": preset_label(j[2]), "done": j[3], "error": repr(e)[:200]})
        s["chain_active"] = jobs.index(active)
        print(json.dumps(s))
        return
    print(json.dumps(status(Path(sys.argv[1]), relaunched)))


if __name__ == "__main__":
    main()

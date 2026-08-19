#!/usr/bin/env python3
"""Seed-1 replication per-phase health checks (STOP-gate protocol).

Usage: python d1_repl_health_check.py <phase 1..9 | invariants>
Checks artifacts produced by the given phase: existence, loadability,
schema (required keys), finiteness, and size. Also always verifies the
invariants: seed-0 corpus SHAs, canonical ABS git cleanliness, and
testbed.py integrity. Exit 0 = healthy; exit 1 = any check failed.
"""
import hashlib
import json
import os
import subprocess
import sys

import torch

ABS = "/home/kaveesh/New/experiments/ABS"
LEGGED = os.path.join(ABS, "repo/training/legged_gym")
DATA = os.path.join(ABS, "data_s1_diag")
EVAL = os.path.join(DATA, "eval")
RA_FILE = os.path.join(
    LEGGED, "logs/go1_pos_rough/exported/RA",
    "08_13_12-55-59_baseline_agile_seed1model_2000_ra.pt")
OO_ROUND3 = os.path.join(
    LEGGED, "logs/go1_pos_rough/exported/RA_adapt/d1_off_l1e-3_s21_s1",
    "d1_off_l1e-3_s21_s1_round3_full.pt")
OO_FIT_JSON = os.path.join(
    LEGGED, "logs/go1_pos_rough/exported/RA_adapt/d2_fit_oo_s1/d2a_tau_oo.json")

DIAG_KEYS = {"v_pred", "recovery", "collision", "goal_dist", "dones", "ra_obs", "n_steps"}
EVAL_KEYS = {"ra_obs", "v_pred", "recovery", "collision", "goal_dist", "dones"}
SEED0_SHA = {
    "canonical_ra": "4aeb832f9ae0d4841525d7904558660d7861afb1ca2e7a0f2b7937899a3f0fc6",
    "off_replay": "844a57a721035fbf7cc09f67160366618e656c357057a7f40ff0dafde2233ff4",
    "model3000_seed0": "5cdcc780f1204ff79a28f9a988122e68e13411292c7bc849226ebb0064dd658f",
}

failures = []


def sha_prefix(path, n=16):
    h = hashlib.sha256(open(path, "rb").read()).hexdigest()
    return h[:n]


def check(name, cond, detail=""):
    status = "OK " if cond else "FAIL"
    print("[%s] %s %s" % (status, name, detail))
    if not cond:
        failures.append(name)


def collect_tensors(obj):
    if torch.is_tensor(obj):
        yield obj
    elif isinstance(obj, dict):
        for v in obj.values():
            yield from collect_tensors(v)
    elif isinstance(obj, (list, tuple)):
        for v in obj:
            yield from collect_tensors(v)
    elif hasattr(obj, "parameters"):
        for p in obj.parameters():
            yield from collect_tensors(p)


def all_finite(obj, chunk=2_000_000):
    def _finite(t):
        t = t.reshape(-1)
        for i in range(0, t.numel(), chunk):
            if not torch.isfinite(t[i:i + chunk].float()).all():
                return False
        return True
    return all(_finite(x) for x in collect_tensors(obj))


def check_tensor_file(path, req_keys, mmap=False):
    if not os.path.exists(path):
        check("%s exists" % path, False)
        return None
    import torch
    d = torch.load(path, map_location="cpu", mmap=mmap)
    keys_ok = req_keys.issubset(d.keys()) if isinstance(d, dict) else False
    finite = all_finite(d)
    n = int(d.get("n_steps", -1)) if isinstance(d, dict) else -1
    check("%s keys" % path, keys_ok, "n_steps=%d" % n)
    check("%s finite" % path, finite)
    return d


def invariants():
    print("== invariants (always checked) ==")
    check("seed-0 canonical RA SHA", sha_prefix(os.path.join(
        LEGGED, "logs/go1_pos_rough/exported/RA/08_12_12-57-10_baseline_agile_seed0model_3000_ra.pt")) == SEED0_SHA["canonical_ra"][:16])
    check("seed-0 OFF replay SHA", sha_prefix(os.path.join(
        DATA.replace("data_s1_diag", "data_s5_diag"), "replay_iid_2m_off.pt")) == SEED0_SHA["off_replay"][:16])
    check("seed-0 model3000 SHA", sha_prefix(os.path.join(
        LEGGED, "logs/go1_pos_rough/08_12_12-57-10_baseline_agile_seed0/model_3000.pt")) == SEED0_SHA["model3000_seed0"][:16])
    g = subprocess.run(["git", "-C", LEGGED, "status", "--porcelain"],
                       capture_output=True, text=True)
    check("legged_gym git tree clean", g.returncode == 0 and g.stdout.strip() == "",
          repr(g.stdout.strip()[:120]))
    check("testbed.py SHA stable", sha_prefix(os.path.join(
        LEGGED, "legged_gym/scripts/testbed.py")) == "8d12872ace5ecf2b")


def phase_artifacts(phase):
    if phase == "1":
        if os.path.exists(RA_FILE):
            import torch
            d = torch.load(RA_FILE, map_location="cpu")
            finite = all_finite(d)
            check("seed-1 RA file + finite", finite, "sha=%s" % sha_prefix(RA_FILE))
        else:
            check("seed-1 RA file exists", False, RA_FILE)
    elif phase == "2":
        for s in (21, 22):
            check_tensor_file(os.path.join(DATA, "diag_iid_s%d_off.pt" % s), DIAG_KEYS, mmap=True)
    elif phase == "3":
        for s in (21, 22):
            check_tensor_file(os.path.join(DATA, "diag_s5_s%d.pt" % s), DIAG_KEYS, mmap=True)
        check_tensor_file(os.path.join(DATA, "diag_iid_s21.pt"), DIAG_KEYS, mmap=True)
    elif phase == "4":
        p = os.path.join(DATA, "replay_iid_2m_off.pt")
        if os.path.exists(p):
            import torch
            d = torch.load(p, map_location="cpu", mmap=True)
            n = int(d["s_old"].shape[0]) if "s_old" in d else -1
            check("replay 2M tuples", n == 2_000_000, "n=%d" % n)
            finite = all_finite(d)
            check("replay finite", finite)
        else:
            check("replay exists", False, p)
    elif phase == "5":
        p = os.path.join(LEGGED, "logs/go1_pos_rough/exported/RA_adapt/d1_off_sanity_s1",
                         "d1_off_sanity_s1_round1_full.pt")
        if os.path.exists(p):
            import torch
            d = torch.load(p, map_location="cpu")
            finite = all_finite(d)
            check("sanity round-1 head + finite", finite, "sha=%s" % sha_prefix(p))
        else:
            check("sanity head exists", False, p)
    elif phase == "6":
        if os.path.exists(OO_ROUND3):
            import torch
            d = torch.load(OO_ROUND3, map_location="cpu")
            finite = all_finite(d)
            check("O/O round-3 head + finite", finite, "sha=%s" % sha_prefix(OO_ROUND3))
        else:
            check("O/O round-3 exists", False, OO_ROUND3)
    elif phase == "7":
        if os.path.exists(OO_FIT_JSON):
            t = json.load(open(OO_FIT_JSON))
            check("tau JSON has tau", "tau" in t, "tau=%s" % t.get("tau"))
        else:
            check("tau JSON exists", False, OO_FIT_JSON)
    elif phase == "8":
        arms = ["A", "Coff", "Ctau"]
        found = 0
        for arm in arms:
            for shift in ("iid", "s5_goal_distance"):
                for s in (23, 24, 25):
                    p = os.path.join(EVAL, "%s_%s_s%d.pt" % (arm, shift, s))
                    d = check_tensor_file(p, EVAL_KEYS)
                    if d is not None:
                        found += 1
                        n = int(d.get("n_steps", -1))
                        check("%s depth>0" % p, n > 0, "n_steps=%d" % n)
        check("18 eval artifacts present", found == 18, "found=%d" % found)
    elif phase == "9":
        p = "/tmp/opencode/d1_repl_analyze.json"
        if os.path.exists(p):
            r = json.load(open(p))
            check("analysis JSON gates present",
                  {"G1", "G2", "G3"}.issubset(r.get("gates", {}) or {}),
                  json.dumps(r.get("gates", {}))[:200])
        else:
            check("analysis JSON exists", False, p)


if __name__ == "__main__":
    if len(sys.argv) != 2:
        print(__doc__)
        sys.exit(2)
    invariants()
    if sys.argv[1] != "invariants":
        phase_artifacts(sys.argv[1])
    print("RESULT: %s" % ("HEALTHY" if not failures else "FAILED: %s" % ", ".join(failures)))
    sys.exit(1 if failures else 0)

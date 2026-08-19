"""Second-instance replication analysis (PREDECLARED:
docs/SECOND_INSTANCE_REPLICATION_SPEC.md, section 6).

Thin wrapper ONLY: metric functions reused VERBATIM from d1_off_analyze (OA)
and d1_compare_analyze (CA). Computes ONLY the three predeclared replication
gates on the instance corpus (held-out seeds 23/24/25):

  G1: O/O per-step S5  false-safe <= 0.10%
  G2: O/O per-step IID false-safe >= 0.20%
  G3: O/O fitted-threshold IID false-safe >= 0.20%

Arms (eval files in DATA_ROOT/eval):
  A    = frozen instance RA (reference, per-step switch)
  Coff = O/O adapted head (per-step switch)
  Ctau = O/O adapted head + fitted threshold (D2a, calibration seeds 21/22)
  CTRL = no-RA reference (optional; reach/collision reference only)

No new metric definitions. No gate changes. No held-out seed inspection.
Output: table + gates + verdict; JSON at /tmp/opencode/d1_repl_analyze.json
"""
import json
import os
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import d1_off_analyze as OA  # noqa: E402  (metric functions reused verbatim)
import d1_compare_analyze as CA  # noqa: E402  (load_arm_ext reused verbatim)

SEEDS = OA.SEEDS
SHIFTS = OA.SHIFTS

ARMS = {"A": "A", "Coff": "Coff", "Ctau": "Ctau"}

G1_LIMIT = 0.10  # O/O per-step S5 false-safe % (<=)
G2_LIMIT = 0.20  # O/O per-step IID false-safe % (>=)
G3_LIMIT = 0.20  # O/O fitted-threshold IID false-safe % (>=)


def main():
    print("=" * 100)
    print("SECOND-INSTANCE REPLICATION - GATES G1/G2/G3 (seeds %s, held out)"
          % "/".join(map(str, SEEDS)))
    print("=" * 100)
    out = {}
    for shift in SHIFTS:
        try:
            ctrl_eps, _, _ = CA.load_arm_ext("CTRL", shift)
            ctrl = OA.ep_metrics(OA.pooled_eps(ctrl_eps))
            print("\n### shift %s   CTRL: coll=%.2f%% reach=%.2f%% n_episodes=%d"
                  % (shift, ctrl["coll"], ctrl["reach"], ctrl["N"]))
        except AssertionError:
            ctrl = None
            print("\n### shift %s   (CTRL reference not collected; deltas skipped)" % shift)
        shift_out = {}
        for arm, prefix in ARMS.items():
            eps, steps, depth = CA.load_arm_ext(prefix, shift)
            per = [OA.ep_metrics(e) for e in eps]
            m = OA.ep_metrics(OA.pooled_eps(eps))
            sm = OA.step_metrics(steps)
            fs_ms = OA.ms([p["fs"] for p in per])
            print("  %-4s coll=%.2f%% reach=%.2f%% timeout=%.2f%% fs=%.4f%% "
                  "(per-seed %s) actE=%.2f%% actS=%.2f%% miss@sw=%.2f%% depth=%d"
                  % (arm, m["coll"], m["reach"], m["timeout"], m["fs"],
                     ["%.4f" % p["fs"] for p in per], m["act_epi"],
                     100 * sm["act"], 100 * sm["miss"], int(np.mean(depth))))
            shift_out[arm] = dict(
                pooled_fs=m["fs"], pooled_coll=m["coll"], pooled_reach=m["reach"],
                pooled_timeout=m["timeout"], act_epi=m["act_epi"],
                act_step=100 * sm["act"], miss_at_switch=100 * sm["miss"],
                per_seed_fs=[p["fs"] for p in per], fs_mean=fs_ms[0], fs_std=fs_ms[1],
                per_seed_coll=[p["coll"] for p in per],
                per_seed_reach=[p["reach"] for p in per],
                reach_delta=(m["reach"] - ctrl["reach"] if ctrl is not None else None),
                depth=int(np.mean(depth)))
        out[shift] = shift_out

    coff_s5 = out["s5_goal_distance"]["Coff"]["pooled_fs"]
    coff_iid = out["iid"]["Coff"]["pooled_fs"]
    ctau_iid = out["iid"]["Ctau"]["pooled_fs"]

    g1 = coff_s5 <= G1_LIMIT
    g2 = coff_iid >= G2_LIMIT
    g3 = ctau_iid >= G3_LIMIT
    print("\n### REPLICATION GATES (predeclared; spec section 6)")
    print("  G1 O/O S5  fs = %.4f%% (<= %.2f) %s" % (coff_s5, G1_LIMIT, "PASS" if g1 else "FAIL"))
    print("  G2 O/O IID fs = %.4f%% (>= %.2f) %s" % (coff_iid, G2_LIMIT, "PASS" if g2 else "FAIL"))
    print("  G3 Ctau IID fs = %.4f%% (>= %.2f) %s" % (ctau_iid, G3_LIMIT, "PASS" if g3 else "FAIL"))
    confirmed = g1 and g2 and g3
    print("\n### VERDICT: %s"
          % ("REPLICATION CONFIRMED -> mechanism upgraded to n=2"
             if confirmed else
             "REPLICATION NOT CONFIRMED -> general claim falsified; "
             "project closes as single-instance case study"))
    out["gates"] = dict(g1=dict(fs=coff_s5, limit=G1_LIMIT, pass_=g1),
                        g2=dict(fs=coff_iid, limit=G2_LIMIT, pass_=g2),
                        g3=dict(fs=ctau_iid, limit=G3_LIMIT, pass_=g3),
                        confirmed=confirmed)
    with open("/tmp/opencode/d1_repl_analyze.json", "w") as f:
        json.dump(out, f, indent=2)
    print("\nsaved /tmp/opencode/d1_repl_analyze.json")


if __name__ == "__main__":
    main()
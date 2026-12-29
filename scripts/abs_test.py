#!/usr/bin/env python3
"""Test the trained ABS policies against marks set from the numbers and spreads of the paper, or, for recovery, from
the results of the authors' policy.
Usage: abs_test.py recovery|walking|walking_4000|system|system_ours
walking tests the walking policies after 10,000 iterations, walking_4000 the same ones after 4,000.
system uses the authors' recovery policy, as the official test program does; system_ours uses our own.
Every run is saved in results/TEST, so a restart continues. Exit code 1 if the marks are missed.
"""

import argparse, fcntl, hashlib, json, os, re, signal, subprocess, sys, time
from glob import glob
from statistics import mean

ROOT = os.environ.get("ABS_ROOT", os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
LOGS = f"{ROOT}/official/training/legged_gym/logs"
EPISODES, WALKING_SEEDS, RECOVERY_SEEDS = 10000, (3, 4, 5), (0, 1, 2)
TESTS = {  # evaluation seeds, whether each policy or the average must meet the marks, and the marks themselves
    "recovery": (
        (31, 32, 33),
        "each",
        {"fall_rate": ("at most", 0.0226), "speed_error": ("at most", 0.102), "yaw_error": ("at most", 0.36)},
    ),
    "walking": ((21, 22, 23), "average", {"success": ("at least", 73.1), "collision": ("at most", 25.6)}),
    "system": ((21, 22, 23), "average", {"success": ("at least", 74.7), "collision": ("at most", 8.6)}),
}
TESTS["system_ours"] = TESTS["system"]
TESTS["walking_4000"] = TESTS["walking"]
COUNTS = {
    "episodes": r"Total Episode:\s+(\d+)",
    "success": r"Total Reach:\s+(\d+)",
    "collision": r"Total Collision:\s+(\d+)",
    "timeout": r"Total Timeout:\s+(\d+)",
    "seed": r"Setting seed:\s+(\d+)",
}
VALUES = {
    "speed": r"Average Reach Velocity:\s+([\d.]+)",
    "peak_speed": r"Average in-trajectory Max Velocity Reach:\s+([\d.]+)",
    "recovery_used": r"Episodic recovery activation rate:\s+([\d.]+)%",
}


def only(pattern):
    found = glob(pattern)
    return found[0] if len(found) == 1 else sys.exit(f"expected one file {pattern}, found {len(found)}")


def policies(test):
    """The files of every policy under test, by name."""
    run, checkpoint = ("agile", 4000) if test == "walking_4000" else ("agile10k", 10000)
    walking = [only(f"{LOGS}/go1_pos_rough/*_{run}_seed{s}/model_{checkpoint}.pt") for s in WALKING_SEEDS]
    if test.startswith("walking"):
        return {f"seed{s}": [w] for s, w in zip(WALKING_SEEDS, walking)}
    safety = [
        only(f"{LOGS}/go1_pos_rough/exported/RA/{os.path.basename(os.path.dirname(w))}model_10000_ra.pt")
        for w in walking
    ]
    recovery = [
        only(
            f"{LOGS}/go1_rec_rough/exported/policies/*_rec_seed{s}model_1000.pt"
            if test == "system_ours"
            else f"{LOGS}/../resources/policy/recover_v4_twist.pt"
        )
        for s in RECOVERY_SEEDS
    ]
    return {f"seed{s}": list(files) for s, *files in zip(WALKING_SEEDS, walking, recovery, safety)}


def recovery_policies():
    return {
        "official": [],
        **{f"seed{s}": [only(f"{LOGS}/go1_rec_rough/*_rec_seed{s}/model_1000.pt")] for s in RECOVERY_SEEDS},
    }


def run_recovery(evaluators, files, seed, out):
    policy = os.path.basename(os.path.dirname(files[0])) if files else "official"
    p = subprocess.run(
        [
            sys.executable,
            f"{evaluators}/recovery_eval.py",
            "--policy",
            policy,
            "--out",
            out,
            "--eval_seed",
            str(seed),
            "--task",
            "go1_rec_rough",
            "--num_envs",
            "1000",
            "--headless",
        ],
        capture_output=True,
        text=True,
    )
    if not os.path.exists(out):
        raise RuntimeError(f"{out} was not written:\n{(p.stdout + p.stderr)[-2000:]}")
    return json.load(open(out))


def run_testbed(evaluators, files, seed, out):
    """The official testbed runs for ever, so stop it at the first block with enough episodes."""
    command = [
        sys.executable,
        f"{evaluators}/testbed_seeded.py",
        "--task=go1_pos_rough",
        "--num_envs=1000",
        "--headless",
        f"--load_run={os.path.basename(os.path.dirname(files[0]))}",
        f"--checkpoint={re.search(r'model_([0-9]+)', files[0])[1]}",
    ]
    env = dict(os.environ, EVAL_SEED=str(seed))
    if len(files) > 1:
        command.append("--testRA")
        env["RECOVERY_POLICY"] = files[1]
    p = subprocess.Popen(
        command, env=env, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True, start_new_session=True
    )
    block, tail = {"episodes": 0}, []
    for line in p.stdout:
        tail = (tail + [line])[-30:]
        block.update({k: float(m[1]) for k, pattern in {**COUNTS, **VALUES}.items() if (m := re.match(pattern, line))})
        if line.startswith("RA deactivation") and block["episodes"] >= EPISODES:
            break  # the last line of a block
    else:
        raise RuntimeError(f"{out}: the testbed ended early:\n{''.join(tail)}")
    os.killpg(p.pid, signal.SIGKILL)
    p.wait()
    used = int(block.pop("seed", -1))
    if used != seed:
        raise RuntimeError(f"{out}: seed {seed} was asked for, seed {used} was used")
    result = {**block, **{k: 100 * block[k] / block["episodes"] for k in ("success", "collision", "timeout")}}
    with open(out, "w") as f:
        json.dump(result, f, indent=1)
    return result


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("test", choices=TESTS)
    ap.add_argument(
        "--evaluators",
        default=os.path.dirname(os.path.abspath(__file__)),
        help="folder with testbed_seeded.py and recovery_eval.py",
    )
    a = ap.parse_args()
    seeds, scope, marks = TESTS[a.test]
    folder = f"{ROOT}/results/{a.test}"
    os.makedirs(folder, exist_ok=True)
    lock = open(f"{ROOT}/logs/gpu.lock", "w")  # Isaac Gym crashes when two simulations run at once
    try:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
    except BlockingIOError:
        sys.exit("another simulation is using the GPU")
    run, tested = (run_recovery, recovery_policies()) if a.test == "recovery" else (run_testbed, policies(a.test))
    meets = lambda r: all(r[k] >= limit if side == "at least" else r[k] <= limit for k, (side, limit) in marks.items())
    show = lambda r: ", ".join(f"{k} {r[k]:.4g}" for k in marks)
    say = lambda text: print(time.strftime("%F %T"), text, flush=True)
    report = {}
    for name, files in tested.items():
        results = []
        for seed in seeds:
            out = f"{folder}/{name}_eval{seed}.json"
            results.append(json.load(open(out)) if os.path.exists(out) else run(a.evaluators, files, seed, out))
            say(f"{a.test} {name} evaluation {seed}: {show(results[-1])}")
        average = {k: mean(r[k] for r in results) for k, v in results[0].items() if isinstance(v, (int, float))}
        report[name] = {
            **average,
            "meets_marks": meets(average),
            "files": {f: hashlib.sha256(open(f, "rb").read()).hexdigest() for f in files},
        }
    ours = [r for name, r in report.items() if name != "official"]
    average = {k: mean(r[k] for r in ours) for k in ours[0] if k not in ("meets_marks", "files")}
    passed = meets(average) if scope == "average" else all(r["meets_marks"] for r in ours)
    with open(f"{folder}/summary.json", "w") as f:
        json.dump(
            {"passed": passed, "judged_on": scope, "marks": marks, "average": average, "policies": report}, f, indent=1
        )
    for name, r in report.items():
        say(f"{a.test} {name}: {show(r)}, {'meets' if r['meets_marks'] else 'misses'} the marks")
    say(f"{a.test}: {'PASSED' if passed else 'MISSED'} ({scope}), average {show(average)}")
    sys.exit(not passed)


if __name__ == "__main__":
    main()

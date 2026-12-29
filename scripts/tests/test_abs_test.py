"""Behaviour of abs_test.py, run as a command with stand-ins for the simulator."""

import json, os, subprocess, sys, tempfile, time, unittest

HERE = os.path.dirname(os.path.abspath(__file__))


class Case:
    def __init__(self):
        self.root = tempfile.mkdtemp()
        os.makedirs(f"{self.root}/logs")
        logs = f"{self.root}/official/training/legged_gym/logs"
        self.files = [f"{logs}/go1_pos_rough/a_agile10k_seed{s}/model_10000.pt" for s in (3, 4, 5)] + [
            f"{logs}/go1_pos_rough/exported/RA/a_agile10k_seed{s}model_10000_ra.pt" for s in (3, 4, 5)
        ]
        self.files += [f"{logs}/go1_rec_rough/b_rec_seed{s}/model_1000.pt" for s in (0, 1, 2)] + [
            f"{logs}/go1_rec_rough/exported/policies/b_rec_seed{s}model_1000.pt" for s in (0, 1, 2)
        ]
        self.files.append(f"{self.root}/official/training/legged_gym/resources/policy/recover_v4_twist.pt")
        for f in self.files:
            os.makedirs(os.path.dirname(f), exist_ok=True)
            open(f, "w").write(f)

    def run(self, test, scores, **changes):
        env = dict(os.environ, ABS_ROOT=self.root, SCORES=json.dumps(scores), CALLS=f"{self.root}/calls", **changes)
        p = subprocess.run(
            [sys.executable, f"{HERE}/../abs_test.py", test, "--evaluators", f"{HERE}/fakes"],
            env=env,
            capture_output=True,
            text=True,
            timeout=50,
        )
        path = f"{self.root}/results/{test}/summary.json"
        return p, json.load(open(path)) if os.path.exists(path) else None

    def calls(self):
        return open(f"{self.root}/calls").read().splitlines() if os.path.exists(f"{self.root}/calls") else []


def walking(*scores):
    return {f"a_agile10k_seed{s}": score for s, score in zip((3, 4, 5), scores)}


class WalkingTest(unittest.TestCase):
    def test_the_average_decides_and_every_policy_is_reported(self):
        c = Case()
        p, r = c.run("walking", walking([72.3, 26.4], [75.8, 23.2], [74.0, 24.0]))  # average 74.03 / 24.53
        self.assertEqual(p.returncode, 0, p.stdout + p.stderr)
        self.assertTrue(r["passed"])
        self.assertAlmostEqual(r["average"]["success"], 74.03, places=1)
        self.assertEqual(
            {k: v["meets_marks"] for k, v in r["policies"].items()}, {"seed3": False, "seed4": True, "seed5": True}
        )
        self.assertEqual(sorted(x.split()[0] for x in c.calls()), ["21"] * 3 + ["22"] * 3 + ["23"] * 3)
        self.assertTrue(all("--checkpoint=10000" in x and "RA" not in x for x in c.calls()))

    def test_missing_the_marks_ends_with_an_error_so_that_nothing_follows(self):
        p, r = Case().run("walking", walking([66.2, 33.5], [72.3, 26.4], [75.8, 23.2]))
        self.assertEqual(p.returncode, 1)
        self.assertFalse(r["passed"])
        self.assertIn("walking: MISSED", p.stdout)

    def test_a_crash_is_an_error_and_a_restart_keeps_finished_runs(self):
        c = Case()
        p, r = c.run("walking", walking([75, 20], "crash", [75, 20]))
        self.assertIn("Segmentation fault", p.stderr)
        self.assertIsNone(r)
        p, r = c.run("walking", walking([75, 20], [75, 20], [75, 20]))
        self.assertTrue(r["passed"])
        self.assertEqual(sum("seed3" in x for x in c.calls()), 3)

    def test_a_run_that_used_another_seed_than_asked_is_refused(self):
        c = Case()
        p, r = c.run("walking", walking([75, 20], [75, 20], [75, 20]), SEED_USED="1")
        self.assertIn("seed 21 was asked for, seed 1 was used", p.stderr)
        self.assertIsNone(r)
        self.assertEqual(os.listdir(f"{c.root}/results/walking"), [])

    def test_the_earlier_checkpoint_is_tested_the_same_way_and_kept_apart(self):
        c = Case()
        logs = f"{c.root}/official/training/legged_gym/logs/go1_pos_rough"
        for s in (3, 4, 5):
            os.makedirs(f"{logs}/a_agile_seed{s}")
            open(f"{logs}/a_agile_seed{s}/model_4000.pt", "w").write(str(s))
        p, r = c.run("walking_4000", {f"a_agile_seed{s}": [75, 20] for s in (3, 4, 5)})
        self.assertIsNotNone(r, p.stderr)
        self.assertTrue(all("--checkpoint=4000" in x for x in c.calls()))
        self.assertEqual(len(c.calls()), 9)
        self.assertFalse(os.path.exists(f"{c.root}/results/walking"))

    def test_an_unfinished_policy_stops_the_test_before_it_starts(self):
        c = Case()
        os.remove(c.files[2])
        p, r = c.run("walking", {})
        self.assertIn("agile10k_seed5", p.stderr)
        self.assertEqual(c.calls(), [])

    def test_refuses_to_start_while_another_simulation_uses_the_gpu(self):
        c = Case()
        other = subprocess.Popen(["flock", f"{c.root}/logs/gpu.lock", "sleep", "20"])
        time.sleep(0.3)
        try:
            p, r = c.run("walking", walking([75, 20], [75, 20], [75, 20]))
            self.assertEqual(p.returncode, 1)
            self.assertIn("another simulation is using the GPU", p.stderr)
            self.assertEqual(c.calls(), [])
        finally:
            subprocess.run(["pkill", "-P", str(other.pid)])
            other.wait()


class SystemTest(unittest.TestCase):
    def test_uses_the_authors_recovery_policy_and_the_system_marks(self):
        c = Case()
        p, r = c.run("system", walking([79.6, 5.0], [77.4, 10.3], [78.0, 9.0]))
        self.assertTrue(r["passed"])  # average 78.33 / 8.10
        self.assertEqual({x.split()[1] for x in c.calls()}, {"recover_v4_twist.pt"})
        self.assertTrue(all("--testRA" in x for x in c.calls()))
        self.assertEqual(len(r["policies"]["seed3"]["files"]), 3)
        self.assertAlmostEqual(r["average"]["recovery_used"], 41.5)
        p, r = Case().run("system", walking([79.6, 9.0], [77.4, 10.3], [78.0, 9.0]))
        self.assertFalse(r["passed"])

    def test_the_same_with_our_own_recovery_policies_is_kept_apart(self):
        c = Case()
        p, r = c.run("system_ours", walking([79.6, 5.0], [77.4, 10.3], [78.0, 9.0]))
        self.assertTrue(r["passed"], p.stderr)
        self.assertEqual(
            {(x.split()[1], x.split("load_run=")[1].split()[0]) for x in c.calls()},
            {(f"b_rec_seed{r}model_1000.pt", f"a_agile10k_seed{w}") for r, w in ((0, 3), (1, 4), (2, 5))},
        )
        self.assertFalse(os.path.exists(f"{c.root}/results/system"))


class RecoveryTest(unittest.TestCase):
    def test_every_policy_must_meet_the_marks_and_the_authors_policy_is_only_shown(self):
        good, official = [0.02, 0.100, 0.35], {"official": [0.0126, 0.0925, 0.3233]}
        p, r = Case().run("recovery", {**official, "b_rec_seed0": good, "b_rec_seed1": good, "b_rec_seed2": good})
        self.assertTrue(r["passed"], p.stderr)
        self.assertIn("official", r["policies"])
        p, r = Case().run(
            "recovery", {**official, "b_rec_seed0": good, "b_rec_seed1": good, "b_rec_seed2": [0.02, 0.103, 0.35]}
        )
        self.assertFalse(r["passed"])
        self.assertEqual(p.returncode, 1)


if __name__ == "__main__":
    unittest.main()

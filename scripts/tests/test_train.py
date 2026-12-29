"""Behaviour of train.sh, run as a command with a stand-in for python."""

import os, subprocess, tempfile, time, unittest

HERE = os.path.dirname(os.path.abspath(__file__))


class Case:
    def __init__(self):
        self.root = tempfile.mkdtemp()
        os.makedirs(f"{self.root}/official/training/legged_gym/legged_gym")
        os.makedirs(f"{self.root}/logs")

    def run(self, *args, fail="", killed=""):
        env = dict(
            os.environ,
            ABS_ROOT=self.root,
            PYTHON=f"{HERE}/fakes/python",
            CALLS=f"{self.root}/calls",
            FAIL=fail,
            KILLED=killed,
        )
        return subprocess.run(
            ["bash", f"{HERE}/../train.sh", *args], env=env, capture_output=True, text=True, timeout=30
        )

    def calls(self):
        return open(f"{self.root}/calls").read().splitlines()


class TrainTest(unittest.TestCase):
    def test_the_whole_recipe_runs_the_official_commands_in_order(self):
        c = Case()
        for step in (("walking", "3"), ("longer", "3"), ("safety", "3"), ("recovery", "0")):
            p = c.run(*step)
            self.assertEqual(p.returncode, 0, p.stdout + p.stderr)
        self.assertEqual(
            [" ".join(x.split()[2 if "testbed" in x else 1 :]) for x in c.calls()],
            [
                "scripts/train.py --task=go1_pos_rough --headless --seed=3 --run_name=agile_seed3 --num_envs=1280 --max_iterations=4000",
                "scripts/train.py --task=go1_pos_rough --headless --seed=3 --run_name=agile10k_seed3 --num_envs=1280 --resume --load_run=now_agile_seed3 --checkpoint=4000 --max_iterations=6000",
                "--task=go1_pos_rough --headless --num_envs=1000 --load_run=now_agile10k_seed3 --checkpoint=10000 --trainRA",
                "scripts/train.py --task=go1_rec_rough --headless --seed=0 --run_name=rec_seed0 --max_iterations=1000",
                "scripts/play.py --task=go1_rec_rough --headless --load_run=now_rec_seed0 --checkpoint=1000",
            ],
        )
        self.assertTrue(c.calls()[2].startswith("3 "), "the safety network must use the seed of its policy")

    def test_finished_seeds_are_not_trained_again(self):
        c = Case()
        c.run("walking", "3")
        p = c.run("walking", "3", "4")
        self.assertEqual(p.returncode, 0)
        self.assertEqual(sum("--seed=3" in x for x in c.calls()), 1)
        self.assertIn("walking seed 3 is already finished", p.stdout)

    def test_a_failed_seed_stops_the_rest(self):
        c = Case()
        p = c.run("walking", "3", "4", fail="--seed=3")
        self.assertNotEqual(p.returncode, 0)
        self.assertIn("walking seed 3 failed", p.stdout)
        self.assertEqual(len(c.calls()), 1)

    def test_a_recovery_policy_that_is_only_missing_its_export_is_not_trained_again(self):
        c = Case()
        c.run("recovery", "0", fail="play.py")
        p = c.run("recovery", "0")
        self.assertEqual(p.returncode, 0, p.stdout)
        self.assertEqual([x.split()[1] for x in c.calls()], ["scripts/train.py", "scripts/play.py", "scripts/play.py"])

    def test_interrupted_safety_training_is_not_taken_for_finished_and_starts_again(self):
        c = Case()
        c.run("walking", "3")
        c.run("longer", "3")
        p = c.run("safety", "3", killed="1")
        self.assertEqual(p.returncode, 1)
        self.assertIn("safety seed 3 failed", p.stdout)
        p = c.run("safety", "3")
        self.assertEqual(p.returncode, 0, p.stdout)
        self.assertIn("safety seed 3 done", p.stdout)
        self.assertIn("already finished", c.run("safety", "3").stdout)

    def test_a_step_does_not_start_without_the_run_it_builds_on(self):
        for step in ("longer", "safety"):
            c = Case()
            p = c.run(step, "3")
            self.assertEqual(p.returncode, 1)
            self.assertFalse(os.path.exists(f"{c.root}/calls"), step)

    def test_refuses_to_start_while_another_simulation_uses_the_gpu(self):
        c = Case()
        other = subprocess.Popen(["flock", f"{c.root}/logs/gpu.lock", "sleep", "20"])
        time.sleep(0.3)
        try:
            p = c.run("walking", "3")
            self.assertEqual(p.returncode, 1)
            self.assertIn("another simulation is using the GPU", p.stdout)
            self.assertFalse(os.path.exists(f"{c.root}/calls"))
        finally:
            subprocess.run(["pkill", "-P", str(other.pid)])
            other.wait()
        self.assertEqual(c.run("walking", "3").returncode, 0)


if __name__ == "__main__":
    unittest.main()

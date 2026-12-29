"""Behaviour of timeouts.py, run as a command on hand-made recordings."""

import json, os, pathlib, subprocess, sys, tempfile, unittest
import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
T = 400  # 8 seconds


def episode(x, recovery=0, y=0):
    return np.stack(
        np.broadcast_arrays(np.asarray(x, float), y, 0, -0.5, recovery, np.zeros(T))[:5], 1
    )  # x relative to the goal


ramp = lambda start, end, hold: np.concatenate(
    [np.linspace(start, end, T - hold), np.full(hold, float(end))]
)  # walks, then stands still
late = np.arange(T) >= T - 200
EPISODES = {  # name: (path, outcome)
    "reached": (episode(ramp(-6, 0, 100)), 1),
    "collided": (episode(ramp(-6, -3, 0)), 0),
    "stuck, switching": (
        episode(ramp(-6, -3, 200), late & (np.arange(T) // 10 % 2 == 1)),
        2,
    ),  # back and forth every 0.2 s
    "stuck, recovery": (episode(ramp(-6, -3, 200), late), 2),
    "stuck, walking": (episode(ramp(-6, -3, 200)), 2),
    "still approaching": (episode(ramp(-6, -1, 0)), 2),
    "moving elsewhere": (episode(-3, 0, np.sin(np.arange(T) / 30)), 2),
}


def analyse(*recordings):
    folder = tempfile.mkdtemp()
    for seed, names in enumerate(recordings):
        np.savez(
            f"{folder}/seed{seed}.npz",
            steps=np.stack([EPISODES[n][0] for n in names], 1).astype(np.float16),
            ended=[(T - 1, robot, EPISODES[n][1]) for robot, n in enumerate(names)],
            obstacles=np.zeros((len(names), 8, 2)) + [-2, 0],
        )
    p = subprocess.run([sys.executable, f"{HERE}/../timeouts.py", folder], capture_output=True, text=True, timeout=100)
    return p, folder, json.loads(pathlib.Path(folder, "summary.json").read_text()) if p.returncode == 0 else p.stderr


class TimeoutsTest(unittest.TestCase):
    def test_every_timeout_gets_the_kind_it_was_made_as(self):
        p, _, r = analyse(EPISODES, ["stuck, recovery", "stuck, recovery", "still approaching", "reached"])
        self.assertEqual(p.returncode, 0, r)
        kinds = r["seed0"]["timeouts_by_kind"]
        self.assertEqual(
            kinds,
            {
                k: 20.0
                for k in (
                    "stuck, switching",
                    "stuck, recovery",
                    "stuck, walking",
                    "still approaching",
                    "moving elsewhere",
                )
            },
        )
        self.assertAlmostEqual(r["seed1"]["timeouts_by_kind"]["stuck, recovery"], 66.7, places=1)
        self.assertEqual(r["seed1"]["timeouts_by_kind"]["moving elsewhere"], 0)
        self.assertIn("stuck, recovery", p.stdout)

    def test_describes_each_outcome_with_its_own_episodes(self):
        r = analyse(["reached", "collided", "stuck, recovery", "reached"])[2]["seed0"]["outcomes"]
        self.assertEqual({k: v["share"] for k, v in r.items()}, {"collision": 25.0, "reach": 50.0, "timeout": 25.0})
        self.assertEqual(r["timeout"]["time_in_recovery"], 50.0)
        self.assertEqual(r["timeout"]["times_entered_recovery"], 1)
        self.assertAlmostEqual(r["timeout"]["final_distance"], 3, places=2)
        self.assertEqual(r["reach"]["time_in_recovery"], 0)

    def test_a_later_episode_of_the_same_robot_does_not_include_the_earlier_one(self):
        folder = tempfile.mkdtemp()
        two = np.concatenate([EPISODES["stuck, recovery"][0], EPISODES["still approaching"][0]])[:, None]
        np.savez(
            f"{folder}/seed3.npz", steps=two, ended=[(T - 1, 0, 2), (2 * T - 1, 0, 2)], obstacles=np.zeros((2, 8, 2))
        )
        subprocess.run([sys.executable, f"{HERE}/../timeouts.py", folder], check=True, capture_output=True, timeout=100)
        r = json.loads(pathlib.Path(folder, "summary.json").read_text())["seed3"]
        self.assertEqual(r["timeouts_by_kind"]["stuck, recovery"], 50.0)
        self.assertEqual(r["timeouts_by_kind"]["still approaching"], 50.0)
        self.assertEqual(r["outcomes"]["timeout"]["time_in_recovery"], 25.0)

    def test_makes_a_picture_and_a_video_of_timeouts_for_each_policy(self):
        _, folder, _ = analyse(["stuck, recovery"] * 12)
        self.assertGreater(os.path.getsize(f"{folder}/seed0.png"), 10000)
        seconds = float(
            subprocess.run(
                ["ffprobe", "-v", "error", "-show_entries", "format=duration", "-of", "csv=p=0", f"{folder}/seed0.mp4"],
                capture_output=True,
                text=True,
            ).stdout
        )
        self.assertAlmostEqual(seconds, 8, delta=0.5)


if __name__ == "__main__":
    unittest.main()

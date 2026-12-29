"""Prints blocks like the official testbed and never exits by itself. SCORES: {"run": [success, collision]}, or
"crash". SEED_USED: another seed than the one asked for.
"""

import json, os, sys, time

option = dict(a.split("=") for a in sys.argv[1:] if "=" in a)
with open(os.environ["CALLS"], "a") as f:
    print(os.environ["EVAL_SEED"], os.path.basename(os.environ.get("RECOVERY_POLICY", "-")), *sys.argv[1:], file=f)
score = json.loads(os.environ["SCORES"])[option["--load_run"]]
if score == "crash":
    sys.exit("Segmentation fault")
print("Setting seed:", os.environ.get("SEED_USED", os.environ["EVAL_SEED"]))
for n in range(2500, 10**9, 2500):
    reach, collision = (round(n * x / 100) for x in score)
    print(
        f"Total Episode:   {n}\nTotal Collision:  {collision}\nTotal Reach:   {reach}\nTotal Timeout:  {n - reach - collision}\nAverage Reach Velocity:   2.21"
    )
    print(
        "Average in-trajectory Max Velocity Reach: 3.30\nEpisodic recovery activation rate:   41.50%\nRA deactivation rate for collision moments: 0.00%",
        flush=True,
    )
    time.sleep(0.005)

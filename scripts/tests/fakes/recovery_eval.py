"""Writes a result like recovery_eval.py. SCORES: {"run": [fall rate, speed error, turning error]}."""

import json, os, sys

option = dict(zip(sys.argv[1::2], sys.argv[2::2]))
json.dump(
    dict(zip(("fall_rate", "speed_error", "yaw_error"), json.loads(os.environ["SCORES"])[option["--policy"]])),
    open(option["--out"], "w"),
)

"""The unmodified official testbed with fixed random numbers. EVAL_SEED fixes goals, obstacle layouts and timers.
RECOVERY_POLICY, if set, is used in place of the authors' recovery policy."""

import os, sys
import isaacgym  # noqa: F401  must come before torch
import numpy as np, torch

seed = int(os.environ["EVAL_SEED"])
torch.manual_seed(seed)
torch.cuda.manual_seed_all(seed)
np.random.seed(seed)
if "RECOVERY_POLICY" in os.environ:  # the only file the testbed opens with torch.jit.load
    load, ours = torch.jit.load, os.environ["RECOVERY_POLICY"]
    torch.jit.load = lambda _: print("using our recovery policy", ours) or load(ours)
sys.path.insert(0, os.path.join(os.environ["ABS_GYM"], "scripts"))
import testbed

args = testbed.get_args()
args.seed = seed  # play sets the seed again while making the simulator, to 1 if none is given
testbed.play(args)
sys.stdout.flush()
os._exit(0)  # Isaac Gym can crash while closing, after the work is done

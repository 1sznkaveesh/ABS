"""Scale probe: real go1_pos_rough TRAINING env (full curriculum terrain, 10x12
trimeshes — NOT the 3x3 flat testbed override) at various num_envs.

IMPORTANT: Isaac Gym allows exactly one gym instance per process (PhysX
Foundation). Run probe for ONE value of N per process via PROBE_N env var.

Measures, for each candidate env count:
  - env creation wall time
  - peak GPU memory (torch allocator + nvidia-smi)
  - env.step throughput (steps/s)
  - iteration-equivalent cadence (48 steps/iter) and projected paper-scale
    training wall time (800 iters, per paper ~convergence)

Purpose: BASELINE TRAINING FEASIBILITY (compute-constrained), NOT reproduction.
"""
import os, sys, time, subprocess
import isaacgym  # before torch
import torch

LEGGED = "/home/kaveesh/New/experiments/ABS/repo/training/legged_gym"
sys.path.insert(0, os.path.join(LEGGED, "legged_gym"))
os.chdir(os.path.join(LEGGED, "legged_gym"))

from legged_gym.envs import *   # order matters (circular import)
from legged_gym.utils import get_args, task_registry

def nvidia_vram_mib():
    try:
        out = subprocess.run(
            ["nvidia-smi", "--query-gpu=memory.used", "--format=csv,noheader,nounits"],
            capture_output=True, text=True).stdout.strip().split("\n")
        return int(out[0])
    except Exception:
        return -1

def probe(n_envs, steps=240):
    args = get_args()
    args.task = "go1_pos_rough"
    args.num_envs = n_envs
    args.headless = True
    args.seed = 42
    torch.manual_seed(42)
    t0 = time.time()
    env, env_cfg = task_registry.make_env(name=args.task, args=args)
    t_create = time.time() - t0
    torch.cuda.synchronize()
    peak_alloc = torch.cuda.max_memory_allocated() / 2**20
    vram_used = nvidia_vram_mib()

    obs = env.get_observations()
    act = torch.zeros(n_envs, env.num_actions, device=env.device)
    t0 = time.time()
    wall = [t0]
    for i in range(steps):
        obs, _, rew, dones, infos = env.step(act)
        if i % 48 == 0:
            torch.cuda.synchronize()
            wall.append(time.time())
    torch.cuda.synchronize()
    dt = time.time() - t0
    steps_s = steps / dt
    iter_s = 48 / steps_s
    proj_800 = iter_s * 800 / 60
    print("N=%-5d create=%6.1fs  steps/s=%7.0f  iter=%.3fs  "
          "proj800iters=%.1fmin  peak_alloc=%6.0fMiB  vram_used=%6.0fMiB"
          % (n_envs, t_create, steps_s, iter_s, proj_800, peak_alloc, vram_used))
    per_iter = ["%.2fs" % (wall[i+1]-wall[i]) for i in range(len(wall)-1)]
    print("  first iterations: " + " ".join(per_iter))
    return dict(n=n_envs, t_create=t_create, steps_s=steps_s,
                iter_s=iter_s, proj800=proj_800,
                peak_alloc=peak_alloc, vram_used=vram_used)

if __name__ == "__main__":
    n = int(os.environ.get("PROBE_N", "128"))
    print("=== go1_pos_rough TRAINING-env scale probe: N=%d (seed 42) ===" % n)
    result = probe(n)
    print("=== result: %r ===" % result)

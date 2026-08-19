# REPOSITORY_AUDIT.md — paper → code mapping for ABS

- **Canonical repo**: `https://github.com/LeCAR-Lab/ABS` (cloned to
  `/home/kaveesh/New/experiments/ABS/repo`).
- **Original repo** `TairanHe/ABS` is **HTTP 404** (deleted/private). The paper's
  title block already points to `LeCAR-Lab/ABS`. `LeCAR-Lab` is the authors' CMU
  lab org; README states "Official Implementation". Treated as authoritative (B).
- **HEAD commit**: `9b95329ffb823c15dead02be620ff96938e4d0a3` (main, clean).
- **Framework**: legged_gym-style Isaac Gym envs + a forked `rsl_rl` (PPO / PPO-Lagrangian).
- **Robot**: Unitree Go1. **License**: CC BY-NC 4.0.

## 1. Layout

```
repo/
├── README.md                     # authoritative install/train/deploy instructions
├── images/                       # figures
├── deployment/                   # real-robot: C++ SDK, ROS, ZED, onnx converter, 3D prints
│   └── src/abs_src/…             # publisher_depthimg_linvel.py, depth_obstacle_depth_goal_ros.py, etc.
└── training/
    ├── legged_gym/               # Isaac Gym envs + scripts (installed `pip install -e`)
    │   └── legged_gym/
    │       ├── envs/{base,go1,…} # legged_robot_pos.py (agile), legged_robot_rec.py (recovery)
    │       ├── scripts/          # train.py, play.py, testbed.py (RA core), camrec.py, train_depth_resnet.py
    │       └── resources/        # go1 urdf, objects, actuator nets, recover_v*_*.pt (recovery priors)
    └── rsl_rl/                   # RL algorithms fork (ppo.py, ppo_lagrangian.py, actor_critic*.py)
```

## 2. Mapping table (paper → code)

| Paper component | Repo implementation | Verified? |
|---|---|---|
| Agile policy | `envs/base/legged_robot_pos.py` + `envs/go1/go1_pos_config.py`, task `go1_pos_rough`, PPO actor MLP[512,256,128] | yes |
| RA value network | `scripts/testbed.py` `ra_vf` MLP[19,64,64,1]+Tanh; trained via `--trainRA` | yes |
| RA dataset + Bellman target | `scripts/testbed.py` ring buffers + `--trainRA` loop (L500-570) | yes |
| Policy switching (threshold) | `scripts/testbed.py` L318-357 (`--testRA`) | yes |
| Twist search (Eq.21) | `scripts/testbed.py` L337-350 | yes |
| Recovery policy | `envs/base/legged_robot_rec.py` + `envs/go1/go1_rec_config.py`, task `go1_rec_rough`; at test uses bundled `resources/policy/recover_v4_twist.pt` | yes |
| Ray-prediction network | `scripts/camrec.py` (data) + `scripts/train_depth_resnet.py` (ResNet-18) | yes |
| Exteroception rays (sim) | `sensors.ray2d` in `go1_pos_config.py`, `circle_ray_query` | yes |
| PPO / PPO-Lagrangian | `rsl_rl/algorithms/{ppo.py,ppo_lagrangian.py}` | yes |
| LAG baseline | task `go1_pos_rough_ppo_lagrangian` | yes |

## 3. Bundled artifacts / checkpoints

- **No trained agile or RA checkpoints are bundled.** `.gitignore` excludes `logs/`,
  `runs/`, `depth_data/`, `depth_logs/`. So agile + RA must be trained from scratch.
- **Recovery policies ARE bundled** as TorchScript priors:
  `resources/policy/recover_v{1_back,2_twist,3_twist,4_twist}.pt`.
  `testbed.py --testRA` loads `recover_v4_twist.pt`.
- Actuator net: `resources/actuator_nets/anydrive_v3_lstm.pt` (anydrive, not used by go1 PD).
- Robot/obstacle assets: `resources/robots/go1/urdf/go1.urdf`, `resources/objects/cylindar.urdf`.

## 4. Runtime dependencies (verified working)

- Isaac Gym **1.0rc4 (Preview 4)** — must import before torch; needs `LD_LIBRARY_PATH`.
- torch 2.2.2+cu121, numpy 1.23.5, tensorboard 2.14.0 (in `abs` env).
- `rsl_rl` + `legged_gym` installed `pip install -e --no-deps` into `abs` env.

## 5. Follow-ups still open (for later phases, not blocking Phase-1 smoke)

- Full verification of `train_depth_resnet.py` + `camrec.py` behavior (ray-prediction
  stage) — only needed for deployment-grade perception, not for the RA baseline.
- Deployment (`deployment/`) is out of scope for simulation reproduction.

HERA v0.4.2 PPO from bc_pose (MJX, 32 episodes per cell, same reset states per policy; v0.2 success metric). MJX only: re-check on CPU before claiming.

| policy / condition / mode | success (v0.2) | success any step | coverage % | safety terms | final state ok | max drift mm | grasp frac | v0.2 return |
|---|---|---|---|---|---|---|---|---|
| bc_pose / A / det | 0/32 | 0/32 | 78.6 ± 4.8 | 0 (-) | 32 | 0.8 | 0.35 | 7.39 |
| bc_pose / A / sto | 0/32 | 0/32 | 37.0 ± 29.4 | 1 (arm_collision:1) | 7 | 1.3 | 0.19 | 3.13 |
| bc_pose / C / det | 0/32 | 0/32 | 60.3 ± 13.7 | 0 (-) | 31 | 52.0 | 0.37 | -18.51 |
| bc_pose / C / sto | 0/32 | 0/32 | 31.8 ± 27.0 | 5 (arm_collision:2,force_limit:2,plate_tilted:1) | 11 | 68.5 | 0.21 | -16.48 |
| bc_pose / C_rand / det | 0/32 | 0/32 | 65.6 ± 11.3 | 1 (arm_collision:1) | 28 | 49.4 | 0.37 | -18.54 |
| bc_pose / C_rand / sto | 0/32 | 0/32 | 41.1 ± 25.2 | 4 (arm_collision:4) | 11 | 62.0 | 0.22 | -16.35 |
| ppo_final / A / det | 0/32 | 0/32 | 3.9 ± 4.6 | 0 (-) | 0 | 0.0 | 0.00 | -0.06 |
| ppo_final / A / sto | 0/32 | 0/32 | 22.4 ± 13.8 | 0 (-) | 0 | 0.4 | 0.01 | 1.71 |
| ppo_final / C / det | 0/32 | 0/32 | 4.5 ± 3.4 | 0 (-) | 0 | 0.3 | 0.00 | -0.31 |
| ppo_final / C / sto | 0/32 | 0/32 | 18.9 ± 11.8 | 0 (-) | 1 | 15.0 | 0.01 | -8.92 |
| ppo_final / C_rand / det | 0/32 | 0/32 | 25.3 ± 8.2 | 0 (-) | 0 | 1.8 | 0.00 | -0.19 |
| ppo_final / C_rand / sto | 0/32 | 0/32 | 35.1 ± 12.4 | 0 (-) | 1 | 18.3 | 0.01 | -7.79 |
| ppo_best_it70 / A / det | 3/32 | 3/32 | 81.9 ± 8.8 | 0 (-) | 26 | 0.9 | 0.44 | 7.71 |
| ppo_best_it70 / A / sto | 0/32 | 0/32 | 30.7 ± 34.3 | 0 (-) | 9 | 1.4 | 0.26 | 2.51 |
| ppo_best_it70 / C / det | 0/32 | 0/32 | 80.5 ± 5.7 | 3 (arm_collision:2,force_limit:1) | 29 | 32.7 | 0.33 | -12.49 |
| ppo_best_it70 / C / sto | 0/32 | 0/32 | 28.9 ± 28.7 | 2 (arm_collision:2) | 14 | 53.9 | 0.27 | -16.79 |
| ppo_best_it70 / C_rand / det | 0/32 | 0/32 | 71.4 ± 20.1 | 2 (arm_collision:1,plate_tilted:1) | 25 | 32.7 | 0.37 | -13.23 |
| ppo_best_it70 / C_rand / sto | 0/32 | 0/32 | 38.9 ± 28.1 | 3 (arm_collision:3) | 13 | 46.7 | 0.27 | -15.86 |

best in-training checkpoint: {'iter': 70, 'success': 0.015625, 'safety': 0.015625, 'coverage': 0.7467921783681959, 'kl_bc': 0.012668699026107788}

Stage wall times (s): {"eval_bc_pose": 766.7, "ppo": 4257.3, "eval_ppo_final": 536.2, "eval_ppo_best_it70": 109.1}

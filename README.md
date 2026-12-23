# Vibration-Aware Trajectory Tracking for a Belt-Driven 3-DOF Cartesian Robot

EL4033 Robotics group project. The robot is a Creality Ender-3 V2 modelled as two masses joined by a belt on X and Y. Only the motor encoder is measured. Five controllers are compared on the same plant and trajectories: PID with feedforward, ZV and ZVD input shaping, MPC with a Kalman filter, and a residual reinforcement learning policy (PPO) with a Kalman filter.

## Run

**MATLAB** (no toolbox needed, tested in R2024b): open `simulasi_kontroler.m` and press Run. It takes about a minute and writes figures and tables to `hasil_matlab/`. Then run `grafik_evaluasi.m` for the figures in `hasil_akhir/`.

**Python** (3.10 or newer):

```bash
python -m venv .venv
.venv\Scripts\activate                  # Linux/macOS: source .venv/bin/activate
pip install -r requirements.txt
python bandingkan_kontroler.py          # all controllers, about 5-8 minutes
python mpc_kalman.py                    # MPC computation time, constraint test, stability
python eval_rl.py                       # three RL variants on every trajectory
python evaluasi_akhir.py                # final evaluation on 27 plants, about 5 minutes, writes hasil_akhir/
python penyetelan_pid.py                # retunes the PID gains for the Ender-3 V2 parameters
python waktu_komputasi.py               # computation time of MPC and RL
python stiffness_sweep.py               # RL error against true belt stiffness
python analysis.py                      # observability, stability, bound on the RL action
```

The trained policies are in `models/`, so training is optional: `python train_rl.py` (add `--no-dr` or `--obs enc` for the other two variants). It takes about 1.5 minutes per axis and seed on a CPU.

## Files

| File | Content |
|---|---|
| `trajectories.py` | Robot parameters, square, zigzag, circle and speed-sweep trajectories |
| `baselines.py` | PID with feedforward, ZV and ZVD shapers |
| `mpc_kalman.py` | Linear MPC (40 ms horizon) with a Kalman filter and OSQP |
| `belt_env.py` | Two-mass simulator, encoder, Kalman filter, RL environment |
| `train_rl.py`, `eval_rl.py` | PPO training and evaluation (PyTorch, Stable-Baselines3) |
| `bandingkan_kontroler.py` | Comparison of all controllers, writes `hasil/` |
| `metrik.py`, `evaluasi_akhir.py` | Shared metrics and the final evaluation |
| `penyetelan_pid.py`, `waktu_komputasi.py` | PID retuning and timing |
| `simulasi_kontroler.m`, `policy_rl.mat` | The same simulation in MATLAB with the trained network weights (seed 0) |
| `laporan/` | Report sections in LaTeX (IEEEtran) |

## Main result

Square, 100 mm sides, 0.4 m/s, 10 m/s². Maximum contour error in mm:

| True plant | PID+FF | ZV | ZVD | MPC+KF | RL+KF |
|---|---|---|---|---|---|
| Same as model | 1.342 | 0.529 | 0.920 | 0.107 | 0.079 |
| Mass +30 %, stiffness -20 % | 2.981 | 2.074 | 1.347 | 1.324 | 1.270 |
| Mass -30 %, stiffness +20 % | 1.393 | 0.959 | 1.613 | 0.420 | 0.483 |
| Stiffness 38.5 kN/m (model: 8) | 0.486 | 0.594 | 1.350 | unstable | 1.519 |

The PID gains above were first chosen for an earlier set of robot parameters. With gains retuned for the Ender-3 V2 (`penyetelan_pid.py`) MPC and RL are still the best on the nominal plant, but at mass +30 %, stiffness -20 % ZV gives 0.862 mm and ZVD 0.599 mm, better than MPC and RL.

MPC and RL are close when the model is right. Both need a good estimate of the belt stiffness: MPC loses stability at about 12.5 kN/m, and RL becomes worse than PID+FF from 12 kN/m.

## Limits

- Simulation only. Dry friction, backlash and motor torque loss at speed are not modelled. Z is constant in every test.
- In MATLAB the MPC force limit is a simple clip, in Python a quadratic program. The two agree unless the limit is reached.
- If a parameter in `trajectories.py` changes, retrain the RL policies.

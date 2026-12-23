#kode untuk melatih RL dengan algoritma PPO di PyTorch dan terpisah untuk sumbu X dan Y


import argparse, csv, os, time
import numpy as np
import torch
from stable_baselines3 import PPO
from stable_baselines3.common.callbacks import BaseCallback
from belt_env import BeltVecEnv, random_reference, rollout

VAL = [random_reference(np.random.default_rng(10_000 + i)) for i in range(12)]   # validation set


def validate(axis, model):
    """Nozzle RMSE [mm] on held-out random references: (mean over all plants, nominal plant only)."""
    e = []
    for j, r in enumerate(VAL):                      # nominal, heavy/soft, light/stiff plant in turn
        o = rollout(axis, r, model, *[(1, 1), (1.3, 0.8), (0.7, 1.2)][j % 3], hold_s=0.1)
        e.append(np.sqrt(np.mean((o["ref"] - o["nozzle"]) ** 2)) * 1e3)
    return float(np.mean(e)), float(np.mean(e[::3]))


class ValCallback(BaseCallback):
    """Logs validation RMSE and keeps the best checkpoint.

    With randomisation the checkpoint is chosen on all validation plants. Without it only the nominal
    plant is used, so that run never gets information about model mismatch."""
    def __init__(self, axis, path, every, nominal_only):
        super().__init__()
        self.axis, self.path, self.every, self.next, self.best, self.log = axis, path, every, 0, 1e9, []
        self.pick = 1 if nominal_only else 0

    def _on_step(self): return True

    def _on_rollout_start(self):
        if self.num_timesteps >= self.next:
            self.check()
            self.next += self.every

    def check(self):
        v = validate(self.axis, self.model)
        self.log.append((self.num_timesteps, *v))
        if v[self.pick] < self.best:
            self.best = v[self.pick]
            self.model.save(self.path)

    def _on_training_end(self): self.check()


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--axis", nargs="+", default=["X", "Y"])
    ap.add_argument("--seeds", nargs="+", type=int, default=[0, 1, 2])
    ap.add_argument("--steps", type=float, default=1.5e6)
    ap.add_argument("--no-dr", action="store_true", help="switch domain randomisation off")
    ap.add_argument("--obs", choices=["kf", "enc"], default="kf")
    a = ap.parse_args()
    torch.set_num_threads(1)
    os.makedirs("models", exist_ok=True)
    tag = a.obs + ("-nodr" if a.no_dr else "-dr")
    dr = dict(mass_range=0, stiff_range=0, damp_range=0) if a.no_dr else {}
    for axis in a.axis:
        for seed in a.seeds:
            t0, name = time.time(), f"models/ppo_{axis}_{tag}_s{seed}"
            env = BeltVecEnv(axis, 64, seed=seed, obs_mode=a.obs, **dr)
            model = PPO("MlpPolicy", env, n_steps=256, batch_size=2048, n_epochs=8,
                        learning_rate=lambda f: 1e-3 * f + 5e-5, gamma=0.99 if a.obs == "kf" else 0.98, gae_lambda=0.95,
                        clip_range=0.2, ent_coef=0.0, seed=seed, device="cpu",
                        policy_kwargs=dict(net_arch=[64, 64], log_std_init=-1.0))
            cb = ValCallback(axis, name, every=100_000, nominal_only=a.no_dr)
            model.learn(int(a.steps), callback=cb)
            with open(name + "_curve.csv", "w", newline="") as f:
                csv.writer(f).writerows([("steps", "val_rmse_mm", "val_nominal_mm"), *cb.log])
            print(f"{name}: best validation RMSE {cb.best:.4f} mm, {time.time()-t0:.0f} s", flush=True)

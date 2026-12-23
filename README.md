# Vibration-Aware Trajectory Tracking for a Belt-Driven 3-DOF Cartesian Robot
A 3D printer moves its nozzle with a belt. When it turns a corner quickly, the belt stretches a little and the nozzle vibrates, so the printed corner is not sharp. The printer cannot see this, because the sensor only reads the motor and not the nozzle.

In this project we simulate a Creality Ender-3 V2 and compare several ways to reduce that error PID, input shaping (ZV and ZVD), MPC, and a reinforcement learning (RL) controller. All of them are tested on the same robot, with the same sensor and the same paths.

# software requirement

- MATLAB (we used R2024b, no extra toolbox needed)
- Python 3.10 or newer

You can start with MATLAB only. Python is needed if you want to repeat the full evaluation or train the RL controller yourself.

# Running the simulation in MATLAB

1. Download or clone this repository.
2. Open `simulasi_kontroler.m` in MATLAB.
3. Click **Run**. If MATLAB asks, choose **Change Folder**.
4. Wait for about one minute. The figures will show up, and they are also saved in the `hasil_matlab` folder.
5. To make the other figures, run `grafik_evaluasi.m` and `grafik_laporan.m` in the same way.

If everything works, the maximum error on the normal robot should be about 1.342 mm for PID and 0.072 mm for RL.

# Running the evaluation in Python
These steps are for Windows, using the Command Prompt.

1. Open a terminal in the project folder.
2. Create a virtual environment and activate it:

   ```bat
   python -m venv .venv
   .venv\Scripts\activate
   ```

   On Linux or macOS, activate it with `source .venv/bin/activate`.

3. Install the libraries. This can take a few minutes because PyTorch is quite large:

   ```bat
   python -m pip install -r requirements.txt
   ```

4. Run a short script first to check that the installation works:

   ```bat
   python analysis.py
   ```

5. Run the main evaluation. It takes around 5 minutes or more, depending on your computer:

   ```bat
   python evaluasi_akhir.py
   ```

6. The results are saved in the `hasil_akhir` folder. Run `grafik_evaluasi.m` in MATLAB to turn them into figures.

# Training the RL controller (optional step actually)

The trained models are already in the `models` folder, so you can skip this part. If you want to train them again, run:

```bat
python train_rl.py
```

This replaces the main models in the `models` folder, so make a copy of the folder first. The new results may be slightly different from ours.

# location of important things

- The robot parameters and the paths are in `trajectories.py`.
- PID, ZV and ZVD are in `baselines.py`.
- MPC and its Kalman filter are in `mpc_kalman.py`.
- The simulated robot used for RL is in `belt_env.py`, and the training is in `train_rl.py`.
- The final comparison is in `evaluasi_akhir.py`, and the way we measure the error is in `metrik.py`.
- `policy_rl.mat` contains the trained RL network for MATLAB. Please do not delete it, because the MATLAB simulation needs it.

The other Python files are for extra tests, such as retuning the PID, measuring the computation time, and changing the belt stiffness.

# What we found

We mainly look at how far the nozzle moves away from the path. On a 100 mm square at 0.4 m/s, the maximum error was 1.342 mm with PID, 0.529 mm with ZV, 0.107 mm with MPC and 0.077 mm with RL. The RL number is the average of three trained models, so it is slightly different from the MATLAB result, which uses only one.

MPC and RL are therefore very accurate when the robot matches the model. The result changes when the load is 30% heavier and the belt is 20% softer. In that case MPC and RL both have an error of about 1.3 mm, while ZVD with retuned settings has only 0.599 mm.

From these results, knowing the real belt stiffness is more important than choosing between MPC and RL.

# Limitations

- Everything here is a simulation. We have not tested it on a real printer.
- The belt stiffness is an assumed value, not a measured one.
- Dry friction, backlash and the loss of motor torque at high speed are not included.
- If you change the robot parameters in `trajectories.py`, the RL controller has to be trained again. The MATLAB file has its own copy of the parameters, so change them there too.

# GNC from Scratch

Small guidance, navigation and control projects in Python, built to learn how aircraft navigation works from the ground up: GPS positioning, Kalman filtering, sensor fusion, and statistical verification against a requirement. Each folder runs on its own and saves a plot.

| # | Project | Question it answers | Result |
|---|---|---|---|
| 01 | [GPS position solver](01_gps_solver) | Why does GPS need 4 satellites? | A few meters of position error; receiver clock bias recovered to ~0.01 µs |
| 02 | [Altitude Kalman filter](02_altitude_kf) | How does a Kalman filter blend a model with noisy sensors? | 0.32 m altitude error vs 2.99 m from the barometer alone |
| 03 | [GPS/IMU fusion](03_gps_imu_fusion) | How does an aircraft keep navigating when GPS drops out? | 16 m max error through a 40 s GPS outage vs 146 m for IMU-only |
| 04 | [Monte Carlo test](04_monte_carlo) | Does the navigation system meet its requirement across hundreds of random cases? | **Fails** (61.5% vs 95% required): unmodeled accelerometer bias |

![GPS/IMU fusion through a GPS outage](03_gps_imu_fusion/plots/fusion.png)

## How it fits together

All of the filters share one linear Kalman filter in [`gnc/kalman.py`](gnc/kalman.py), written in state-space notation:

```
x[k+1] = A x[k] + B u[k] + w      (process noise w, covariance Q)
y[k]   = C x[k] + n               (measurement noise n, covariance R)
```

Each project only defines its own `A, B, C, Q, R` in a `build_model()` function. The same filter code estimates altitude from a barometer in project 02 and 2D position from GPS in project 03.

## Run

```bash
pip install -r requirements.txt
python3 check_kalman.py                     # checks the filter against hand-worked numbers
cd 01_gps_solver && python3 gps_solver.py   # each project runs the same way
```

## How this was built

I built this with Claude (Anthropic's AI assistant), set up as a tutor rather than a code generator. The rules I gave it are in [`CLAUDE.md`](CLAUDE.md).

- **Claude wrote the scaffolding:** the flight and sensor simulations, the plotting, and the project READMEs. Each project left its core estimation code as a `TODO` for me.
- **I wrote the core algorithms:** Kalman filter predict and update, the Gauss-Newton GPS solver, the state-space models for the altitude and GPS/IMU filters, and the Monte Carlo pass/fail statistics.
- **On my code, Claude gave hints, explained concepts, and reviewed my work.** For example, its reviews caught a convergence history recorded one step late, and an `update` that overwrote the measurement before using it.

## Next step

Project 04 fails its requirement on purpose: the filter assumes the accelerometer has only random noise, but each simulated run has a constant bias, which grows into position error with time squared during an outage. The fix is to add accelerometer bias to the state, so GPS can estimate it while available and the filter can subtract it during an outage. That's the next thing I'm building.

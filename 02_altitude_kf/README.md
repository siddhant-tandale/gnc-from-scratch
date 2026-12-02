# 02: Altitude Kalman Filter

Estimates an aircraft's altitude and vertical speed by fusing a 100 Hz accelerometer with a noisy 10 Hz barometer, through a climb, level flight and a 3 degree glidepath descent.

- **Predict:** the accelerometer pushes the state forward. Uncertainty grows.
- **Update:** the barometer corrects it. Uncertainty shrinks.

![Altitude filter results](plots/altitude_kf.png)

## What I implemented

1. `predict()` and `update()` in [`../gnc/kalman.py`](../gnc/kalman.py). Check them with `python3 check_kalman.py` from the repo root.
2. `build_model()` in `altitude_kf.py`: the A, B, C, Q and R matrices.

## Run

```bash
python3 altitude_kf.py
```

## Experiments

- Set `Q_SCALE` to 0.01, then 100. Which one trusts the model more? Which plot gets noisier?
- Set `R_SCALE` to 0.01, then 100. Same question for the barometer.
- **Stretch:** set `ACCEL_BIAS = 0.05`. The error leaves the 3-sigma bound: the filter is confidently wrong. Fix it by adding the bias as a third state (it predicts as a constant, and B no longer carries it).

## What I learned

For this project I wrote the `build_model()` function, which creates the model matrices and noise covariances for an [altitude, speed] filter.

**Key:**
- n = number of states (2: altitude, speed)
- m = number of measurements (1: barometer)
- k = number of control inputs (1: accelerometer)

**Matrices:**
- **A (n × n):** the state transition matrix, which increases the altitude by v * DT and keeps the speed constant. It's n × n because it takes the state in and gives the state out.
- **B (n × k):** the control input matrix, which changes speed by a * DT and altitude by 0.5 * a * DT^2. It's n × k because it takes the acceleration in and returns a state change.
- **C (m × n):** the observation matrix, which picks out the altitude and ignores the speed. It's m × n because it takes the state in and gives an expected barometer reading out.
- **Q (n × n):** the process noise covariance, the uncertainty added to the prediction at each step, caused by accelerometer noise pushed through B. It's n × n because it has one uncertainty entry for every pair of states.
- **R (m × m):** the noise covariance of the barometer readings. It's m × m because it's the uncertainty of one measurement.

The entire project showed me how useful the Kalman filter is. For example, the barometer alone had an error of 2.99 m, while the filter reduced it to 0.32 m. It was also able to estimate vertical speed without using a speed sensor using the state transition matrix.

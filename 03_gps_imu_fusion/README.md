# 03: GPS/IMU Fusion With a GPS Outage

A 2D aircraft flight with a 50 Hz accelerometer and 1 Hz GPS. GPS drops out for 40 seconds. The filter keeps navigating on the IMU during the outage and snaps back when GPS returns. IMU-only dead reckoning is shown for comparison.

- **IMU:** fast and always available, but small errors integrate into position drift that grows with time squared.
- **GPS:** absolute and doesn't drift, but slow and can be lost or jammed.
- **Together:** each covers the other's weakness.

![Fusion results](plots/fusion.png)

## What I implemented

`build_model()` in `fusion.py`: the 4-state version of project 02's matrices.

## Run

```bash
python3 fusion.py
```

## Experiments

- Make the outage longer, e.g. `OUTAGE = (60.0, 150.0)`. How does the error grow?
- Change `seed` in `run_sim()`. Some runs have a bigger accelerometer bias. Does the error stay inside the 3-sigma bound?
- **Stretch:** add x and y accelerometer bias states (6 states total). GPS updates will then estimate the bias, and the outage error should shrink.

## What I learned

For this project I built upon the previous `build_model()` function, which creates the model matrices and noise covariances for a [px, py, vx, vy] filter. The matrices follow the same physics as project 02, extended to both the x and y axes.

**Key:**
- n = number of states (4: px, py, vx, vy)
- m = number of measurements (2: GPS x, GPS y)
- k = number of control inputs (2: accelerometer x, accelerometer y)

**Matrices:**
- **A (n × n):** the state transition matrix, which increases the positions by v * DT and keeps the velocity constant. It's n × n because it takes the state in and gives the state out.
- **B (n × k):** the control input matrix, which changes px by 0.5 * ax * DT^2 and vx by ax * DT. The same happens with py and vy but with ay. It's n × k because it takes the accelerations x and y and returns a state change.
- **C (m × n):** the observation matrix, which picks out the positions and ignores the velocities. It's m × n because it takes the state in and gives expected GPS readings out.
- **Q (n × n):** the process noise covariance, the uncertainty added to the prediction at each step, caused by accelerometer noise pushed through B. It's n × n because it has one uncertainty entry for every pair of states.
- **R (m × m):** the noise covariance of the GPS readings. It's m × m because it's the uncertainty of two measurements.

The entire project showed me how the Kalman filter is affected by the outage of one sensor. It had a maximum of 16.4 m error during the 40 s GPS outage. After the outage, the filter was able to bring it back down to 1.4 m within 10 s. IMU-only dead reckoning, with no GPS at all, drifted to 146 m by the end of the flight. During the outage, the filter's 3-sigma bound (its own estimate of how large its error could be) increases because there aren't any updates.

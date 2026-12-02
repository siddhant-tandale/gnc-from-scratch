"""1D Kalman filter: aircraft altitude from a noisy barometer and an accelerometer.

State x = [altitude h (m), vertical speed v (m/s)]
- Predict at 100 Hz using the accelerometer as a control input.
- Update at 10 Hz with the barometric altitude.

Run: python3 altitude_kf.py
"""
import sys
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np

sys.path.append(str(Path(__file__).resolve().parents[1]))
from gnc.kalman import predict, update  # noqa: E402

DT = 0.01            # IMU period, s (100 Hz)
BARO_EVERY = 10      # one baro reading every 10 IMU steps (10 Hz)
T_END = 240.0        # s
SIGMA_BARO = 3.0     # baro noise, m
SIGMA_ACCEL = 0.1    # accelerometer noise, m/s^2
ACCEL_BIAS = 0.0     # accelerometer bias, m/s^2. Stretch: set to 0.05 and watch the filter break
FPM = 196.85         # m/s to ft/min

# Tuning knobs: try 0.01 and 100 for each and watch the plots change.
Q_SCALE = 1.0
R_SCALE = 1.0

PLOTS = Path(__file__).parent / "plots"


def simulate(rng):
    """True flight: level, climb at 500 ft/min, level, 3 deg glidepath descent."""
    t = np.arange(0, T_END, DT)
    # (time s, vertical speed m/s) knots with 5 s ramps between phases
    knots_t = [0, 30, 35, 90, 95, 150, 155, 240]
    knots_v = [0, 0, 2.54, 2.54, 0, 0, -3.24, -3.24]
    v = np.interp(t, knots_t, knots_v)
    h = 300.0 + np.cumsum(v) * DT
    a = np.gradient(v, DT)

    accel_meas = a + ACCEL_BIAS + rng.normal(0, SIGMA_ACCEL, len(t))
    baro = np.full(len(t), np.nan)
    idx = np.arange(0, len(t), BARO_EVERY)
    baro[idx] = h[idx] + rng.normal(0, SIGMA_BARO, len(idx))
    return t, h, v, accel_meas, baro


def build_model():
    """Return A, B, C, Q, R for the [altitude, vertical speed] filter."""

    # State transition matrix - Altitude goes up by v * DT, vertical speed stays the same
    A = np.array([[1, DT],
                    [0, 1]])

    # Control input matrix - Accelerometer reading changes speed by a * DT, altitude by 0.5 * a * DT^2
    B = np.array([[0.5 * DT**2],
                    [DT]])

    # Observation matrix - We only measure altitude from the barometer
    C = np.array([[1, 0]])

    # Process noise covariance - We assume the accelerometer noise affects both altitude and speed
    Q = B @ B.T * SIGMA_ACCEL**2 * Q_SCALE

    # Measurement noise covariance - Barometer noise
    R = np.array([[SIGMA_BARO**2 * R_SCALE]])


    return A, B, C, Q, R


def run_filter(t, accel, baro):
    A, B, C, Q, R = build_model()
    x = np.array([baro[0], 0.0])
    P = np.diag([SIGMA_BARO**2, 1.0])
    xs, sig = np.zeros((len(t), 2)), np.zeros((len(t), 2))
    for k in range(len(t)):
        x, P = predict(x, P, A, Q, B, np.array([accel[k]]))
        if not np.isnan(baro[k]):
            x, P, _, _ = update(x, P, np.array([baro[k]]), C, R)
        xs[k], sig[k] = x, np.sqrt(np.diag(P))
    return xs, sig


def main():
    rng = np.random.default_rng(0)
    t, h, v, accel, baro = simulate(rng)
    xs, sig = run_filter(t, accel, baro)

    m = ~np.isnan(baro)
    rms_baro = np.sqrt(np.mean((baro[m] - h[m]) ** 2))
    rms_kf = np.sqrt(np.mean((xs[:, 0] - h) ** 2))
    inside = np.mean(np.abs(xs[:, 0] - h) < 3 * sig[:, 0]) * 100
    print(f"Altitude RMS error  baro alone: {rms_baro:.2f} m   Kalman filter: {rms_kf:.2f} m")
    print(f"Error inside the filter's 3-sigma bound {inside:.1f}% of the time")

    PLOTS.mkdir(exist_ok=True)
    fig, axs = plt.subplots(3, 1, figsize=(10, 9), sharex=True)
    axs[0].plot(t[m], baro[m], ".", ms=2, alpha=0.4, label="Baro")
    axs[0].plot(t, h, "k", lw=1.5, label="Truth")
    axs[0].plot(t, xs[:, 0], "r", lw=1, label="Kalman filter")
    axs[0].set(ylabel="Altitude (m)", title="Altitude: baro + accelerometer fusion")
    axs[0].legend()

    err = xs[:, 0] - h
    axs[1].plot(t, err, "r", lw=1, label="KF error")
    axs[1].fill_between(t, -3 * sig[:, 0], 3 * sig[:, 0], alpha=0.2, label="Filter's 3-sigma bound")
    axs[1].set(ylabel="Altitude error (m)")
    axs[1].legend()

    axs[2].plot(t, v * FPM, "k", lw=1.5, label="Truth")
    axs[2].plot(t, xs[:, 1] * FPM, "r", lw=1, label="Kalman filter")
    axs[2].set(xlabel="Time (s)", ylabel="Vertical speed (ft/min)")
    axs[2].legend()
    for ax in axs:
        ax.grid(True, alpha=0.3)
    fig.tight_layout()
    fig.savefig(PLOTS / "altitude_kf.png", dpi=150)
    print(f"Saved {PLOTS / 'altitude_kf.png'}")
    plt.show()


if __name__ == "__main__":
    main()

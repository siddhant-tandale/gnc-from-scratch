"""2D GPS/IMU fusion with a GPS outage.

State x = [px, py, vx, vy] in meters and m/s.
- Predict at 50 Hz with the accelerometer (already rotated into the map frame).
- Update at 1 Hz with GPS position, except during the outage.
Compares the fused filter against IMU-only dead reckoning.

Run: python3 fusion.py
"""
import sys
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np

sys.path.append(str(Path(__file__).resolve().parents[1]))
from gnc.kalman import predict, update  # noqa: E402

DT = 0.02              # IMU period, s (50 Hz)
GPS_EVERY = 50         # one GPS fix every 50 IMU steps (1 Hz)
T_END = 180.0          # s
SPEED = 60.0           # m/s, about 117 knots
SIGMA_GPS = 3.0        # GPS position noise, m
SIGMA_ACCEL = 0.2      # accelerometer noise, m/s^2
OUTAGE = (60.0, 100.0) # GPS lost between these times, s
PLOTS = Path(__file__).parent / "plots"


def true_trajectory():
    """A gently weaving flight path at constant speed."""
    t = np.arange(0, T_END, DT)
    turn_rate = 0.03 * np.sin(2 * np.pi * t / 60.0)          # rad/s
    heading = np.cumsum(turn_rate) * DT
    vel = SPEED * np.column_stack([np.cos(heading), np.sin(heading)])
    pos = np.cumsum(vel, axis=0) * DT
    acc = np.gradient(vel, DT, axis=0)
    return t, pos, vel, acc


def build_model():
    """Return A, B, C, Q, R for the 4-state [px, py, vx, vy] filter."""

    # State transition matrix (positions gain velocity*DT, velocities carry over)
    A = np.array([[1, 0, DT, 0],
                  [0, 1, 0, DT],
                  [0, 0, 1, 0],
                  [0, 0, 0, 1]])

    # Control input matrix (accelerometer inputs)
    B = np.array([[0.5 * DT**2, 0],
                  [0, 0.5 * DT**2],
                  [DT, 0],
                  [0, DT]])

    # Measurement matrix (GPS measures px and py)
    C = np.array([[1, 0, 0, 0],
                  [0, 1, 0, 0]])

    # Process noise covariance matrix
    Q = B @ B.T * SIGMA_ACCEL**2

    # Measurement noise covariance matrix
    R = np.diag([SIGMA_GPS**2] * 2)

    return A, B, C, Q, R


def run_sim(seed=0, outage=OUTAGE, accel_bias_sigma=0.05):
    """Simulate one flight and run the filter. Returns a dict of results."""
    rng = np.random.default_rng(seed)
    t, pos, vel, acc = true_trajectory()
    bias = rng.normal(0, accel_bias_sigma, 2)   # unknown to the filter
    accel = acc + bias + rng.normal(0, SIGMA_ACCEL, acc.shape)

    gps = np.full(pos.shape, np.nan)
    idx = np.arange(0, len(t), GPS_EVERY)
    gps[idx] = pos[idx] + rng.normal(0, SIGMA_GPS, (len(idx), 2))
    in_outage = (t >= outage[0]) & (t < outage[1])
    gps[in_outage] = np.nan

    A, B, C, Q, R = build_model()
    x = np.array([*gps[0], *vel[0]])
    P = np.diag([SIGMA_GPS**2] * 2 + [1.0] * 2)
    dr = x.copy()                                 # IMU-only dead reckoning
    est, imu_only, sig = (np.zeros((len(t), 4)), np.zeros((len(t), 4)), np.zeros(len(t)))
    for k in range(len(t)):
        x, P = predict(x, P, A, Q, B, accel[k])
        dr = A @ dr + B @ accel[k]
        if not np.isnan(gps[k, 0]):
            x, P, _, _ = update(x, P, gps[k], C, R)
        est[k], imu_only[k] = x, dr
        sig[k] = np.sqrt(P[0, 0] + P[1, 1])

    return dict(t=t, pos=pos, gps=gps, est=est, imu_only=imu_only, sig=sig,
                err=np.linalg.norm(est[:, :2] - pos, axis=1),
                imu_err=np.linalg.norm(imu_only[:, :2] - pos, axis=1),
                in_outage=in_outage, bias=bias)


def main():
    r = run_sim()
    t, o = r["t"], r["in_outage"]
    print(f"Accelerometer bias this run: {r['bias'].round(3)} m/s^2")
    print(f"Max fused error during the {OUTAGE[1] - OUTAGE[0]:.0f} s outage: {r['err'][o].max():.1f} m")
    print(f"Fused error 10 s after GPS returns: {r['err'][np.searchsorted(t, OUTAGE[1] + 10)]:.1f} m")
    print(f"IMU-only error at the end: {r['imu_err'][-1]:.0f} m")

    PLOTS.mkdir(exist_ok=True)
    fig, (ax1, ax2) = plt.subplots(2, 1, figsize=(10, 9))
    ax1.plot(r["pos"][:, 0] / 1000, r["pos"][:, 1] / 1000, "k", lw=2, label="Truth")
    ax1.plot(r["gps"][:, 0] / 1000, r["gps"][:, 1] / 1000, ".", ms=3, label="GPS (1 Hz)")
    ax1.plot(r["imu_only"][:, 0] / 1000, r["imu_only"][:, 1] / 1000, "--", label="IMU only")
    ax1.plot(r["est"][:, 0] / 1000, r["est"][:, 1] / 1000, "r", lw=1, label="Kalman filter")
    ax1.plot(r["pos"][o, 0] / 1000, r["pos"][o, 1] / 1000, color="orange", lw=6, alpha=0.4,
             label="GPS outage")
    ax1.set(xlabel="East (km)", ylabel="North (km)", title="GPS/IMU fusion")
    ax1.axis("equal")
    ax1.legend()

    ax2.semilogy(t, r["imu_err"], "--", label="IMU only")
    ax2.semilogy(t, r["err"], "r", lw=1, label="Kalman filter")
    ax2.semilogy(t, 3 * r["sig"], "g", lw=1, label="Filter's 3-sigma bound")
    ax2.axvspan(*OUTAGE, color="orange", alpha=0.2, label="GPS outage")
    ax2.set(xlabel="Time (s)", ylabel="Position error (m)")
    ax2.legend()
    for ax in (ax1, ax2):
        ax.grid(True, alpha=0.3)
    fig.tight_layout()
    fig.savefig(PLOTS / "fusion.png", dpi=150)
    print(f"Saved {PLOTS / 'fusion.png'}")
    plt.show()


if __name__ == "__main__":
    main()

"""Monte Carlo test of the GPS/IMU filter from project 03.

Requirement under test: position error stays under REQUIREMENT_M during any
GPS outage up to 40 s long. Each run randomizes the sensor noise, the
accelerometer bias, and when and how long GPS is lost.

Run: python3 monte_carlo.py   (takes about a minute)
"""
import sys
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np

sys.path.append(str(Path(__file__).resolve().parents[1] / "03_gps_imu_fusion"))
from fusion import DT, run_sim  # noqa: E402

N_RUNS = 200
REQUIREMENT_M = 50.0
MAX_OUTAGE = 40.0
PLOTS = Path(__file__).parent / "plots"


def main():
    rng = np.random.default_rng(42)
    max_errs = np.zeros(N_RUNS)
    n_steps = int(MAX_OUTAGE / DT)
    traces = np.full((N_RUNS, n_steps), np.nan)   # error vs time since GPS was lost

    for i in range(N_RUNS):
        length = rng.uniform(10, MAX_OUTAGE)
        start = rng.uniform(30, 120)
        r = run_sim(seed=i, outage=(start, start + length))
        e = r["err"][r["in_outage"]]
        max_errs[i] = e.max()
        traces[i, :len(e)] = e[:n_steps]
        if (i + 1) % 50 == 0:
            print(f"  {i + 1}/{N_RUNS} runs done")

    # Compute pass rate, 95th percentile, and worst-case error
    pass_rate = np.mean(max_errs <= REQUIREMENT_M)
    p95 = np.percentile(max_errs, 95)
    worst = max_errs.max()

    print(f"\nRequirement: error <= {REQUIREMENT_M:.0f} m during GPS outages up to {MAX_OUTAGE:.0f} s")
    print(f"Pass rate: {pass_rate * 100:.1f}% of {N_RUNS} runs")
    print(f"95th percentile max error: {p95:.1f} m    worst case: {worst:.1f} m")
    print("PASS" if pass_rate >= 0.95 else "FAIL: requirement not met 95% of the time")

    PLOTS.mkdir(exist_ok=True)
    traces = traces[:, np.sum(~np.isnan(traces), axis=0) >= 20]   # keep times at least 20 runs reached
    tt = np.arange(traces.shape[1]) * DT
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12, 4.5))
    ax1.plot(tt, traces.T, color="gray", lw=0.5, alpha=0.3)
    ax1.plot(tt, np.nanpercentile(traces, 95, axis=0), "r", lw=2, label="95th percentile")
    ax1.axhline(REQUIREMENT_M, color="k", ls="--", label="Requirement")
    ax1.set(xlabel="Time since GPS lost (s)", ylabel="Position error (m)",
            title=f"{N_RUNS} randomized runs")
    ax1.legend()
    ax2.hist(max_errs, bins=30)
    ax2.axvline(REQUIREMENT_M, color="k", ls="--", label="Requirement")
    ax2.set(xlabel="Max error during outage (m)", ylabel="Runs", title=f"Pass rate {pass_rate * 100:.0f}%")
    ax2.legend()
    for ax in (ax1, ax2):
        ax.grid(True, alpha=0.3)
    fig.tight_layout()
    fig.savefig(PLOTS / "monte_carlo.png", dpi=150)
    print(f"Saved {PLOTS / 'monte_carlo.png'}")
    plt.show()


if __name__ == "__main__":
    main()

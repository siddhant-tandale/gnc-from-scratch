"""Solve receiver position AND clock bias from satellite pseudoranges.

Each satellite gives one pseudorange: true distance + clock bias + noise.
Unknowns: x, y, z, b (b = clock bias in meters = speed of light * clock error).
Four unknowns need at least four satellites.

Run: python3 gps_solver.py
"""
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np

C = 299_792_458.0          # speed of light, m/s
R_EARTH = 6_378_137.0      # m (spherical Earth, good enough here)
R_GPS = 26_560_000.0       # GPS orbit radius from Earth's center, m
SIGMA_RANGE = 3.0          # pseudorange noise, m
MIN_ELEVATION_DEG = 15.0   # satellites below this are blocked by terrain
PLOTS = Path(__file__).parent / "plots"


def geodetic_to_ecef(lat_deg, lon_deg, alt_m):
    """Latitude/longitude/altitude to Earth-centered x, y, z (spherical Earth)."""
    lat, lon = np.radians(lat_deg), np.radians(lon_deg)
    r = R_EARTH + alt_m
    return r * np.array([np.cos(lat) * np.cos(lon), np.cos(lat) * np.sin(lon), np.sin(lat)])


def make_satellites(receiver, n, rng):
    """Random satellite positions that are above the receiver's horizon."""
    up = receiver / np.linalg.norm(receiver)
    sats = []
    while len(sats) < n:
        d = rng.normal(size=3)
        sat = R_GPS * d / np.linalg.norm(d)
        los = (sat - receiver) / np.linalg.norm(sat - receiver)
        if np.degrees(np.arcsin(los @ up)) > MIN_ELEVATION_DEG:
            sats.append(sat)
    return np.array(sats)


def simulate_pseudoranges(sats, receiver, clock_bias_s, rng):
    """What the receiver measures: true range + clock bias (in meters) + noise."""
    true_range = np.linalg.norm(sats - receiver, axis=1)
    return true_range + C * clock_bias_s + rng.normal(0, SIGMA_RANGE, len(sats))


def solve_position(sats, rho, iters=10):
    """Iterative least squares (Gauss-Newton) for state = [x, y, z, b].

    The range equation is nonlinear, so we linearize around the current guess,
    solve for a correction, and repeat. Starting at Earth's center works fine.

    Returns (state, history) where history holds the state after each iteration.
    """
    state = np.zeros(4)
    history = []
    for _ in range(iters):
        # Unpack the current state into position and clock bias
        p, b = state[:3], state[3]

        # Difference between satellite positions and receiver position
        diff = sats - p

        # Compute the ranges (Euclidean distances) from the receiver to each satellite
        ranges = np.linalg.norm(diff, axis=1)

        # Compute the distance from the receiver to each satellite with the clock bias added
        pseudorange_predicted = ranges + b

        # Compute the residuals between the measured pseudoranges and the predicted pseudoranges
        residual = rho - pseudorange_predicted

        # Compute the Jacobian matrix H to determine which direction to move in the state space
        H = np.hstack([-diff / ranges[:, np.newaxis], np.ones((len(sats), 1))])

        # Solve for the state update using least squares, which minimizes the sum of squared residuals
        correction, _, _, _ = np.linalg.lstsq(H, residual, rcond=None)

        # Update the state with the computed correction
        state += correction

        # Store the current state in the history for later analysis
        history.append(state.copy())

    return state, history


def main():
    rng = np.random.default_rng(1)
    receiver = geodetic_to_ecef(37.4, -122.08, 10.0)   # Mountain View
    clock_bias_s = 1e-4                                 # 100 microseconds, ~30 km of range error!

    print(f"True clock bias: {clock_bias_s * 1e6:.1f} us = {C * clock_bias_s / 1000:.1f} km of range\n")
    print(" sats | position error (m) | estimated clock bias (us)")
    for n in [4, 5, 6, 8, 10]:
        sats = make_satellites(receiver, n, rng)
        rho = simulate_pseudoranges(sats, receiver, clock_bias_s, rng)
        state, _ = solve_position(sats, rho)
        err = np.linalg.norm(state[:3] - receiver)
        print(f"  {n:2d}  | {err:18.2f} | {state[3] / C * 1e6:10.3f}")

    # Average error vs number of satellites over many random geometries
    counts = list(range(4, 13))
    mean_err = []
    for n in counts:
        errs = []
        for _ in range(200):
            sats = make_satellites(receiver, n, rng)
            rho = simulate_pseudoranges(sats, receiver, clock_bias_s, rng)
            state, _ = solve_position(sats, rho)
            errs.append(np.linalg.norm(state[:3] - receiver))
        mean_err.append(np.median(errs))

    # Convergence of one solve
    sats = make_satellites(receiver, 8, rng)
    rho = simulate_pseudoranges(sats, receiver, clock_bias_s, rng)
    _, history = solve_position(sats, rho)
    conv = [np.linalg.norm(s[:3] - receiver) for s in history]

    PLOTS.mkdir(exist_ok=True)
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(11, 4))
    ax1.semilogy(range(1, len(conv) + 1), conv, "o-")
    ax1.set(xlabel="Iteration", ylabel="Position error (m)", title="Gauss-Newton convergence (8 sats)")
    ax1.grid(True, which="both", alpha=0.3)
    ax2.plot(counts, mean_err, "o-")
    ax2.set(xlabel="Number of satellites", ylabel="Median position error (m)",
            title="More satellites, better geometry")
    ax2.grid(True, alpha=0.3)
    fig.tight_layout()
    fig.savefig(PLOTS / "gps_solver.png", dpi=150)
    print(f"\nSaved {PLOTS / 'gps_solver.png'}")
    plt.show()


if __name__ == "__main__":
    main()

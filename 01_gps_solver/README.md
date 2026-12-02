# 01: GPS Position Solver

Solves a receiver's position and clock error from satellite pseudoranges using iterative least squares.

**Why 4 satellites:** the receiver's quartz clock is off from GPS time by an unknown amount, so every measured range is off by the same distance. That clock bias is a fourth unknown alongside x, y and z, and each satellite gives one equation.

![GPS solver results](plots/gps_solver.png)

## What I implemented

`solve_position()` in `gps_solver.py`: one Gauss-Newton step per loop (predicted pseudorange, residual, Jacobian, least squares correction).

## Run

```bash
python3 gps_solver.py
```

## Experiments

- Set `clock_bias_s` to 0 and solve with only x, y, z (drop the last column of H). Does 3 satellites work now?
- Raise `MIN_ELEVATION_DEG` to 40 (satellites bunched overhead). What happens to the error? Look up "dilution of precision".

## What I learned

For this project, I wrote the `solve_position()` function. It takes as input the satellite positions (x, y, z), the satellite ranges that the receiver measures, which are off by the clock's bias (pseudoranges), and the number of iterations. It returns the state of the receiver and its history over the specified number of iterations.

Each iteration:

1. I converted the positions of each satellite and the receiver's current guess into the ranges between them, and added the current guess of the clock error.
2. I compared the measured pseudoranges to the ones predicted in the previous step.
3. I computed the Jacobian matrix to determine where the receiver should move in space, and solved for the update using the least squares algorithm.
4. I added the correction to the state and added it to a history array.

This repeats for the specified number of iterations, which allows the position error to converge to a few meters, limited by the measurement noise.

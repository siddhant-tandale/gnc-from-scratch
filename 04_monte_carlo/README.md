# 04: Monte Carlo Test

Runs project 03's filter 200 times, each with different sensor noise, accelerometer bias, and GPS outage timing and length (10 to 40 s). Then it checks a requirement: **position error stays under 50 m during the outage in at least 95% of runs.**

One good-looking run proves little. Safety-critical navigation has to be shown to work statistically across the conditions it will meet.

![Monte Carlo results](plots/monte_carlo.png)

## What I implemented

The pass rate, 95th percentile and worst-case statistics in `monte_carlo.py`.

## Run

```bash
python3 monte_carlo.py    # about a minute
```

## Experiments

- The baseline filter **fails** the requirement. Why? Look at which runs fail (big bias, long outage?).
- After the bias-state stretch in project 03, rerun this. Does it pass now?

## What I learned

For this project I wrote a small part of the main function, which tests the filter from project 03 to verify it works across 200 randomized runs, not just once.

The pass rate is the percentage of test runs for which the maximum position error stayed under the requirement of 50 m. I got 61.5%. The requirement is 95%, so it fails.

The 95th percentile is the maximum error that 95% of the runs stayed below. I got 112.1 m, while the requirement needed 50 m or less. This also fails.

The worst case statistic was the largest error from the worst run, which was 213.7 m.

**Insight:** These tests failed for one major reason. Each run had an accelerometer bias, which the filter did not account for because it only models random noise. This constant acceleration error grew into position error with time squared, so it grows quadratically the longer the outage lasts. To fix this, I would add the bias as extra states, so that GPS can estimate it while it's available and the filter can correct for it during the outage.

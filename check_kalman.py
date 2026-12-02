"""Quick check of gnc/kalman.py against numbers worked out by hand.

Run: python3 check_kalman.py
"""
import numpy as np

from gnc.kalman import predict, update

# 1D case, easy to do on paper:
#   predict: x = 1*0 = 0, P = 1*1*1 + 0.5 = 1.5
#   update with y = 1, R = 1.5: S = 3, K = 0.5, x = 0.5, P = 0.75
x, P = np.array([0.0]), np.array([[1.0]])
A, Q = np.array([[1.0]]), np.array([[0.5]])
C, R = np.array([[1.0]]), np.array([[1.5]])

x, P = predict(x, P, A, Q)
assert np.allclose(x, [0.0]) and np.allclose(P, [[1.5]]), f"predict wrong: x={x}, P={P}"

x, P, e, S = update(x, P, np.array([1.0]), C, R)
assert np.allclose(e, [1.0]), f"innovation wrong: {e}"
assert np.allclose(S, [[3.0]]), f"S wrong: {S}"
assert np.allclose(x, [0.5]) and np.allclose(P, [[0.75]]), f"update wrong: x={x}, P={P}"

# Control input: position/velocity with acceleration u = 2 over dt = 1
A2 = np.array([[1.0, 1.0], [0.0, 1.0]])
B2 = np.array([[0.5], [1.0]])
x2, _ = predict(np.array([0.0, 1.0]), np.eye(2), A2, np.zeros((2, 2)), B2, np.array([2.0]))
assert np.allclose(x2, [2.0, 3.0]), f"control input wrong: {x2}"

print("All Kalman filter checks passed.")

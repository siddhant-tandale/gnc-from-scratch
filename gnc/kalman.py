"""Linear Kalman filter: the two steps every project in this repo uses.

Shapes: n = number of states, m = number of measurements.
"""
import numpy as np


def predict(x, P, A, Q, B=None, u=None):
    """Push the state and its uncertainty one time step forward with the model.

    x: state estimate, shape (n,)
    P: state covariance, shape (n, n)
    A: state transition matrix, shape (n, n)
    Q: process noise covariance, shape (n, n)
    B, u: optional control matrix (n, k) and input (k,), e.g. an accelerometer reading

    Returns (x_pred, P_pred).
    """

    # Predict next state
    x_pred = A @ x

    # If we have a control input matrix, apply it
    if B is not None and u is not None:
        x_pred += B @ u

    # Predict next covariance
    P_pred = A @ P @ A.T + Q

    return x_pred, P_pred


def update(x, P, y, C, R):
    """Correct the predicted state with a measurement y.

    y: measurement, shape (m,)
    C: measurement matrix, shape (m, n), maps state to what the sensor sees
    R: measurement noise covariance, shape (m, m)

    Returns (x_new, P_new, e, S) where e is the innovation and S its covariance.
    """

    # Predicted measurement based on current state estimate
    y_pred = C @ x

    # Difference between actual measurement and predicted measurement (innovation)
    e = y - y_pred

    # Innovation covariance
    S = C @ P @ C.T + R

    # Kalman gain
    K = P @ C.T @ np.linalg.inv(S)

    # Update state estimate
    x_new = x + K @ e

    # Update covariance estimate
    P_new = (np.eye(len(x)) - K @ C) @ P

    return x_new, P_new, e, S

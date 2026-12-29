"""Trained navigation policies of VortexNav.

A policy maps the six numbers sensed at the swimmer's body to its swimming speed and turning command:

    observation  [d_par, d_perp, u_par, u_perp, du_par, du_perp]
                 displacement to the target, flow velocity and its transverse gradient, all in the body frame
                 (par: along the heading, perp: 90 degrees to its left)
    action       [speed, turn]
                 swimming speed as a fraction of the speed limit, in [0, 1], and turning command in [-1, 1]

Lengths are in cylinder diameters and velocities in free-stream speeds.

    policy = Policy("twin")                 # single, twin or triple: the wake it was trained in
    speed, turn = policy(observation)       # one observation (6,) or a batch (N, 6)
"""

from pathlib import Path

import numpy as np

POLICY_DIR = Path(__file__).resolve().parent / "policies"


class Policy:
    """Two hidden layers of 128 units with a learned residual connection; returns the mean action."""

    def __init__(self, wake):
        with np.load(POLICY_DIR / f"{wake}.npz") as weights:
            self.w = {name: weights[name] for name in weights.files}

    def __call__(self, observation):
        w = self.w
        x = (np.asarray(observation, dtype=np.float64) - w["obs_mean"]) * w["obs_scale"]
        h1 = np.tanh(x @ w["W1"] + w["b1"])
        h2 = np.tanh(h1 @ w["W2"] + w["b2"]) + w["skip"] * h1 + w["b_skip"]
        turn, speed = np.moveaxis(np.tanh(h2 @ w["W3"] + w["b3"]), -1, 0)
        return (speed + 1) / 2, turn

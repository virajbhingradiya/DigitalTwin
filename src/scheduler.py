"""fleet maintenance scheduling under limited technician capacity.

risk[i, t] = p(machine i is in the failed state in period t if left alone).
x[i, t] = 1 repairs machine i at the start of period t, which costs `repair`
and removes its expected failed periods from t to the end of the horizon.
each failed period costs `failed_cost` (lost production), as in the simulator.
"""
from __future__ import annotations

import numpy as np
from scipy.optimize import Bounds, LinearConstraint, milp

from src.forecasting import forecast


def failure_risk(beliefs, transmat, periods):
    """risk (N, periods) from each machine's current belief and the transition matrix."""
    if periods < 1:
        raise ValueError('need at least one period')
    return np.array([[forecast(b, transmat, t)[-1] for t in range(periods)] for b in beliefs])


def _capacity(capacity, periods):
    cap = np.broadcast_to(np.asarray(capacity, dtype=float), (periods,))
    if np.any(cap < 0):
        raise ValueError('capacity must be non-negative')
    return cap


def _gain(risk, repair_cost, failed_cost):
    # cost change of repairing at t versus never: pay the repair, save the failed periods t..end.
    # ponytail: a repaired machine is assumed to stay up for the rest of a short horizon
    saved = np.cumsum(risk[:, ::-1], axis=1)[:, ::-1]
    return repair_cost - failed_cost * saved


def _check(risk):
    risk = np.asarray(risk, dtype=float)
    if risk.ndim != 2 or risk.shape[1] < 1:
        raise ValueError('risk must be a (machines, periods) array')
    return risk


def schedule_milp(risk, capacity, repair_cost=12.0, failed_cost=40.0):
    """optimal schedule (N, T) from a mixed-integer program."""
    risk = _check(risk)
    n, periods = risk.shape
    cap = _capacity(capacity, periods)
    once = np.kron(np.eye(n), np.ones(periods))        # each machine at most once
    per_period = np.kron(np.ones(n), np.eye(periods))  # each period at most cap[t]
    result = milp(_gain(risk, repair_cost, failed_cost).ravel(),
                  integrality=np.ones(n * periods), bounds=Bounds(0, 1),
                  constraints=[LinearConstraint(once, -np.inf, 1),
                               LinearConstraint(per_period, -np.inf, cap)])
    if not result.success:
        raise RuntimeError(f'milp failed: {result.message}')
    return np.round(result.x).reshape(n, periods).astype(int)


def schedule_greedy(risk, capacity, repair_cost=12.0, failed_cost=40.0):
    """baseline: each period, repair the machines most likely failed now, if worth it."""
    risk = _check(risk)
    n, periods = risk.shape
    cap = _capacity(capacity, periods)
    gain = _gain(risk, repair_cost, failed_cost)
    x = np.zeros((n, periods), dtype=int)
    for t in range(periods):
        free = [i for i in sorted(range(n), key=lambda i: risk[i, t], reverse=True) if x[i].sum() == 0 and gain[i, t] < 0]
        for i in free[:int(cap[t])]:
            x[i, t] = 1
    return x


def schedule_cost(x, risk, repair_cost=12.0, failed_cost=40.0):
    """expected cost of a schedule over the horizon (lower is better)."""
    risk = _check(risk)
    return float(failed_cost * risk.sum() + np.sum(x * _gain(risk, repair_cost, failed_cost)))

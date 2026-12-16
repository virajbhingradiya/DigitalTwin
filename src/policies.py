"""maintenance policies. each one maps a health belief to 'continue', 'inspect' or 'repair'."""
from __future__ import annotations

import numpy as np

from src.simulation import ACTIONS, Costs


def value_iteration(transitions, costs=Costs(), gamma=0.99, tol=1e-9, max_iter=100_000):
    """q-values (S, 3) of the fully observed mdp, columns in ACTIONS order.

    continue: pay run[s], move by the transition row.
    inspect:  same as continue plus the inspection fee (no value when the state is already known).
    repair:   pay the repair cost, start the next step healthy.
    """
    P = np.asarray(transitions, dtype=float)
    run = np.asarray(costs.run, dtype=float)
    value = np.zeros(len(P))
    for _ in range(max_iter):
        q_continue = run + gamma * P @ value
        q = np.column_stack([q_continue, q_continue + costs.inspect,
                             np.full(len(P), costs.repair + gamma * value[0])])
        new = q.min(axis=1)
        if np.max(np.abs(new - value)) < tol:
            return q
        value = new
    raise RuntimeError('value iteration did not converge')


class MaintenancePolicy:
    name = 'policy'
    uses_true_state = False  # only the oracle benchmark sets this

    def choose(self, belief):
        raise NotImplementedError


class OraclePolicy(MaintenancePolicy):
    """mdp optimum with the hidden state revealed: a benchmark, not deployable."""
    name = 'oracle_mdp'
    uses_true_state = True

    def __init__(self, q):
        self.q = np.asarray(q)

    def choose(self, belief):
        return ACTIONS[int(np.argmin(self.q[int(np.argmax(belief))]))]


class BeliefMDPPolicy(MaintenancePolicy):
    """qmdp: pick the action with the lowest belief-weighted q-value; inspect when unsure."""
    name = 'belief_mdp'

    def __init__(self, q, inspect_below=0.6):
        self.q = np.asarray(q)
        self.inspect_below = inspect_below

    def choose(self, belief):
        action = ACTIONS[int(np.argmin(np.asarray(belief) @ self.q))]
        # ponytail: confidence threshold stands in for value of information; a pomdp solver would price inspection properly
        if action != 'repair' and np.max(belief) < self.inspect_below:
            return 'inspect'
        return action


class ThresholdPolicy(MaintenancePolicy):
    """repair when p(critical or failed) passes a threshold."""
    name = 'threshold'

    def __init__(self, threshold=0.5):
        self.threshold = threshold

    def choose(self, belief):
        return 'repair' if np.sum(belief[-2:]) > self.threshold else 'continue'


class ReactivePolicy(MaintenancePolicy):
    """run to failure: repair only once the machine most likely failed."""
    name = 'reactive'

    def choose(self, belief):
        return 'repair' if int(np.argmax(belief)) == len(belief) - 1 else 'continue'

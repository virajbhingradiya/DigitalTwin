"""synthetic maintenance environment with a hidden health state.

every number here is an explicit assumption, not a measured value. results
from this module are simulated outcomes and are reported as such.
"""
from __future__ import annotations

from dataclasses import asdict, dataclass

import numpy as np

STATES = ('healthy', 'degraded', 'critical', 'failed')
ACTIONS = ('continue', 'inspect', 'repair')
FAILED = len(STATES) - 1

# rows: state now, columns: state next step, under 'continue' (from the starter project)
BASE_TRANSITIONS = np.array([
    [0.96, 0.04, 0.00, 0.00],
    [0.00, 0.93, 0.07, 0.00],
    [0.00, 0.00, 0.88, 0.12],
    [0.00, 0.00, 0.00, 1.00],
])
READING_MEANS = np.array([0.38, 0.62, 0.86, 1.10])  # vibration rms per state
READING_NOISE = 0.10


@dataclass(frozen=True)
class Costs:
    run: tuple = (0.0, 1.0, 4.0, 40.0)  # per step in each state; failed = lost production
    inspect: float = 2.0
    repair: float = 12.0
    repair_downtime: float = 1.0  # steps offline per repair


@dataclass
class StepResult:
    reading: float
    cost: float
    downtime: float
    failed: bool                # the machine failed during this step
    inspected_state: int | None  # only set by 'inspect'


class MaintenanceEnvironment:
    """one machine. the true state is private: policies only get readings."""

    def __init__(self, transitions=BASE_TRANSITIONS, means=READING_MEANS, noise=READING_NOISE,
                 costs=Costs(), seed=None):
        self.transitions = np.asarray(transitions, dtype=float)
        if not np.allclose(self.transitions.sum(axis=1), 1):
            raise ValueError('transition rows must sum to 1')
        self.means = np.asarray(means, dtype=float)
        if len(self.means) != len(self.transitions) or len(costs.run) != len(self.means):
            raise ValueError('transitions, means and costs.run need one entry per state')
        if noise <= 0:
            raise ValueError('noise must be positive')
        self.noise = noise
        self.costs = costs
        self.reset(seed)

    def reset(self, seed=None):
        """new machine in the healthy state; returns the first reading."""
        self._rng = np.random.default_rng(seed)
        self._state = 0
        self.totals = dict(steps=0, cost=0.0, downtime=0.0, failures=0, inspections=0, repairs=0)
        return self._read()

    def _read(self):
        return float(self._rng.normal(self.means[self._state], self.noise))

    @property
    def true_state(self):
        """for scoring only. a fair policy never reads this."""
        return self._state

    def step(self, action):
        if action not in ACTIONS:
            raise ValueError(f'action must be one of {ACTIONS}')
        state, cost, downtime, failed, inspected = self._state, 0.0, 0.0, False, None
        if action == 'repair':
            cost += self.costs.repair
            downtime += self.costs.repair_downtime
            self.totals['repairs'] += 1
            self._state = 0
        else:
            cost += self.costs.run[state]
            downtime += 1.0 if state == FAILED else 0.0
            self._state = int(self._rng.choice(len(self.means), p=self.transitions[state]))
            failed = self._state == FAILED and state != FAILED
            if action == 'inspect':
                cost += self.costs.inspect
                inspected = self._state
                self.totals['inspections'] += 1
        self.totals['failures'] += failed
        self.totals['steps'] += 1
        self.totals['cost'] += cost
        self.totals['downtime'] += downtime
        return StepResult(self._read(), cost, downtime, failed, inspected)

    def hmm(self):
        """the declared model as an hmm dict, so a DigitalTwin can track this machine."""
        return {'startprob': np.eye(len(self.means))[0], 'transmat': self.transitions,
                'means': self.means, 'stds': np.full(len(self.means), self.noise),
                'loc': 0.0, 'scale': 1.0}

    def assumptions(self):
        return {'states': STATES, 'transitions': self.transitions.tolist(),
                'reading_means': self.means.tolist(), 'reading_noise': self.noise,
                'costs': asdict(self.costs)}


def run_episode(env, twin, policy, steps=200, seed=None):
    """closed loop: twin belief -> policy action -> environment -> new reading -> twin."""
    twin.reset()
    twin.update(env.reset(seed))
    correct, brier = 0, 0.0
    for _ in range(steps):
        truth = np.eye(twin.n_states)[env.true_state]
        correct += int(np.argmax(twin.belief) == env.true_state)
        brier += float(np.sum((twin.belief - truth) ** 2))
        belief = truth if policy.uses_true_state else twin.belief
        action = policy.choose(belief)
        result = env.step(action)
        if action == 'repair':
            twin.reset()  # a repaired machine is known to be healthy
        twin.update(result.reading)
        if result.inspected_state is not None:
            twin.observe_state(result.inspected_state)
    return {**env.totals, 'state_accuracy_synthetic': correct / steps,
            'state_brier_synthetic': brier / steps}

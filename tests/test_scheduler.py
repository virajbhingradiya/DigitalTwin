import itertools

import numpy as np
import pytest

from src.scheduler import failure_risk, schedule_cost, schedule_greedy, schedule_milp
from src.simulation import BASE_TRANSITIONS


def fleet(n=6, seed=0, periods=4):
    beliefs = np.random.default_rng(seed).dirichlet([4, 2, 1, 0.5], size=n)
    return failure_risk(beliefs, BASE_TRANSITIONS, periods)


def test_risk_shape_and_monotone():
    risk = fleet()
    assert risk.shape == (6, 4)
    assert (np.diff(risk, axis=1) >= -1e-12).all()  # failure is absorbing
    with pytest.raises(ValueError):
        failure_risk([np.eye(4)[0]], BASE_TRANSITIONS, 0)


@pytest.mark.parametrize('capacity', [0, 1, 2, [2, 0, 1, 1]])
def test_capacity_and_once_per_machine(capacity):
    x = schedule_milp(fleet(), capacity)
    assert (x.sum(axis=0) <= np.broadcast_to(capacity, (4,))).all()
    assert (x.sum(axis=1) <= 1).all()


def test_failed_machine_repaired_first():
    risk = np.array([[1.0, 1.0, 1.0], [0.01, 0.02, 0.03]])
    x = schedule_milp(risk, 1)
    assert x[0, 0] == 1 and x[1].sum() == 0


def test_milp_matches_brute_force_and_beats_greedy():
    for seed in range(5):
        risk = fleet(n=4, seed=seed)
        best = min(  # brute force: each machine gets a period or none (-1), one repair per period
            schedule_cost(np.array([[int(p == t) for t in range(4)] for p in plan]), risk)
            for plan in itertools.product(range(-1, 4), repeat=4)
            if all(sum(p == t for p in plan) <= 1 for t in range(4)))
        x = schedule_milp(risk, 1)
        assert schedule_cost(x, risk) == pytest.approx(best)
        assert schedule_cost(x, risk) <= schedule_cost(schedule_greedy(risk, 1), risk) + 1e-9


def test_nothing_scheduled_when_repair_not_worth_it():
    assert schedule_milp(fleet(), 3, repair_cost=1e6).sum() == 0


def test_bad_inputs():
    with pytest.raises(ValueError):
        schedule_milp(np.zeros(3), 1)
    with pytest.raises(ValueError):
        schedule_milp(fleet(), -1)

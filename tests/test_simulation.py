import numpy as np
import pytest

from src.policies import ReactivePolicy, ThresholdPolicy
from src.simulation import FAILED, Costs, MaintenanceEnvironment, run_episode
from src.twin import DigitalTwin, Equipment


def test_same_seed_same_run():
    a, b = MaintenanceEnvironment(seed=3), MaintenanceEnvironment(seed=3)
    assert [a.step('continue').reading for _ in range(20)] == [b.step('continue').reading for _ in range(20)]


def test_cost_accounting():
    costs = Costs()
    env = MaintenanceEnvironment(seed=0)
    r = env.step('repair')
    assert r.cost == costs.repair and r.downtime == costs.repair_downtime and env.true_state == 0
    r = env.step('inspect')
    assert r.cost == costs.run[0] + costs.inspect
    assert r.inspected_state == env.true_state
    total = r.cost + costs.repair
    for _ in range(30):
        total += env.step('continue').cost
    assert env.totals['cost'] == pytest.approx(total)
    assert env.totals['repairs'] == 1 and env.totals['inspections'] == 1 and env.totals['steps'] == 32


def test_failed_is_absorbing_and_counted_once():
    env = MaintenanceEnvironment(seed=0)
    while env.true_state != FAILED:
        env.step('continue')
    for _ in range(5):
        r = env.step('continue')
        assert not r.failed and r.downtime == 1 and r.cost == Costs().run[FAILED]
    assert env.totals['failures'] == 1


def test_bad_actions_and_models_rejected():
    with pytest.raises(ValueError):
        MaintenanceEnvironment(seed=0).step('replace')
    with pytest.raises(ValueError):
        MaintenanceEnvironment(transitions=np.full((4, 4), 0.5))


def test_policy_never_sees_true_state():
    seen = []

    class Spy(ThresholdPolicy):
        def choose(self, belief):
            seen.append(belief.copy())
            return super().choose(belief)

    env = MaintenanceEnvironment(seed=1)
    run_episode(env, DigitalTwin(env.hmm(), Equipment('m1')), Spy(), steps=50, seed=1)
    # beliefs, not one-hot truth: some step must be uncertain
    assert any(np.max(b) < 0.999 for b in seen)


def test_closed_loop_beats_run_to_failure():
    def mean_cost(policy):
        costs = []
        for seed in range(30):
            env = MaintenanceEnvironment()
            costs.append(run_episode(env, DigitalTwin(env.hmm(), Equipment('m')), policy, 150, seed)['cost'])
        return np.mean(costs)

    assert mean_cost(ThresholdPolicy(0.5)) < mean_cost(ReactivePolicy())

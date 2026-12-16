import numpy as np
import pytest

from src.policies import BeliefMDPPolicy, OraclePolicy, ReactivePolicy, ThresholdPolicy, value_iteration
from src.simulation import ACTIONS, BASE_TRANSITIONS, Costs


def test_value_iteration_satisfies_bellman():
    costs, gamma = Costs(), 0.95
    q = value_iteration(BASE_TRANSITIONS, costs, gamma)
    v = q.min(axis=1)
    cont = np.array(costs.run) + gamma * BASE_TRANSITIONS @ v
    assert np.allclose(q[:, 0], cont)
    assert np.allclose(q[:, 2], costs.repair + gamma * v[0])


def test_oracle_repairs_failed_and_keeps_healthy_running():
    oracle = OraclePolicy(value_iteration(BASE_TRANSITIONS))
    assert oracle.choose(np.eye(4)[0]) == 'continue'
    assert oracle.choose(np.eye(4)[3]) == 'repair'


def test_cheap_repair_makes_oracle_repair_earlier():
    expensive = OraclePolicy(value_iteration(BASE_TRANSITIONS, Costs(repair=30)))
    cheap = OraclePolicy(value_iteration(BASE_TRANSITIONS, Costs(repair=2)))
    first = lambda p: next(s for s in range(4) if p.choose(np.eye(4)[s]) == 'repair')
    assert first(cheap) <= first(expensive)


def test_belief_policy_inspects_only_when_unsure():
    policy = BeliefMDPPolicy(value_iteration(BASE_TRANSITIONS), inspect_below=0.6)
    assert policy.choose(np.array([1.0, 0, 0, 0])) == 'continue'
    assert policy.choose(np.array([0.4, 0.4, 0.2, 0])) == 'inspect'
    assert policy.choose(np.array([0, 0, 0, 1.0])) == 'repair'


@pytest.mark.parametrize('policy', [ThresholdPolicy(0.5), ReactivePolicy(),
                                    BeliefMDPPolicy(value_iteration(BASE_TRANSITIONS))])
def test_policies_return_valid_actions(policy):
    for belief in np.random.default_rng(0).dirichlet(np.ones(4), size=50):
        assert policy.choose(belief) in ACTIONS

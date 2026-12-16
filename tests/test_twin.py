import numpy as np
import pytest

from src.twin import DigitalTwin, Equipment

HMM = {'startprob': np.array([1.0, 0.0, 0.0]),
       'transmat': np.array([[0.9, 0.1, 0.0], [0.0, 0.9, 0.1], [0.0, 0.0, 1.0]]),
       'means': np.array([0.0, 2.0, 4.0]), 'stds': np.ones(3), 'loc': 0.0, 'scale': 1.0}


def make(**kw):
    return DigitalTwin(HMM, Equipment('bearing-1'), **kw)


def test_belief_stays_normalized_and_follows_readings():
    twin = make()
    for z in [0, 0, 2, 2, 2, 4, 4, 4]:
        belief = twin.update(z)
        assert np.isclose(belief.sum(), 1) and (belief >= 0).all()
    assert np.argmax(twin.belief) == 2
    assert twin.alert == 'critical'
    assert len(twin.history_frame()) == 8


def test_forecast_horizons():
    twin = make()
    twin.update(0.0)
    assert np.allclose(twin.forecast(0), twin.belief)
    risks = [twin.worst_state_probability(h) for h in (1, 5, 20)]
    assert risks == sorted(risks)  # worst state is absorbing, so risk only grows
    with pytest.raises(ValueError):
        twin.forecast(-1)


def test_bad_inputs_rejected():
    with pytest.raises(ValueError):
        make().update(float('nan'))
    with pytest.raises(ValueError):
        DigitalTwin({**HMM, 'transmat': np.eye(2)}, Equipment('x'))
    with pytest.raises(ValueError):
        make(forgetting=1.5)
    with pytest.raises(ValueError):
        make().observe_state(3)


def test_adaptive_transitions_stay_stochastic():
    twin = make(forgetting=0.99)
    for z in np.r_[np.zeros(30), np.full(30, 2.0)]:
        twin.update(z)
    assert np.allclose(twin.transmat.sum(axis=1), 1)
    assert not np.allclose(twin.transmat, HMM['transmat'])


def test_reset_and_inspection():
    twin = make()
    for z in [4, 4, 4]:
        twin.update(z)
    twin.observe_state(1)
    assert np.allclose(twin.belief, [0, 1, 0])
    twin.reset()
    twin.update(0.0)  # first reading after a reset skips the transition step
    assert twin.belief[0] > 0.99


def test_memoryless_ignores_history():
    twin = make(memoryless=True)
    for z in [4, 4, 4]:
        twin.update(z)
    twin.update(0.0)
    assert np.argmax(twin.belief) == 0  # a filtering twin would still believe state 2

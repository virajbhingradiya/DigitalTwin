"""the digital twin: an equipment record plus a sequential hmm health belief."""
from __future__ import annotations

import functools
import time
from collections import deque
from dataclasses import dataclass, field

import numpy as np
import pandas as pd
from scipy.special import logsumexp

from src.forecasting import check_hmm, emission_logpdf, filter_step, forecast


@dataclass
class Equipment:
    equipment_id: str
    description: str = 'rolling element bearing'
    sensor: str = 'vibration rms'
    metadata: dict = field(default_factory=dict)


def timed(method):
    """decorator: append the run time of every call, in ms, to self.latency_ms."""
    @functools.wraps(method)
    def wrapper(self, *args, **kwargs):
        start = time.perf_counter()
        result = method(self, *args, **kwargs)
        self.latency_ms.append((time.perf_counter() - start) * 1000)
        return result
    return wrapper


def replay_observations(readings, timestamps=None):
    """generator: yield recorded (reading, timestamp) pairs one at a time, as a live sensor would."""
    if timestamps is None:
        timestamps = [None] * len(readings)
    if len(readings) != len(timestamps):
        raise ValueError('need one timestamp per reading')
    for reading, timestamp in zip(readings, timestamps):
        yield float(reading), timestamp


class DigitalTwin:
    """keeps b_t(j) = p(state_t = j | z_1..t) up to date as readings arrive.

    forgetting: if set (e.g. 0.995) the transition matrix adapts online from
        expected transition counts, as in the notebook's adaptive hmm.
    memoryless: ablation switch; each belief uses only the latest reading.
    severity is belief @ linspace(0, 1, S); alerts fire at warning/critical.
    recent holds the last `window` readings. str(twin) is a one-line health summary
    and len(twin) is the number of readings processed.
    """

    def __init__(self, hmm, equipment, forgetting=None, prior_strength=100.0,
                 memoryless=False, warning=0.5, critical=0.8, window=20):
        check_hmm(hmm)
        if forgetting is not None and not 0 < forgetting <= 1:
            raise ValueError('forgetting must be in (0, 1]')
        if not 0 <= warning <= critical <= 1:
            raise ValueError('need 0 <= warning <= critical <= 1')
        self.hmm = hmm
        self.equipment = equipment
        self.transmat = np.array(hmm['transmat'], dtype=float)
        self.forgetting = forgetting
        self.counts = prior_strength * self.transmat if forgetting else None
        self.memoryless = memoryless
        self.warning, self.critical = warning, critical
        self.levels = np.linspace(0, 1, len(hmm['means']))
        self.history = []
        self.recent = deque(maxlen=window)  # the oldest reading drops out by itself
        self.latency_ms = []
        self.reset()

    def __len__(self):
        return len(self.history)

    def __str__(self):
        text = (f'{self.equipment.equipment_id}: {self.alert}, severity {self.severity:.2f}, '
                f'most likely state {int(np.argmax(self.belief)) + 1} of {self.n_states}, {len(self)} readings')
        return text + (f', recent mean {np.mean(self.recent):.2f}' if self.recent else '')

    @property
    def n_states(self):
        return len(self.levels)

    def reset(self, belief=None):
        """start over from the hmm's start probabilities (or a given belief), e.g. after a repair."""
        start = self.hmm['startprob'] if belief is None else belief
        self.belief = np.asarray(start, dtype=float) / np.sum(start)
        self._fresh = True  # next reading describes this state: no transition step first

    def observe_state(self, state):
        """an inspection revealed the true state."""
        if not 0 <= state < self.n_states:
            raise ValueError(f'state must be in 0..{self.n_states - 1}')
        self.belief = np.eye(self.n_states)[state]

    @timed
    def update(self, z, timestamp=None):
        """assimilate one reading and return the new belief."""
        z = float(z)
        if not np.isfinite(z):
            raise ValueError('reading must be a finite number')
        previous = self.belief
        if self.memoryless:
            belief, score = filter_step(self.hmm, np.full(self.n_states, 1 / self.n_states), z, predict=False)
        else:
            belief, score = filter_step(self.hmm, previous, z, predict=not self._fresh,
                                        transmat=self.transmat)
            if self.counts is not None and not self._fresh:
                self._adapt(previous, z)
        self.belief, self._fresh = belief, False
        self.recent.append(z)
        self.history.append({'step': len(self.history), 'timestamp': timestamp, 'z': z,
                             'log_score': score, 'severity': self.severity, 'alert': self.alert,
                             **{f'p_state{j}': p for j, p in enumerate(belief)}})
        return belief.copy()

    def _adapt(self, previous, z):
        # expected transition counts for this step, then exponential forgetting
        log_joint = (np.log(np.maximum(previous, 1e-300))[:, None]
                     + np.log(np.maximum(self.transmat, 1e-300))
                     + emission_logpdf(self.hmm, z)[None, :])
        expected = np.exp(log_joint - logsumexp(log_joint))
        self.counts = self.forgetting * self.counts + expected
        self.transmat = self.counts / self.counts.sum(axis=1, keepdims=True)

    def forecast(self, horizon):
        return forecast(self.belief, self.transmat, horizon)

    def worst_state_probability(self, horizon):
        """p(worst hmm state in `horizon` steps). not a failure probability unless that state is validated as failure."""
        return float(self.forecast(horizon)[-1])

    @property
    def severity(self):
        return float(self.belief @ self.levels)

    @property
    def alert(self):
        s = self.severity
        return 'critical' if s >= self.critical else 'warning' if s >= self.warning else 'normal'

    @property
    def entropy(self):
        b = self.belief[self.belief > 0]
        return float(-(b * np.log(b)).sum())

    def history_frame(self):
        return pd.DataFrame(self.history)

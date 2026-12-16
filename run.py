"""run the experiments and write every result to outputs/.

    python run.py --download        fetch the public datasets into data/
    python run.py --build-paderborn rebuild the paderborn feature table from the raw archives (2.4 GB)
    python run.py                   all experiments (needs the data)
    python run.py --offline         only the synthetic experiments, no data needed
    python run.py --only health rul pick experiments
    python run.py --quick           fewer epochs and episodes, for a smoke test

experimental results (paderborn, diagnosis, health, rul, robustness) and simulated
results (maintenance, scheduling) are written to separate files.
"""
from __future__ import annotations

import argparse
import json
import platform
import sys
import time
import tracemalloc
from importlib.metadata import version
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.linear_model import Ridge
from sklearn.model_selection import GroupKFold, train_test_split
from sklearn.preprocessing import StandardScaler

from src import data
from src.features import SignalProcessor, ar_residuals, health_indicator
from src.forecasting import filter_sequence, fit_hmm
from src.models import (classification_metrics, evaluate_classifiers, make_classifiers, make_sequences,
                        predict_rul_net, predict_sequence_classifier, rul_metrics, shap_importance,
                        train_rul_net, train_sequence_classifier)
from src.policies import BeliefMDPPolicy, OraclePolicy, ReactivePolicy, ThresholdPolicy, value_iteration
from src.scheduler import failure_risk, schedule_cost, schedule_greedy, schedule_milp
from src.simulation import FAILED, Costs, MaintenanceEnvironment, run_episode
from src.twin import DigitalTwin, Equipment

DATA_EXPERIMENTS = ('paderborn', 'diagnosis', 'health', 'rul', 'robustness')
SIM_EXPERIMENTS = ('maintenance', 'scheduling')
IMS_TRAIN_BEARINGS = (1, 2, 3, 4)  # test 1, first channel of each bearing
IMS_HELDOUT_BEARING = 1            # test 2: outer race failure, an independent run
N_REF_FRACTION = 0.2               # first 20% of each run is the healthy reference (skips ims test 1 run-in)


# ---------- experimental data ----------

def exp_diagnosis(a):
    """secondary diagnosis checks: cwru vibration and ai4i process data, calibration, shap."""
    tables = []
    x, y = data.load_ai4i(data.path_of('ai4i', a.data_dir))
    xtr, xte, ytr, yte = train_test_split(x, y, test_size=0.3, random_state=a.seed, stratify=y)
    table, fitted = evaluate_classifiers(xtr, ytr, xte, yte, a.seed)
    tables.append(table.assign(dataset='ai4i'))
    shap_importance(fitted['xgboost'], xte).to_csv(a.out / 'ai4i_shap.csv', index=False)

    # cwru: split each recording in time first, then cut windows, so no window spans both sides
    proc, parts = SignalProcessor(data.CWRU_FS), {'train': [], 'test': []}
    for label, (number, (name, fs)) in enumerate(data.CWRU_FILES.items()):
        signal = data.load_cwru(data.path_of(f'cwru_{number}', a.data_dir), fs)
        cut = int(0.7 * len(signal))
        for split, piece in (('train', signal[:cut]), ('test', signal[cut:])):
            parts[split].append(proc.extract_all(piece, 2048, step=1024, source=name).assign(label=label))
    train, test = pd.concat(parts['train']), pd.concat(parts['test'])
    cols = list(SignalProcessor.FEATURES)
    table, fitted = evaluate_classifiers(train[cols], train['label'], test[cols], test['label'], a.seed)
    tables.append(table.assign(dataset='cwru'))
    shap_importance(fitted['xgboost'], test[cols]).to_csv(a.out / 'cwru_shap.csv', index=False)

    metrics = pd.concat(tables, ignore_index=True)
    metrics.to_csv(a.out / 'diagnosis_metrics.csv', index=False)
    best = metrics.loc[metrics.groupby('dataset')['macro_f1'].idxmax()]
    return {'best_macro_f1': dict(zip(best['dataset'], best['macro_f1'].round(4))),
            'cwru_windows': {'train': len(train), 'test': len(test)},
            'ai4i_rows': {'train': len(xtr), 'test': len(xte)}}


def _recording_level(df, prob):
    """mean class probability per 4 s recording: (bearing, condition, run) index, one column per class."""
    keys = [df['bearing'], df['condition'], df['run']]
    return pd.DataFrame(prob, index=df.index).groupby(keys).mean()


def exp_paderborn(a):
    """e1-2, e12-14: 3-class diagnosis on bearings never seen in training.

    vibration, motor current and fused features use the same 5 folds, and every fold
    holds out one whole bearing per class. scores are per recording and per bearing.
    """
    df = data.load_paderborn(Path(a.data_dir) / data.PADERBORN_TABLE)
    vib, cur = [c for c in df if c.startswith('vib_')], [c for c in df if c.startswith('cur')]
    # the mean of a window is the sensor's dc offset: it marks the measuring session, not the fault,
    # so the main models leave it out. the *_with_offset rows show what it would change.
    no_dc = lambda names: [c for c in names if not c.endswith('_mean')]
    cols = {'vibration': no_dc(vib), 'current': no_dc(cur), 'fused': no_dc(vib + cur),
            'vibration_with_offset': vib, 'fused_with_offset': vib + cur}
    preds, windows, shaps, shift = [], [], [], []
    for fold in sorted(df['fold'].unique()):
        train, test = df[df['fold'] != fold], df[df['fold'] == fold]
        for modality, use in cols.items():
            table, fitted = evaluate_classifiers(train[use], train['label'], test[use], test['label'], a.seed,
                                                 calibrate=modality == 'fused', groups=train['bearing'])
            windows.append(table.assign(modality=modality, fold=fold))
            prob = {name: _recording_level(test, model.predict_proba(test[use])) for name, model in fitted.items()}
            # lstm/gru read each recording as a sequence of windows
            scaler = StandardScaler().fit(train[use])
            xtr, xte = (scaler.transform(part[use]).reshape(-1, data.PADERBORN_STEPS, len(use)) for part in (train, test))
            for cell in ('lstm', 'gru'):
                model, _ = train_sequence_classifier(xtr, train['label'].to_numpy()[::data.PADERBORN_STEPS], cell,
                                                     epochs=3 * a.epochs, seed=a.seed)
                recordings = pd.MultiIndex.from_frame(test[['bearing', 'condition', 'run']].iloc[::data.PADERBORN_STEPS])
                prob[cell] = pd.DataFrame(predict_sequence_classifier(model, xte), index=recordings)
            preds += [p.reset_index().assign(model=name, modality=modality, fold=fold) for name, p in prob.items()]
            if modality == 'fused':
                shaps.append(shap_importance(fitted['xgboost'], test[use]).set_index('feature')['mean_abs_shap'])
        # operating-condition shift: train without one condition, test held-out bearings on it
        for condition in sorted(df['condition'].unique()):
            part, target = train[train['condition'] != condition], test[test['condition'] == condition]
            model = make_classifiers(part['label'], a.seed)['random_forest'].fit(part[cols['fused']], part['label'])
            shift.append(_recording_level(target, model.predict_proba(target[cols['fused']])).reset_index())

    truth = df.groupby('bearing')['label'].first()
    preds = pd.concat(preds, ignore_index=True)
    preds['label'] = preds['bearing'].map(truth)
    preds.rename(columns={i: f'p_{c}' for i, c in enumerate(data.PADERBORN_CLASSES)}).to_csv(
        a.out / 'paderborn_predictions.csv', index=False)
    classes = list(range(len(data.PADERBORN_CLASSES)))
    rows = []
    for (modality, name), part in preds.groupby(['modality', 'model'], sort=False):
        folds = pd.DataFrame([classification_metrics(g['label'], g[classes]) for _, g in part.groupby('fold')])
        bearing = part.groupby('bearing')[classes].mean().idxmax(axis=1)
        rows.append({'modality': modality, 'model': name,
                     **{f'{m}_mean': folds[m].mean() for m in ('macro_f1', 'macro_recall', 'brier', 'log_loss', 'ece')},
                     'macro_f1_std': folds['macro_f1'].std(),
                     'bearings_correct': int((bearing == truth[bearing.index]).sum()), 'bearings': len(bearing)})
    metrics = pd.DataFrame(rows)
    metrics.to_csv(a.out / 'paderborn_metrics.csv', index=False)
    pd.concat(windows, ignore_index=True).to_csv(a.out / 'paderborn_window_metrics.csv', index=False)
    shap = pd.concat(shaps, axis=1)
    pd.DataFrame({'mean_abs_shap': shap.mean(axis=1), 'std_over_folds': shap.std(axis=1)}).sort_values(
        'mean_abs_shap', ascending=False).rename_axis('feature').to_csv(a.out / 'paderborn_shap.csv')

    shift = pd.concat(shift, ignore_index=True)
    same = preds[(preds['modality'] == 'fused') & (preds['model'] == 'random_forest')]
    f1 = lambda part: round(classification_metrics(part['bearing'].map(truth), part[classes])['macro_f1'], 4)
    pd.DataFrame([{'condition': c, 'macro_f1_condition_in_training': f1(same[same['condition'] == c]),
                   'macro_f1_condition_unseen': f1(shift[shift['condition'] == c])}
                  for c in sorted(df['condition'].unique())]).to_csv(a.out / 'paderborn_condition_shift.csv', index=False)
    return {'bearings': len(truth), 'recordings': len(same), 'windows': len(df), 'folds': int(df['fold'].nunique()),
            'recording_macro_f1_mean': {m: dict(zip(g['model'], g['macro_f1_mean'].round(4)))
                                        for m, g in metrics.groupby('modality', sort=False)},
            'bearings_correct': {m: dict(zip(g['model'], g['bearings_correct']))
                                 for m, g in metrics.groupby('modality', sort=False)}}


def _ims(a):
    """hmm fit on ims test 1 bearings; the held-out test 2 bearing's health indicator."""
    train_df = data.load_ims(data.path_of('ims_test1', a.data_dir))
    runs = []
    for b in IMS_TRAIN_BEARINGS:
        rms = data.ims_series(train_df, b)[0]
        runs.append(health_indicator(rms, int(N_REF_FRACTION * len(rms))))
    hmm = fit_hmm(np.concatenate(runs), n_states=3, seed=a.seed, lengths=[len(r) for r in runs])
    rms, times = data.ims_series(data.load_ims(data.path_of('ims_test2', a.data_dir)), IMS_HELDOUT_BEARING)
    n_ref = int(N_REF_FRACTION * len(rms))
    return hmm, health_indicator(rms, n_ref), pd.to_datetime(times), n_ref


def _replay(hmm, z, times, **twin_args):
    twin = DigitalTwin(hmm, Equipment(f'ims-test2-bearing{IMS_HELDOUT_BEARING}'), **twin_args)
    risk, latency = [], []
    for value, ts in zip(z, times):
        start = time.perf_counter()
        twin.update(value, ts)
        latency.append((time.perf_counter() - start) * 1000)
        risk.append(twin.worst_state_probability(10))
    return twin.history_frame().assign(worst_state_risk_10=risk), np.array(latency)


def _hours_before_end(times, mask):
    hits = np.flatnonzero(mask)
    return None if len(hits) == 0 else round((times[-1] - times[hits[0]]).total_seconds() / 3600, 1)


def exp_health(a):
    """e3-5, e11: ar residuals, hmm filtering, adaptive twin, ablation, latency."""
    hmm, z, times, n_ref = _ims(a)
    tracemalloc.start()
    replay, latency = _replay(hmm, z, times)
    peak_kb = tracemalloc.get_traced_memory()[1] / 1024
    tracemalloc.stop()
    adaptive, _ = _replay(hmm, z, times, forgetting=0.995)
    memoryless, _ = _replay(hmm, z, times, memoryless=True)

    residual = ar_residuals(z, n_ref=n_ref, lags=5)
    limit = 3 * np.nanstd(residual[:n_ref])
    ar_alarm = np.abs(np.nan_to_num(residual)) > limit
    replay['ar_residual'] = residual
    replay.to_csv(a.out / 'ims_twin_replay.csv', index=False)
    (a.out / 'ims_hmm.json').write_text(json.dumps(
        {k: np.asarray(v).tolist() if isinstance(v, np.ndarray) else v for k, v in hmm.items()}, indent=2))

    healthy = np.arange(len(z)) < n_ref  # assumed healthy, so any alarm here is a false alarm
    twin_alarm = replay['alert'].ne('normal').to_numpy()
    log_score = lambda frame: round(float(frame['log_score'][n_ref:].mean()), 4)
    return {
        'train': f'ims test 1 bearings {list(IMS_TRAIN_BEARINGS)}', 'heldout': f'ims test 2 bearing {IMS_HELDOUT_BEARING}',
        'hmm_converged': hmm['converged'], 'snapshots': len(z),
        'predictive_log_score': {'fixed_hmm': log_score(replay), 'adaptive_hmm': log_score(adaptive),
                                 'memoryless_ablation': log_score(memoryless)},
        'first_alarm_hours_before_end': {
            'twin_warning': _hours_before_end(times, twin_alarm & ~healthy),
            'twin_critical': _hours_before_end(times, replay['alert'].eq('critical').to_numpy() & ~healthy),
            'ar_residual_3sigma': _hours_before_end(times, ar_alarm & ~healthy),
        },
        'false_alarms_in_healthy_reference': {'twin': int((twin_alarm & healthy).sum()),
                                              'ar_residual_3sigma': int((ar_alarm & healthy).sum())},
        'note': f'no independent onset time exists for ims: alarms are timed against the end of the run, '
                f'and the first {n_ref} snapshots are assumed healthy',
        'update_latency_ms': {'mean': round(float(latency.mean()), 4), 'max': round(float(latency.max()), 4)},
        'replay_peak_memory_kb': round(peak_kb, 1),
    }


def exp_rul(a):
    """e6-7: rul on all 17 femto bearings; k-fold cross-validation that holds out whole bearings."""
    df = data.load_femto(data.path_of('femto', a.data_dir))
    cols, preds, losses = data.FEMTO_FEATURES, [], []
    for fold, (tr, te) in enumerate(GroupKFold(a.folds).split(df, groups=df['bearing'])):
        train, test = df.iloc[tr].copy(), df.iloc[te].copy()
        scaler = StandardScaler().fit(train[cols])  # train bearings only
        train[cols], test[cols] = scaler.transform(train[cols]), scaler.transform(test[cols])
        xtr, ytr, _ = make_sequences(train, cols, 20)
        xte, yte, gte = make_sequences(test, cols, 20)
        fold_pred = {'median_baseline': np.full(len(yte), np.median(ytr)),
                     'ridge_last_step': np.maximum(Ridge().fit(xtr[:, -1], ytr).predict(xte[:, -1]), 0)}
        for cell in ('lstm', 'gru'):
            model, loss = train_rul_net(xtr, ytr, cell, epochs=a.epochs, seed=a.seed)
            fold_pred[cell] = predict_rul_net(model, xte)
            losses += [{'fold': fold, 'model': cell, 'epoch': e + 1, 'loss': v} for e, v in enumerate(loss)]
        preds.append(pd.DataFrame({'fold': fold, 'bearing': gte, 'rul_seconds': yte, **fold_pred}))

    out = pd.concat(preds, ignore_index=True)
    out.to_csv(a.out / 'rul_predictions.csv', index=False)
    models = ['median_baseline', 'ridge_last_step', 'lstm', 'gru']
    rows = [{'model': m, 'scope': f'{key}={value}', **rul_metrics(g['rul_seconds'], g[m])}
            for key in ('fold', 'bearing') for value, g in out.groupby(key) for m in models]
    folds = pd.DataFrame([r for r in rows if r['scope'].startswith('fold')])
    pd.DataFrame(rows).to_csv(a.out / 'rul_metrics.csv', index=False)
    pd.DataFrame(losses).to_csv(a.out / 'rul_training_loss.csv', index=False)
    summary = folds.groupby('model')['mae'].agg(['mean', 'std']).round(1)
    return {'bearings': int(df['bearing'].nunique()), 'folds': a.folds, 'epochs': a.epochs,
            'mae_seconds_mean_over_folds': summary['mean'].to_dict(),
            'mae_seconds_std_over_folds': summary['std'].to_dict()}


def exp_robustness(a):
    """e8: noise and missing data on diagnosis; noise, bias and drift on the twin."""
    rng = np.random.default_rng(a.seed)
    x, y = data.load_ai4i(data.path_of('ai4i', a.data_dir))
    xtr, xte, ytr, yte = train_test_split(x, y, test_size=0.3, random_state=a.seed, stratify=y)
    _, fitted = evaluate_classifiers(xtr, ytr, xte, yte, a.seed, calibrate=False)
    model, rows = fitted['random_forest'], []
    for k in (0.0, 0.1, 0.25, 0.5):
        noisy = xte + rng.normal(0, 1, xte.shape) * xtr.std().to_numpy() * k
        rows.append({'test': 'diagnosis_noise', 'level': k, **_score(model, noisy, yte)})
    for frac in (0.1, 0.3):
        holes = xte.mask(rng.random(xte.shape) < frac).fillna(xtr.median())
        rows.append({'test': 'diagnosis_missing', 'level': frac, **_score(model, holes, yte)})

    hmm, z, times, n_ref = _ims(a)
    t = np.linspace(0, 1, len(z))
    for name, level, changed in [('twin_noise', s, z + rng.normal(0, s, len(z))) for s in (0.05, 0.1, 0.2)] + \
                                [('twin_bias', 0.2, z + 0.2), ('twin_drift', 0.3, z + 0.3 * t)]:
        replay, _ = _replay(hmm, changed, times)
        rows.append({'test': name, 'level': level,
                     'predictive_log_score': float(replay['log_score'][n_ref:].mean()),
                     'critical_hours_before_end': _hours_before_end(times, replay['alert'].eq('critical').to_numpy())})
    table = pd.DataFrame(rows)
    table.to_csv(a.out / 'robustness.csv', index=False)
    return {'rows': len(table)}


def _score(model, x, y):
    m = classification_metrics(y, model.predict_proba(x))
    return {'macro_f1': m['macro_f1'], 'brier': m['brier']}


# ---------- simulated ----------

def _policies(costs):
    q = value_iteration(MaintenanceEnvironment().transitions, costs)
    return [ReactivePolicy(), ThresholdPolicy(0.5), BeliefMDPPolicy(q), OraclePolicy(q)]


def _evaluate(policy, episodes, steps, env_args=None, twin_args=None):
    runs = []
    for seed in range(episodes):  # same seeds for every policy
        env = MaintenanceEnvironment(**(env_args or {}))
        twin = DigitalTwin(env.hmm(), Equipment(f'sim-{seed}'), **(twin_args or {}))
        runs.append(run_episode(env, twin, policy, steps, seed))
    return pd.DataFrame(runs)


def exp_maintenance(a):
    """e9-10, e15: policies in the closed loop, twin ablation, cost and sensor sensitivity (simulated)."""
    rows = []
    for policy in _policies(Costs()):
        runs = _evaluate(policy, a.episodes, a.steps)
        rows.append({'policy': policy.name, **_mean_std(runs)})
    q = value_iteration(MaintenanceEnvironment().transitions)
    runs = _evaluate(BeliefMDPPolicy(q), a.episodes, a.steps, twin_args={'memoryless': True})
    rows.append({'policy': 'belief_mdp_no_filtering', **_mean_std(runs)})
    table = pd.DataFrame(rows)
    table.to_csv(a.out / 'sim_policy_comparison.csv', index=False)

    sens = []
    for repair in (6.0, 12.0, 24.0):
        for failed_cost in (20.0, 40.0, 80.0):
            costs = Costs(repair=repair, run=(0.0, 1.0, 4.0, failed_cost))
            q = value_iteration(MaintenanceEnvironment().transitions, costs)
            cost = _evaluate(BeliefMDPPolicy(q), a.episodes // 4 or 1, a.steps, {'costs': costs})['cost'].mean()
            sens.append({'parameter': 'costs', 'repair_cost': repair, 'failed_cost_per_step': failed_cost,
                         'noise': 0.10, 'belief_mdp_cost': cost,
                         'oracle_actions': '/'.join(OraclePolicy(q).choose(np.eye(4)[s]) for s in range(4))})
    q = value_iteration(MaintenanceEnvironment().transitions)
    for noise in (0.05, 0.2, 0.3):
        cost = _evaluate(BeliefMDPPolicy(q), a.episodes // 4 or 1, a.steps, {'noise': noise})['cost'].mean()
        sens.append({'parameter': 'sensor_noise', 'repair_cost': 12.0, 'failed_cost_per_step': 40.0,
                     'noise': noise, 'belief_mdp_cost': cost})
    pd.DataFrame(sens).to_csv(a.out / 'sim_sensitivity.csv', index=False)
    (a.out / 'sim_assumptions.json').write_text(json.dumps(MaintenanceEnvironment().assumptions(), indent=2))
    best = table[table['policy'] != 'oracle_mdp'].sort_values('cost_mean').iloc[0]
    return {'episodes': a.episodes, 'steps': a.steps, 'best_deployable_policy': best['policy'],
            'mean_cost': dict(zip(table['policy'], table['cost_mean'].round(1)))}


def _mean_std(runs):
    out = {}
    for col in runs.columns:
        out[f'{col}_mean'] = runs[col].mean()
        out[f'{col}_std'] = runs[col].std()
    return out


def exp_scheduling(a):
    """e16: fleet repairs with k technicians per period, milp vs greedy (simulated)."""
    rng = np.random.default_rng(a.seed)
    beliefs = []
    for i in range(a.fleet):  # each machine has run an unknown while; the twin tracks it
        env = MaintenanceEnvironment(seed=int(rng.integers(1 << 31)))
        twin = DigitalTwin(env.hmm(), Equipment(f'fleet-{i}'))
        twin.update(env.reset(int(rng.integers(1 << 31))))
        for _ in range(int(rng.integers(5, 40))):
            twin.update(env.step('continue').reading)
        beliefs.append(twin.belief)
    risk = failure_risk(beliefs, MaintenanceEnvironment().transitions, a.horizon)
    repair, failure = Costs().repair, Costs().run[FAILED]
    start = time.perf_counter()
    plans = {'milp': schedule_milp(risk, a.technicians, repair, failure)}
    solve_ms = (time.perf_counter() - start) * 1000
    plans['greedy'] = schedule_greedy(risk, a.technicians, repair, failure)
    plans['none'] = np.zeros_like(plans['milp'])
    pd.DataFrame([{'machine': f'fleet-{i}', 'risk_now': risk[i, 0], 'risk_at_horizon': risk[i, -1],
                   **{f'{name}_period': int(np.argmax(x[i])) if x[i].any() else None for name, x in plans.items()
                      if name != 'none'}} for i in range(a.fleet)]).convert_dtypes().to_csv(a.out / 'sim_schedule.csv', index=False)
    capacity = a.technicians * a.horizon
    return {'machines': a.fleet, 'technicians_per_period': a.technicians, 'horizon': a.horizon,
            'expected_cost': {n: round(schedule_cost(x, risk, repair, failure), 2) for n, x in plans.items()},
            'utilization': {n: round(x.sum() / capacity, 3) for n, x in plans.items()},
            'milp_solve_ms': round(solve_ms, 2)}


EXPERIMENTS = {'paderborn': exp_paderborn, 'diagnosis': exp_diagnosis, 'health': exp_health, 'rul': exp_rul,
               'robustness': exp_robustness, 'maintenance': exp_maintenance, 'scheduling': exp_scheduling}


def parse(argv=None):
    p = argparse.ArgumentParser(description='stochastic digital twin experiments')
    p.add_argument('--download', action='store_true', help='download the datasets and exit')
    p.add_argument('--build-paderborn', action='store_true',
                   help='rebuild the paderborn feature table from the raw archives (2.4 GB) and exit')
    p.add_argument('--offline', action='store_true', help='only simulated experiments')
    p.add_argument('--only', nargs='+', choices=list(EXPERIMENTS), help='run just these')
    p.add_argument('--quick', action='store_true', help='small run for a smoke test')
    p.add_argument('--data-dir', type=Path, default=data.DATA_DIR)
    p.add_argument('--out', type=Path, default=Path('outputs'))
    p.add_argument('--seed', type=int, default=42)
    p.add_argument('--episodes', type=int, default=200)
    p.add_argument('--steps', type=int, default=200)
    p.add_argument('--epochs', type=int, default=10)
    p.add_argument('--folds', type=int, default=4)
    p.add_argument('--fleet', type=int, default=12)
    p.add_argument('--technicians', type=int, default=2)
    p.add_argument('--horizon', type=int, default=6)
    a = p.parse_args(argv)
    if a.quick:
        a.episodes, a.steps, a.epochs = 8, 60, 1
    return a


def main(argv=None):
    a = parse(argv)
    if a.download:
        for path in data.download(data_dir=a.data_dir):
            print('ok', path)
        return {}
    if a.build_paderborn:
        print('ok', data.build_paderborn(a.data_dir))
        return {}
    names = a.only or (SIM_EXPERIMENTS if a.offline else (*DATA_EXPERIMENTS, *SIM_EXPERIMENTS))
    a.out.mkdir(parents=True, exist_ok=True)
    results = {}
    for name in names:
        start = time.perf_counter()
        print(f'[{name}] running ...', flush=True)
        results[name] = EXPERIMENTS[name](a)
        results[name]['seconds'] = round(time.perf_counter() - start, 1)
        print(f'[{name}] done in {results[name]["seconds"]} s', flush=True)
    summary = a.out / 'results.json'  # merge, so running one experiment keeps the others' results
    merged = {**(json.loads(summary.read_text()) if summary.exists() else {}), **results}
    summary.write_text(json.dumps(merged, indent=2, default=str))
    packages = ['numpy', 'pandas', 'scipy', 'scikit-learn', 'xgboost', 'hmmlearn', 'torch']
    (a.out / 'run_config.json').write_text(json.dumps({
        'python': sys.version, 'platform': platform.platform(),
        'packages': {p: version(p) for p in packages},
        'args': {k: str(v) for k, v in vars(a).items()},
        'experiments': list(names), 'data_sources': {k: v[0] for k, v in data.SOURCES.items()},
    }, indent=2))
    print(json.dumps(results, indent=2, default=str))
    return results


if __name__ == '__main__':
    main()

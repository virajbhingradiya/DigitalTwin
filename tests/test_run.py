import json

import pytest

import run


def test_offline_quick_run_writes_outputs(tmp_path):
    results = run.main(['--offline', '--quick', '--episodes', '4', '--out', str(tmp_path)])
    assert set(results) == {'maintenance', 'scheduling'}
    for name in ('results.json', 'run_config.json', 'sim_policy_comparison.csv',
                 'sim_sensitivity.csv', 'sim_assumptions.json', 'sim_schedule.csv'):
        assert (tmp_path / name).exists(), name
    config = json.loads((tmp_path / 'run_config.json').read_text())
    assert config['args']['seed'] == '42' and 'numpy' in config['packages']


def test_data_experiment_without_data_explains_itself(tmp_path):
    with pytest.raises(FileNotFoundError, match='--download'):
        run.main(['--only', 'health', '--data-dir', str(tmp_path / 'empty'), '--out', str(tmp_path)])

import csv
from hashlib import sha256
import json

import pytest

from ..audit import digest, write_json
from ..endpoint_analysis import EPOCH, N_RANDOM, STAGE2_FAILURE, _collect, _metric_summary, analyze


def _metrics(delta, cq, *, available=0.2, epochs=EPOCH):
    header = 'epoch,stage,delta_EI,closure_quality,I_available,I_retained,Keff_t,Keff_tp,signal_status\n'
    rows = [f'{epoch},{"stage1" if epoch <= 675 else "stage2"},'
            f'{delta if epoch == EPOCH else delta - 0.1},{cq},{available},{cq * available},12,11,informative\n'
            for epoch in range(1, epochs + 1)]
    return (header + ''.join(rows)).encode('utf-8')


@pytest.fixture
def run(tmp_path):
    training = {'epochs': EPOCH, 'stage1_ratio': 0.45, 'seed': 42, 'k': 40, 'device': 'cuda'}
    locked = {'controls': {'n_random': N_RANDOM, 'base_seed': 42}, 'resolved': {'training': training},
              'randomize_only': False}
    fingerprint = digest(locked)
    training_hash = digest(training)
    write_json(tmp_path / 'config_locked.json', locked)
    write_json(tmp_path / 'run_manifest.json', {'requested': N_RANDOM, 'status': 'INCOMPLETE',
                                                 'fingerprint': fingerprint})
    for index in [None, *range(N_RANDOM)]:
        directory = tmp_path / 'baseline' if index is None else tmp_path / 'repeats' / f'seed_{index:03d}'
        attempt = directory / 'attempt_000'
        (attempt / 'training').mkdir(parents=True)
        failed = index is not None and index < 12
        delta = 0.3 if index is None else -0.4 if failed else 0.3 if index == 12 else 0.1
        metrics = _metrics(delta, 0.8 if index is None else 0.3)
        (attempt / 'training' / 'metrics.csv').write_bytes(metrics)
        write_json(attempt / 'frontend_audit.json', {'training_config': training,
                                                    'training_config_hash': training_hash})
        record = {'repeat_idx': index, 'network_seed': None if index is None else [42, index],
                  'fingerprint': fingerprint, 'training_config_hash': training_hash}
        if failed:
            record.update(status='FAILED', stage='train', error=STAGE2_FAILURE)
        else:
            original = f'/server/previous-run/{directory.name}/attempt_000/training/'
            record.update(status='COMPLETED', best_checkpoint=original + 'best_joint.pt',
                          artifacts={original + 'metrics.csv': sha256(metrics).hexdigest()})
        write_json(directory / 'result.json', record)
    return tmp_path


def test_reanalyze_all_histories_and_include_signed_delta(run):
    state_path = run / 'run_manifest.json'
    before = state_path.read_bytes()
    output = analyze(run)
    assert output == run / 'endpoint_analysis'
    with (output / 'endpoint_values.csv').open(newline='', encoding='utf-8') as stream:
        rows = list(csv.DictReader(stream))
    assert len(rows) == N_RANDOM + 1
    assert rows[0]['group'] == 'P0'
    assert rows[0]['delta_EI'] == '0.3'
    assert [row['delta_EI'] for row in rows if row['training_status'] == 'FAILED'] == ['-0.4'] * 12
    assert {row['epoch'] for row in rows} == {str(EPOCH)}
    stats = json.loads((output / 'statistics.json').read_text(encoding='utf-8'))
    assert stats['source_run_status'] == 'INCOMPLETE'
    assert stats['source_checkpoint_rejections'] == 12
    delta, cq = stats['results']
    assert delta['n_valid'] == cq['n_valid'] == N_RANDOM
    assert delta['p_one_sided'] == 2 / 101  # Include a tie with P0.
    assert cq['p_one_sided'] == 1 / 101
    for name in ('null_delta_ei', 'null_cq'):
        assert (output / f'{name}.png').read_bytes().startswith(b'\x89PNG')
        assert (output / f'{name}.pdf').read_bytes().startswith(b'%PDF')
    assert state_path.read_bytes() == before


def test_undefined_cq_only_suppresses_cq_tail_probability(run):
    file = run / 'repeats/seed_000/attempt_000/training/metrics.csv'
    file.write_bytes(_metrics(-0.4, 0.0, available=1e-10))
    _, _, rows = _collect(run)
    assert rows[1]['cq_status'] == 'insufficient_available_information'
    assert rows[1]['closure_quality'] is None
    assert _metric_summary(rows, 'delta_EI')['n_valid'] == N_RANDOM
    cq = _metric_summary(rows, 'closure_quality')
    assert cq['n_valid'] == N_RANDOM - 1
    assert cq['p_one_sided'] is None and cq['status'] == 'diagnostic_only'


def test_incomplete_or_tampered_histories_fail_before_report(run):
    (run / 'repeats/seed_000/attempt_000/training/metrics.csv').write_bytes(_metrics(-0.4, 0.3, epochs=EPOCH - 1))
    (run / 'repeats/seed_012/attempt_000/training/metrics.csv').write_bytes(_metrics(0.5, 0.4))
    with pytest.raises(ValueError) as error:
        analyze(run)
    assert 'seed_000:' in str(error.value) and '1499 rows' in str(error.value)
    assert 'seed_012:' in str(error.value) and 'checksum mismatch' in str(error.value)
    assert not (run / 'endpoint_analysis').exists()

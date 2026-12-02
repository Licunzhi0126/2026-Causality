"""Reanalyze recorded Stage 2 histories at the fixed epoch 1500."""

from __future__ import annotations

import argparse
import csv
from hashlib import sha256
import io
import json
from math import isfinite
from pathlib import Path, PurePosixPath
import re
from tempfile import TemporaryDirectory

import numpy as np

from .audit import digest, write_json
from ..post_perbutation.config import replace_output


EPOCH = 1500
N_RANDOM = 100
CQ_DENOMINATOR_MIN = 1e-8
STAGE2_FAILURE = 'Stage 2 produced no valid non-collapsed positive-DeltaEI checkpoint'


def _read_json(path: Path) -> dict:
    return json.loads(path.read_text(encoding='utf-8'))


def _history_path(directory: Path, record: dict) -> tuple[Path, str | None]:
    if record['status'] == 'COMPLETED':
        # The checkpoint is used only to locate the recorded training attempt.
        # Read the CSV from this run root, which can be a copy of the server output.
        checkpoint = record['best_checkpoint']
        location = PurePosixPath(checkpoint.replace('\\', '/'))
        if location.name != 'best_joint.pt' or location.parent.name != 'training':
            raise ValueError('Unexpected completed checkpoint path')
        attempt = location.parent.parent.name
        original_metrics = re.sub(r'best_joint\.pt$', 'metrics.csv', checkpoint)
        expected_hash = record.get('artifacts', {}).get(original_metrics)
        if not re.fullmatch(r'attempt_\d+', attempt) or not expected_hash:
            raise ValueError('Missing recorded attempt or metrics.csv checksum')
        return directory / attempt / 'training' / 'metrics.csv', expected_hash

    error = str(record.get('error') or record.get('traceback') or '')
    if record['status'] != 'FAILED' or STAGE2_FAILURE not in error:
        raise ValueError('Expected a successful run or a Stage 2 checkpoint rejection')
    attempts = [path for path in directory.glob('attempt_*')
                if path.is_dir() and re.fullmatch(r'attempt_\d+', path.name)]
    if not attempts:
        raise ValueError('Missing training attempt')
    latest = max(attempts, key=lambda path: int(path.name.removeprefix('attempt_')))
    return latest / 'training' / 'metrics.csv', None


def _endpoint_row(path: Path, data: bytes, stage1_epochs: int) -> dict:
    epoch = 0
    for epoch, row in enumerate(csv.DictReader(io.StringIO(data.decode('utf-8-sig'), newline='')), 1):
        stage = 'stage1' if epoch <= stage1_epochs else 'stage2'
        if int(row['epoch']) != epoch or row['stage'] != stage:
            raise ValueError(f'Unexpected epoch or stage at row {epoch} in {path}')
    if epoch != EPOCH or row['stage'] != 'stage2':
        raise ValueError(f'Expected complete Stage 2 history through epoch {EPOCH}, found {epoch} rows in {path}')

    metrics = {key: float(row[key]) for key in ('delta_EI', 'I_available', 'I_retained', 'Keff_t', 'Keff_tp')}
    if not all(isfinite(value) for value in metrics.values()):
        raise ValueError(f'Nonfinite endpoint information or occupancy in {path}')
    cq = float(row['closure_quality'])
    if metrics['I_available'] <= CQ_DENOMINATOR_MIN:
        cq, cq_status = None, 'insufficient_available_information'
    elif not isfinite(cq):
        cq, cq_status = None, 'nonfinite_cq'
    else:
        cq_status = 'defined'
    return {**metrics, 'closure_quality': cq, 'cq_status': cq_status, 'signal_status': row['signal_status']}


def _collect(run_root: Path) -> tuple[str, str, list[dict]]:
    locked = _read_json(run_root / 'config_locked.json')
    manifest = _read_json(run_root / 'run_manifest.json')
    training = locked['resolved']['training']
    fingerprint = digest(locked)
    if locked['randomize_only'] or manifest.get('fingerprint') != fingerprint:
        raise ValueError('Run manifest does not identify a matching training run')
    if (locked['controls']['n_random'] != N_RANDOM or manifest.get('requested') != N_RANDOM
            or training['epochs'] != EPOCH):
        raise ValueError(f'Expected the {N_RANDOM}-repeat run configured for {EPOCH} epochs')
    stage1_epochs = min(EPOCH - 1, max(1, round(EPOCH * training['stage1_ratio'])))
    training_hash = digest(training)
    data, errors = [], []
    for index in [None, *range(N_RANDOM)]:
        group = 'P0' if index is None else f'seed_{index:03d}'
        directory = run_root / 'baseline' if index is None else run_root / 'repeats' / group
        try:
            record = _read_json(directory / 'result.json')
            expected_seed = None if index is None else [locked['controls']['base_seed'], index]
            if (record['fingerprint'] != fingerprint or record['repeat_idx'] != index
                    or record['network_seed'] != expected_seed):
                raise ValueError('Run fingerprint or seed mismatch')
            if index is None and record['status'] != 'COMPLETED':
                raise ValueError('P0 has no completed result')
            if record.get('training_config_hash', training_hash) != training_hash:
                raise ValueError('Training configuration hash mismatch')
            path, expected_hash = _history_path(directory, record)
            audit = _read_json(path.parent.parent / 'frontend_audit.json')
            if digest(audit['training_config']) != training_hash or audit['training_config_hash'] != training_hash:
                raise ValueError('Attempt training configuration does not match the locked run')
            payload = path.read_bytes()
            history_hash = sha256(payload).hexdigest()
            if expected_hash is not None and history_hash != expected_hash:
                raise ValueError(f'Metrics checksum mismatch in {path}')
            data.append({'group': group, 'repeat_idx': index, 'epoch': EPOCH, 'training_status': record['status'],
                         **_endpoint_row(path, payload, stage1_epochs),
                         'source_metrics': path.relative_to(run_root).as_posix(), 'source_sha256': history_hash})
        except (OSError, ValueError, KeyError, TypeError) as error:
            errors.append(f'{group}: {error}')
    if errors:
        raise ValueError(f'Endpoint analysis needs all {N_RANDOM + 1} histories:\n' + '\n'.join(errors))
    return fingerprint, manifest['status'], data


def _metric_summary(rows: list[dict], metric: str) -> dict:
    real = rows[0][metric]
    values = np.asarray([row[metric] for row in rows[1:] if row[metric] is not None], dtype=float)
    count = len(values)
    complete = real is not None and count == N_RANDOM
    mean = float(values.mean()) if count else None
    lo, hi = map(float, np.quantile(values, [.025, .975])) if count else (None, None)
    tail = int(np.count_nonzero(values >= real)) if real is not None and count else None
    return {'metric': metric, 'epoch': EPOCH, 'real': real, 'n_expected': N_RANDOM, 'n_valid': count,
            'random_mean': mean, 'random_std': float(values.std(ddof=1)) if count > 1 else None,
            'random_median': float(np.median(values)) if count else None,
            'random_q025': lo, 'random_q975': hi,
            'effect': real - mean if real is not None and mean is not None else None,
            'count_rand_ge_real': tail, 'p_one_sided': (1 + tail) / (N_RANDOM + 1) if complete else None,
            'status': 'complete' if complete else 'diagnostic_only'}


def _write_csv(path: Path, rows: list[dict]) -> None:
    with path.open('w', encoding='utf-8', newline='') as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def _plots(output: Path, rows: list[dict], summaries: list[dict]) -> None:
    import matplotlib

    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    from matplotlib.ticker import MaxNLocator

    labels = (('null_delta_ei', 'ΔEI (bits)'), ('null_cq', 'Closure quality (CQ)'))
    with plt.rc_context({'font.family': 'DejaVu Sans', 'font.size': 9, 'pdf.fonttype': 42,
                         'axes.spines.top': False, 'axes.spines.right': False}):
        for summary, (name, xlabel) in zip(summaries, labels, strict=True):
            values = [row[summary['metric']] for row in rows[1:] if row[summary['metric']] is not None]
            figure, ax = plt.subplots(figsize=(4.6, 3.2))
            ax.set_axisbelow(True)
            ax.grid(axis='y', color='#C8DAD8', linewidth=.55)
            ax.yaxis.set_major_locator(MaxNLocator(integer=True))
            if values:
                ax.hist(values, bins=15, color='#1F8E8C', edgecolor='white', linewidth=.6)
            else:
                ax.text(.5, .5, 'No defined values among random networks', transform=ax.transAxes,
                        ha='center', color='#263F41')
            if summary['real'] is not None:
                ax.axvline(summary['real'], color='#D67874', linewidth=1.6, label='Real network (P0)')
                ax.legend(frameon=False)
            subtitle = f"{summary['n_valid']}/{N_RANDOM} random values"
            if summary['p_one_sided'] is not None:
                subtitle += f"  |  one-sided p = {summary['p_one_sided']:.3g}"
            ax.set(title=f'Fixed endpoint, epoch {EPOCH}\n{subtitle}', xlabel=xlabel,
                   ylabel='Random-network count')
            for extension in ('png', 'pdf'):
                figure.savefig(output / f'{name}.{extension}', dpi=300, bbox_inches='tight', facecolor='white')
            plt.close(figure)


def analyze(run_root: Path) -> Path:
    run_root = run_root.resolve()
    fingerprint, run_status, rows = _collect(run_root)
    summaries = [_metric_summary(rows, metric) for metric in ('delta_EI', 'closure_quality')]
    output = run_root / 'endpoint_analysis'
    output.mkdir(exist_ok=True)
    with TemporaryDirectory(prefix='.stage-', dir=output) as temporary:
        staging = Path(temporary)
        _write_csv(staging / 'endpoint_values.csv', rows)
        _write_csv(staging / 'statistics.csv', summaries)
        _plots(staging, rows, summaries)
        write_json(staging / 'statistics.json', {
            'analysis': 'posthoc_fixed_stage2_endpoint', 'epoch': EPOCH,
            'measurement': 'Recorded forward-pass metrics before the epoch optimizer step',
            'source_run_fingerprint': fingerprint, 'source_run_status': run_status,
            'source_checkpoint_rejections': sum(row['training_status'] == 'FAILED' for row in rows[1:]),
            'cq_denominator_min_exclusive': CQ_DENOMINATOR_MIN, 'results': summaries,
        })
        for path in sorted(staging.iterdir()):
            replace_output(path, output / path.name)
    return output


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--run-root', required=True, type=Path,
                        help='Existing time-pair directory containing config_locked.json and repeats/')
    args = parser.parse_args(argv)
    try:
        output = analyze(args.run_root)
    except (OSError, ValueError, KeyError, TypeError) as error:
        parser.exit(1, f'{error}\n')
    print(output)


if __name__ == '__main__':
    main()

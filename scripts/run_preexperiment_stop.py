"""Train MASTER, B and D through the official loss threshold and compare paired scores."""

import argparse
import json
from pathlib import Path

import numpy as np
import torch
from scipy import stats

from run_preexperiment import initialize_paired, load_data, paired_scores, write_report


VARIANTS = ('base', 'B', 'D')
SEEDS = range(10)
STOP_LOSS = 0.95


def save_checkpoint(path, model, settings, history):
    name, keys, pos, has_gauss, cached = np.random.get_state()
    checkpoint = {
        'settings': settings, 'history': history, 'model': model.model.state_dict(),
        'optimizer': model.train_optimizer.state_dict(), 'torch_rng': torch.get_rng_state(),
        'cuda_rng': torch.cuda.get_rng_state(model.device) if model.device.type == 'cuda' else None,
        'numpy_rng': (name, keys.tolist(), pos, has_gauss, cached),
    }
    tmp = path.with_suffix('.tmp')
    torch.save(checkpoint, tmp)
    tmp.replace(path)


def restore_checkpoint(path, model, settings):
    state = torch.load(path, map_location='cpu', weights_only=True)
    if state['settings'] != settings:
        raise ValueError(f'Checkpoint settings differ from this run: {path}')
    model.model.load_state_dict(state['model'])
    model.train_optimizer.load_state_dict(state['optimizer'])
    torch.set_rng_state(state['torch_rng'])
    if state['cuda_rng'] is not None:
        torch.cuda.set_rng_state(state['cuda_rng'], model.device)
    name, keys, pos, has_gauss, cached = state['numpy_rng']
    np.random.set_state((name, np.asarray(keys, dtype=np.uint32), pos, has_gauss, cached))
    return state['history']


def run(args):
    if args.require_cuda and not torch.cuda.is_available():
        raise RuntimeError('CUDA is unavailable')
    ds, index, bounds, coverage = load_data(args.data, args.calendar)
    train, valid = bounds['train'], bounds['valid']
    if args.smoke:
        dates = index.get_level_values('datetime').unique()
        train = (train[0], str(dates[dates >= train[0]][2].date()))
        valid = (valid[0], str(dates[dates >= valid[0]][2].date()))
    args.universe, args.epochs = 'csi300', 1  # This runner uses the loss criterion after each epoch.
    model, diff = initialize_paired(args, ds, train, args.variant, args.seed, {})
    config = {'data': str(args.data.resolve()), 'calendar': str(args.calendar.resolve()),
              'data_mtime_ns': args.data.stat().st_mtime_ns, 'calendar_mtime_ns': args.calendar.stat().st_mtime_ns,
              'splits': coverage, 'train': train, 'valid': valid,
              'device_type': model.device.type, 'stop_loss': args.stop_loss, 'smoke': args.smoke}
    settings = {**config, 'variant': args.variant, 'seed': args.seed}
    args.out.parent.mkdir(parents=True, exist_ok=True)
    checkpoint = args.out.with_suffix('.pt')
    history = restore_checkpoint(checkpoint, model, settings) if checkpoint.exists() else []
    while not history or history[-1]['train_mse'] > args.stop_loss:
        epoch = len(history) + 1
        loss = model.train_epoch(ds, train)
        metrics, _ = model.evaluate(ds, date_range=valid)
        if not np.isfinite(loss) or not np.isfinite(list(metrics.values())).all():
            raise RuntimeError(f'Non-finite training or validation metric at epoch {epoch}')
        history.append({'epoch': epoch, 'train_mse': loss, 'valid': metrics})
        save_checkpoint(checkpoint, model, settings, history)
        print(f'{args.variant} seed={args.seed} epoch={epoch} train_mse={loss:.8f} '
              f'val_ic={metrics["IC"]:.6f} val_rankic={metrics["RIC"]:.6f}', flush=True)
        if args.smoke:
            break
    write_report(args.out, {**settings, 'neutral_max_abs_diff': diff, 'history': history})


def comparisons(runs, matched_epoch=None):
    def at_epoch(record):
        return record['history'][-1 if matched_epoch is None else matched_epoch - 1]

    final = {variant: [at_epoch(runs[variant][seed]) for seed in SEEDS] for variant in VARIANTS}
    summary = {}
    for variant, records in final.items():
        row = {'epochs': [r['epoch'] for r in records], 'train_mse': [r['train_mse'] for r in records]}
        row['metrics'] = {}
        for key in records[0]['valid']:
            values = np.asarray([r['valid'][key] for r in records])
            row['metrics'][key] = {'mean': float(values.mean()), 'std': float(values.std(ddof=1))}
        if variant != 'base':
            row['paired'] = {}
            for key in ('IC', 'RIC'):
                paired = paired_scores(records, final['base'], key, True)
                half_width = stats.t.ppf(0.975, len(SEEDS) - 1) * paired['std_delta'] / np.sqrt(len(SEEDS))
                paired['ci95'] = [paired['mean_delta'] - half_width, paired['mean_delta'] + half_width]
                row['paired'][key] = paired
        summary[variant] = row
    return summary


def summarize(paths):
    config = None
    runs = {variant: {} for variant in VARIANTS}
    for path in paths:
        record = json.loads(path.read_text())
        variant, seed = record['variant'], record['seed']
        history = record['history']
        if (record['smoke'] or record['neutral_max_abs_diff'] != 0 or not history
                or history[-1]['train_mse'] > record['stop_loss']
                or any(epoch['train_mse'] <= record['stop_loss'] for epoch in history[:-1])):
            raise ValueError(f'Invalid completed threshold run: {path}')
        metadata = {k: v for k, v in record.items() if k not in ('variant', 'seed', 'history', 'neutral_max_abs_diff')}
        if config is None:
            config = metadata
        if metadata != config or seed in runs[variant]:
            raise ValueError(f'Incompatible or duplicate threshold run: {path}')
        runs[variant][seed] = record
    for variant, records in runs.items():
        if set(records) != set(SEEDS):
            raise ValueError(f'Incomplete paired seeds for {variant}: {sorted(records)}')

    matched_epoch = min(len(r['history']) for records in runs.values() for r in records.values())
    results = {'matched': comparisons(runs, matched_epoch), 'stop': comparisons(runs)}
    family = [comparison[v]['paired'][metric] for comparison in results.values()
              for v in ('B', 'D') for metric in ('IC', 'RIC')]
    for test in ('p_t', 'p_wilcoxon'):
        adjusted = 0.0
        for i, entry in enumerate(sorted(family, key=lambda r: r[test])):
            adjusted = max(adjusted, min(1.0, (len(family) - i) * entry[test]))
            entry[f'{test}_holm'] = adjusted
    return {'config': config, 'matched_epoch': matched_epoch, 'summary': results,
            'runs': {v: [records[s] for s in SEEDS] for v, records in runs.items()}}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--data', type=Path)
    parser.add_argument('--calendar', type=Path)
    parser.add_argument('--variant', choices=VARIANTS)
    parser.add_argument('--seed', choices=SEEDS, type=int)
    parser.add_argument('--gpu', type=int, default=0)
    parser.add_argument('--stop-loss', type=float, default=STOP_LOSS)
    parser.add_argument('--require-cuda', action='store_true')
    parser.add_argument('--out', type=Path, required=True)
    parser.add_argument('--merge', type=Path, nargs='+')
    parser.add_argument('--smoke', action='store_true')
    args = parser.parse_args()
    if args.merge:
        write_report(args.out, summarize(args.merge))
    else:
        if any(value is None for value in (args.data, args.calendar, args.variant, args.seed)):
            parser.error('Training requires --data, --calendar, --variant and --seed')
        run(args)


if __name__ == '__main__':
    main()

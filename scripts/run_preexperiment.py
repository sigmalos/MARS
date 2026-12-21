"""Run paired MASTER direction screening on a continuous daily TSDataSampler."""

import argparse
import json
import pickle
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from scipy import stats

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from mars.master import MASTERModel
from mars.uncertainty import prob_metrics


PERIODS = {
    'train': ('2008-01-01', '2022-12-31'),
    'valid': ('2023-01-01', '2024-12-31'),
    'test': ('2025-01-01', '2026-12-31'),
}
VARIANTS = ('base', 'A', 'B', 'C', 'D', 'E')


def load_data(path, calendar_path):
    with path.open('rb') as file:
        ds = pickle.load(file)
    index = ds.get_index().reorder_levels(['datetime', 'instrument'])
    if not index.is_monotonic_increasing or not index.is_unique:
        raise ValueError('Expected a unique daily index ordered by date and instrument')
    if ds.data_arr.shape[1] != 222 or ds.step_len != 8 or ds.data_arr.dtype != np.float32:
        raise ValueError('Expected float32 windows with 8 steps and 222 columns')
    if ds.start_idx != 0 or ds.end_idx != len(index) or ds.idx_map.shape != (len(index), 2):
        raise ValueError('Expected a sampler whose index and row map are aligned from offset zero')
    dates = index.get_level_values('datetime')
    calendar = pd.DatetimeIndex(pd.read_csv(calendar_path, header=None, parse_dates=[0])[0])
    if not calendar.is_monotonic_increasing or not calendar.is_unique or not dates.unique().isin(calendar).all():
        raise ValueError('The trading calendar must be ordered, unique and contain all sample days')

    bounds, coverage = {}, {}
    for name, (lo, hi) in PERIODS.items():
        # Keep t+5 inside the split, even if some dates are absent from the sampler.
        end = calendar.searchsorted(pd.Timestamp(hi), side='right')
        if end < 6:
            raise ValueError(f'The trading calendar ends too early for the {name} label horizon')
        last_signal = calendar[end - 6]
        split_dates = dates[(dates >= lo) & (dates <= last_signal)]
        if split_dates.empty:
            raise ValueError(f'{name} has no samples')
        bounds[name] = (str(split_dates[0].date()), str(split_dates[-1].date()))
        coverage[name] = {'from': bounds[name][0], 'through': bounds[name][1],
                          'days': split_dates.nunique(), 'samples': len(split_dates)}
    return ds, index, bounds, coverage


def attach_industry(ds, index, paths):
    fields = ['instrument', 'industry', 'query_date', 'updateDate']
    records = pd.concat([pd.read_csv(path, usecols=fields, dtype=str) for path in paths], ignore_index=True)
    records = records.dropna(subset=fields).copy()
    records['available'] = pd.concat([pd.to_datetime(records['query_date']),
                                     pd.to_datetime(records['updateDate'])], axis=1).max(axis=1)
    records = records.drop_duplicates(['instrument', 'available', 'industry'])
    if records.duplicated(['instrument', 'available']).any():
        raise ValueError('Conflicting industry labels on the same availability date')
    records['csrc'] = pd.factorize(records['industry'])[0]
    samples = index.to_frame(index=False)
    joined = pd.merge_asof(samples, records[['instrument', 'available', 'csrc']].sort_values('available'),
                           left_on='datetime', right_on='available', by='instrument')
    industry = joined['csrc'].fillna(-1).to_numpy(dtype=np.int32)
    ds.relation_arrays = {'csrc': industry}
    return float((industry >= 0).mean())


def make_model(universe, variant, seed, gpu, epochs):
    # The graph output starts at zero and its separate dropout is disabled for paired training.
    return MASTERModel(
        d_feat=158, d_model=256, t_nhead=4, s_nhead=2, T_dropout_rate=0.5, S_dropout_rate=0.5,
        gate_input_start_index=158, gate_input_end_index=221, beta=5 if universe == 'csi300' else 2,
        n_epochs=epochs, lr=1e-5, GPU=gpu, seed=seed, train_stop_loss_thred=0.95,
        preexperiment=variant, relations=['ind'] if variant == 'C' else (), gat_dropout=0,
        joint_unc='gaussian' if variant == 'E' else None,
    )


def check_initialization(model, base, batch):
    data, info = batch
    feature = data[:, :, :-1].to(model.device)
    model_state = model.model.state_dict()
    for name, expected in base.model.state_dict().items():
        if not torch.equal(model_state[name], expected):
            raise RuntimeError(f'Shared initialization differs for {name}')
    model.model.eval()
    base.model.eval()
    with torch.no_grad():
        ref = base._forward(feature, info)['pred']
        out = model._forward(feature, info)
        diff = float((ref - out['pred']).abs().max())
    if diff != 0 or ('scale' in out and not torch.all(out['scale'] == 1)):
        raise RuntimeError(f'Non-neutral initialization (max prediction difference {diff})')
    return diff


def initialize_paired(args, ds, train, variant, seed, batch_cache):
    base = make_model(args.universe, 'base', seed, args.gpu, args.epochs)
    base_rng = torch.get_rng_state()
    model = make_model(args.universe, variant, seed, args.gpu, args.epochs)
    if not torch.equal(base_rng, torch.get_rng_state()):
        raise RuntimeError(f'Training RNG differs after initializing {variant}/{seed}')
    model._batch_cache = batch_cache
    train_batches = model.batches(ds, train)
    diff = check_initialization(model, base, train_batches.get(len(train_batches) // 2))
    return model, diff


def run_seed(args, ds, bounds, variant, seed, batch_cache):
    started = time.monotonic()
    train, valid = bounds['train'], bounds['valid']
    model, diff = initialize_paired(args, ds, train, variant, seed, batch_cache)

    history = []
    for epoch in range(1, args.epochs + 1):
        loss = model.train_epoch(ds, train)
        if not np.isfinite(loss):
            raise RuntimeError(f'Non-finite training loss for {variant}/{seed} at epoch {epoch}')
        history.append(float(loss))
        print(f'{variant} seed={seed} epoch={epoch} train_mse={loss:.6f}', flush=True)
    metrics, out = model.evaluate(ds, date_range=valid)
    if not all(np.isfinite(v) for v in metrics.values()):
        raise RuntimeError(f'Non-finite validation metrics for {variant}/{seed}: {metrics}')
    if variant in ('base', 'E'):
        scale = out['scale'] if variant == 'E' else np.ones_like(out['pred'])
        metrics.update(prob_metrics(out['pred'], scale, out['label_z']))
        if variant == 'base':
            metrics.pop('spearman_sd_abserr')
    return {'seed': seed, 'neutral_max_abs_diff': diff, 'n_params': sum(p.numel() for p in model.model.parameters()),
            'train_mse': history, 'official_stop_epoch': next((i for i, x in enumerate(history, 1) if x <= .95), None),
            'valid': metrics, 'seconds': round(time.monotonic() - started, 1)}


def paired_scores(records, base, key, higher_is_better):
    delta = np.array([r['valid'][key] for r in records]) - [r['valid'][key] for r in base]
    improving = delta > 0 if higher_is_better else delta < 0
    if np.any(delta):
        p_t = stats.ttest_1samp(delta, 0).pvalue if delta.std() > 0 else 0.0
        p_wilcoxon = stats.wilcoxon(delta).pvalue
    else:
        p_t = p_wilcoxon = 1.0
    return {'mean_delta': float(delta.mean()), 'std_delta': float(delta.std(ddof=1)),
            'improving_seeds': int(improving.sum()), 'p_t': float(p_t), 'p_wilcoxon': float(p_wilcoxon)}


def summarize(runs):
    summary = {}
    base = runs['base']
    family = []
    for variant, records in runs.items():
        metrics = {key: [r['valid'][key] for r in records]
                   for key in ('IC', 'RIC', 'ICIR', 'RICIR', 'MSE', 'MAE')}
        row = {key: {'mean': float(np.mean(values)), 'std': float(np.std(values, ddof=1))}
               for key, values in metrics.items()}
        summary[variant] = row
        if variant == 'base':
            continue
        paired = {key: paired_scores(records, base, key, True) for key in ('IC', 'RIC')}
        row['paired'] = paired
        ric = paired['RIC']
        if variant == 'E':
            for key in ('NLL', 'ECE'):
                paired[key] = paired_scores(records, base, key, False)
            nll = paired['NLL']
            row['advance'] = (nll['mean_delta'] < 0 and nll['improving_seeds'] >= 2 and
                              paired['ECE']['mean_delta'] <= 0 and ric['mean_delta'] >= -.002)
            family.append(nll)
        else:
            row['advance'] = (ric['mean_delta'] >= .001 and ric['improving_seeds'] >= 2 and
                              paired['IC']['mean_delta'] >= 0)
            family.append(ric)

    for test in ('p_t', 'p_wilcoxon'):
        ordered = sorted(family, key=lambda row: row[test])
        corrected = 0.0
        for i, row in enumerate(ordered):
            corrected = max(corrected, min(1.0, (len(ordered) - i) * row[test]))
            row[f'{test}_holm'] = corrected
    return summary


def write_report(out, report):
    out.parent.mkdir(parents=True, exist_ok=True)
    tmp = out.with_suffix(out.suffix + '.tmp')
    tmp.write_text(json.dumps(report, indent=2, allow_nan=False) + '\n')
    tmp.replace(out)


def merge_reports(paths):
    metadata = None
    runs = {variant: {} for variant in VARIANTS}
    for path in paths:
        report = json.loads(path.read_text())
        part = report.pop('runs')
        if report['smoke'] or 'summary' in report:
            raise ValueError(f'Expected a partial screening report in {path}')
        if metadata is None:
            metadata = report
        elif metadata != report:
            raise ValueError(f'Incompatible screening settings in {path}')
        for variant, records in part.items():
            for record in records:
                seed = record['seed']
                if seed in runs[variant]:
                    raise ValueError(f'Duplicate result for {variant}, seed {seed}')
                runs[variant][seed] = record
    missing = [f'{variant}/{seed}' for variant, records in runs.items() for seed in range(3) if seed not in records]
    if missing:
        raise ValueError(f'Missing screening results: {", ".join(missing)}')
    paired = {variant: [records[seed] for seed in range(3)] for variant, records in runs.items()}
    return {**metadata, 'runs': paired, 'summary': summarize(paired)}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--data', type=Path)
    parser.add_argument('--calendar', type=Path, help='Realized daily calendar of the data snapshot')
    parser.add_argument('--industry', type=Path, nargs='+', help='CSRC snapshots with query_date and updateDate')
    parser.add_argument('--universe', choices=['csi300', 'csi800'], default='csi300')
    parser.add_argument('--epochs', type=int, default=4)
    parser.add_argument('--gpu', type=int, default=0)
    parser.add_argument('--variant', choices=VARIANTS, help='Run only this model variant')
    parser.add_argument('--seed', type=int, choices=range(3), help='Run only this paired seed')
    parser.add_argument('--merge', type=Path, nargs='+', help='Combine compatible partial reports')
    parser.add_argument('--out', type=Path, required=True)
    parser.add_argument('--smoke', action='store_true', help='Use three days per split, one epoch and one seed')
    args = parser.parse_args()
    if args.merge:
        write_report(args.out, merge_reports(args.merge))
        return
    if args.data is None or args.calendar is None:
        parser.error('Require --data and --calendar for training')
    if not args.industry or args.epochs < 1:
        parser.error('Require industry snapshots for C and a positive epoch count')
    if args.smoke:
        args.epochs = 1
    ds, index, bounds, coverage = load_data(args.data, args.calendar)
    industry_coverage = attach_industry(ds, index, args.industry)
    if args.smoke:
        dates = index.get_level_values('datetime').unique()
        for split in ('train', 'valid'):
            lo, hi = bounds[split]
            selected = dates[(dates >= lo) & (dates <= hi)][:3]
            bounds[split] = (str(selected[0].date()), str(selected[-1].date()))
    screening = {k: bounds[k] for k in ('train', 'valid')}
    print(json.dumps({'splits': coverage, 'screening_bounds': screening, 'industry_coverage': industry_coverage}),
          flush=True)

    variants = [args.variant] if args.variant else VARIANTS
    seeds = [args.seed] if args.seed is not None else range(1 if args.smoke else 3)
    batch_cache = {}
    runs = {variant: [run_seed(args, ds, bounds, variant, seed, batch_cache) for seed in seeds]
            for variant in variants}
    report = {'data': str(args.data.resolve()), 'calendar': str(args.calendar.resolve()),
              'industry': [str(path.resolve()) for path in args.industry], 'industry_coverage': industry_coverage,
              'universe': args.universe, 'epochs': args.epochs, 'smoke': args.smoke, 'splits': coverage,
              'device_type': 'cuda' if torch.cuda.is_available() else 'cpu', 'screening_bounds': screening, 'runs': runs}
    if not args.smoke and args.variant is None and args.seed is None:
        report['summary'] = summarize(runs)
    write_report(args.out, report)


if __name__ == '__main__':
    main()

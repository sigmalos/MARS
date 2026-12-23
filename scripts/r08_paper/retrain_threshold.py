"""Retrain the round-8 replay models to MSE <= 0.95 and compare the 2023+ predictions."""

import argparse
import json
import shutil
import subprocess
import sys
from pathlib import Path

import paper_lib as paper


ROOT = Path(paper.ROOT)
RESULTS = Path(paper.RESULTS)
SCRIPT_DIR = Path(__file__).resolve().parent
END = '2026-11-10'
THRESHOLD = '0.95'


def jobs_for(output, max_epochs):
    jobs = {}
    for name, (tag, _) in paper.RETRAIN.items():
        spec = paper.MODELS[name]
        rolling = spec.get('rolling', False)
        for universe in spec['universes']:
            for year in (range(2023, 2027) if rolling else (None,)):
                stage = f'y{year}' if rolling else 'static'
                for seed in spec['seeds']:
                    job_id = f'{tag}_{universe}_{stage}_{seed}'
                    if job_id in jobs:
                        continue  # The two independently monitored DEC heads share one trajectory.
                    cmd = [sys.executable, '-u', str(SCRIPT_DIR.parent / 'r07_rolling' / 'train.py'), '--tag', tag,
                           '--universe', universe, '--seed', str(seed), '--mode', 'roll' if rolling else 'static',
                           '--relations', ','.join(spec['relations']), '--graph_mode', spec['graph_mode'],
                           '--epochs', str(max_epochs), '--stop_loss', THRESHOLD, '--require_cuda',
                           '--eval_until', END, '--result_dir', str(output),
                           '--ckpt_dir', str(output / 'checkpoints')]
                    if rolling:
                        cmd += ['--year', str(year)]
                    jobs[job_id] = {'id': job_id, 'cmd': cmd, 'done': str(output / f'{job_id}.json')}
    return list(jobs.values())


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--out', type=Path, default=Path(paper.PAPER_OUT) / 'threshold')
    p.add_argument('--gpus', default='0,1,2,3,4,5,6,7')
    p.add_argument('--max_jobs', type=int, default=8)
    p.add_argument('--max_epochs', type=int, default=0, help='optional epoch cap, default: train to the threshold')
    p.add_argument('--prepare_only', action='store_true')
    args = p.parse_args()
    if args.max_epochs < 0 or args.max_jobs < 1:
        p.error('--max_epochs must be nonnegative and --max_jobs must be positive')
    output = args.out.resolve()
    output.mkdir(parents=True, exist_ok=True)
    jobs = jobs_for(output, args.max_epochs)
    manifest = output / 'jobs.jsonl'
    manifest.write_text(''.join(f'{json.dumps(job)}\n' for job in jobs))
    print(f'{len(jobs)} jobs in {manifest}', flush=True)
    if args.prepare_only:
        return

    import torch

    if not torch.cuda.is_available():
        p.error('CUDA is unavailable. No training jobs were launched.')
    logs = output / 'logs'
    subprocess.run([sys.executable, '-u', str(SCRIPT_DIR.parent / 'job_queue.py'), str(manifest), '--max_jobs',
                    str(args.max_jobs), '--global_cap', '40', '--threads', '4', '--gpus', args.gpus,
                    '--log_dir', str(logs)], cwd=ROOT, check=True)
    pending = [job['id'] for job in jobs if not Path(job['done']).is_file()]
    if pending:
        raise SystemExit(f'{len(pending)} jobs did not finish. See {logs}: {", ".join(pending)}')
    subprocess.run([sys.executable, '-u', str(SCRIPT_DIR / 'replay.py'), '--threshold_dir',
                    str(output), '--hi', END], cwd=ROOT, check=True)
    report = output / 'replay' / 'predictions.json'
    summary = RESULTS / 'summary' / 'r08_paper' / 'threshold.json'
    summary.parent.mkdir(parents=True, exist_ok=True)
    temporary = summary.with_suffix('.json.tmp')
    shutil.copyfile(report, temporary)
    temporary.replace(summary)
    print(f'Round-8 comparison written to {report} and {summary}', flush=True)


if __name__ == '__main__':
    main()

"""Minimal resumable job queue for many single-GPU training runs.

jobs file: JSON lines {"id", "cmd" (list), "done" (file that exists when finished)}; jobs whose `done` file exists
are skipped. Each job gets CUDA_VISIBLE_DEVICES of the GPU with the fewest running jobs.
Usage: python scripts/job_queue.py jobs.jsonl --max_jobs 40 --gpus 0,1,2,3,4,5,6,7 --threads 2 --log_dir logs
"""
import argparse
import json
import os
import subprocess
import time

p = argparse.ArgumentParser()
p.add_argument('jobs')
p.add_argument('--max_jobs', type=int, default=40)
p.add_argument('--gpus', default='0,1,2,3,4,5,6,7')
p.add_argument('--cpu', action='store_true', help='Run on CPU with the same concurrency limits')
p.add_argument('--threads', type=int, default=2)
p.add_argument('--log_dir', default='logs')
p.add_argument('--global_cap', type=int, default=0, help='max training processes machine-wide (0 = off)')
args = p.parse_args()

gpus = [int(g) for g in args.gpus.split(',')]
jobs = [json.loads(l) for l in open(args.jobs) if l.strip()]
todo = [j for j in jobs if not os.path.exists(j['done'])]
print(f'{len(jobs)} jobs, {len(jobs) - len(todo)} already done, {len(todo)} to run', flush=True)
os.makedirs(args.log_dir, exist_ok=True)


def gpu_load():
    """Number of compute processes per GPU (all users/queues), so several queues can share the machine."""
    try:
        idx = dict(l.split(', ') for l in subprocess.check_output(
            ['nvidia-smi', '--query-gpu=uuid,index', '--format=csv,noheader'], text=True).strip().splitlines())
        apps = subprocess.check_output(['nvidia-smi', '--query-compute-apps=gpu_uuid', '--format=csv,noheader'], text=True).split()
        load = {g: 0 for g in gpus}
        for u in apps:
            if int(idx[u]) in load:
                load[int(idx[u])] += 1
        return load
    except Exception:
        return {g: 0 for g in gpus}


def n_training():
    """Training processes machine-wide, including jobs left by earlier queues."""
    n = 0
    entry_points = (b'main.py', b'run_traj.py', b'r7_run.py', b'r7/train.py', b'r07_rolling/train.py',
                    b'r01_preexperiment/screen.py', b'r01_preexperiment/train_to_threshold.py',
                    b'r6_fold.py', b'r06_residuals/train_fold.py', b'r06_residuals/train_residuals.py',
                    b'run_preexperiment.py', b'run_preexperiment_stop.py')
    for pid in os.listdir('/proc'):
        if pid.isdigit():
            try:
                cmd = open(f'/proc/{pid}/cmdline', 'rb').read().split(b'\0')
            except OSError:
                continue
            if len(cmd) > 2 and cmd[0].endswith(b'python') and any(c.endswith(entry_points) for c in cmd) and b'conda' not in cmd[0]:
                n += 1
    return n


running = {}  # id -> (Popen, gpu, t0)
failed = []
while todo or running:
    for jid, (proc, g, t0) in list(running.items()):
        if proc.poll() is not None:
            ok = proc.returncode == 0
            print(f'{time.strftime("%H:%M:%S")} {"done" if ok else "FAILED"} {jid} rc={proc.returncode} {time.time() - t0:.0f}s', flush=True)
            if not ok:
                failed.append(jid)
            del running[jid]
    while todo and len(running) < args.max_jobs and (not args.global_cap or n_training() < args.global_cap):
        job = todo.pop(0)
        if os.path.exists(job['done']) or os.path.exists(os.path.join(args.log_dir, f'{job["id"]}.log')):
            continue  # finished or claimed by another queue
        g = None
        if not args.cpu:
            load = gpu_load()
            for _, active_gpu, t0 in running.values():   # just-started jobs may not hold a CUDA context yet
                if time.time() - t0 < 90:
                    load[active_gpu] += 1
            g = min(gpus, key=lambda x: load[x])
        env = dict(os.environ, CUDA_VISIBLE_DEVICES='' if args.cpu else str(g),
                   OMP_NUM_THREADS=str(args.threads), MKL_NUM_THREADS=str(args.threads))
        log = open(os.path.join(args.log_dir, f'{job["id"]}.log'), 'w')
        running[job['id']] = (subprocess.Popen(job['cmd'], stdout=log, stderr=subprocess.STDOUT, env=env), g, time.time())
        device = 'CPU' if args.cpu else f'GPU {g}'
        print(f'{time.strftime("%H:%M:%S")} start {job["id"]} on {device} ({len(running)} running, {len(todo)} queued)', flush=True)
    time.sleep(10)
print('ALL DONE; failed:', failed, flush=True)

"""Paper trading daily routine (run after ~18:00 Beijing time; chenditc publishes the day's release in the evening).

  1. find the newest chenditc/investment_data release; skip if already processed; download qlib_bin.tar.gz into
     /data/dataset/qlib_cn_chenditc/release_<YYYYMMDD>/ (a new directory per release, older ones untouched) and
     verify the sha256 of the manifest
  2. paper_build.py   forward dataset (features with the fixed 2008-2020 normalisation, PIT industry, returns)
  3. paper_check.py   the new build must reproduce the previous build on the overlapping days (abort otherwise)
  4. paper_infer.py   all frozen models, both universes
  5. paper_forward.py append the new signal days to the ledger and re-simulate the accounts

GitHub is reached through the local proxy (clashctl); --proxy sets https_proxy for the download only.
Usage: python scripts/paper_daily.py [--release YYYYMMDD] [--gpu 0]
cron (Mon-Fri 21:30): 30 21 * * 1-5 cd /home/liyanjia/MARS && <python> scripts/paper_daily.py >> paper/daily.log 2>&1
"""
import argparse, glob, hashlib, json, os, subprocess, sys, tarfile, time
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import paper_lib as L

p = argparse.ArgumentParser()
p.add_argument('--release', default='', help='YYYYMMDD; default: newest GitHub release')
p.add_argument('--proxy', default='http://127.0.0.1:13378')
p.add_argument('--gpu', type=int, default=0)
p.add_argument('--force', action='store_true')
a = p.parse_args()
PY = sys.executable
HERE = os.path.dirname(os.path.abspath(__file__))
DL = 'https://github.com/chenditc/investment_data/releases/download/{t}/{f}'


def curl(url, out=None, timeout=120):
    """curl through the proxy with retries (urllib's TLS through the shared proxy is unreliable)."""
    cmd = ['curl', '-sSL', '--retry', '5', '--retry-all-errors', '--retry-delay', '10', '-m', str(timeout)]
    if a.proxy:
        cmd += ['-x', a.proxy]
    if out:
        return subprocess.run(cmd + ['-o', out, url], check=True).returncode
    return subprocess.run(cmd + [url], check=True, capture_output=True, text=True).stdout


def run(cmd):
    print('$', ' '.join(cmd), flush=True)
    env = dict(os.environ, OMP_NUM_THREADS='8', CUDA_VISIBLE_DEVICES=str(a.gpu))
    subprocess.run(cmd, check=True, env=env)


def latest_tag():
    """Newest release tag: target of the releases/latest redirect (the API is rate-limited on the shared proxy)."""
    r = subprocess.run(['curl', '-sS', '-L', '-m', '120', '--retry', '5', '--retry-all-errors'] +
                       (['-x', a.proxy] if a.proxy else []) +
                       ['-o', '/dev/null', '-w', '%{url_effective}', 'https://github.com/chenditc/investment_data/releases/latest'],
                       check=True, capture_output=True, text=True).stdout
    return r.strip().rstrip('/').split('/')[-1]


t0 = time.time()
if a.release:
    tag = f'{a.release[:4]}-{a.release[4:6]}-{a.release[6:]}'
else:
    tag = latest_tag()
rel = tag.replace('-', '')
done_f = f'{L.PAPER_OUT}/forward/state_{rel}.json'
if os.path.exists(done_f) and not a.force:
    print(f'release {tag} already processed', flush=True)
    sys.exit(0)
rdir = f'{L.QLIB_RELEASES}/release_{rel}'
qdir = f'{rdir}/extracted/qlib_bin'
if not os.path.exists(f'{qdir}/calendars/day.txt'):
    os.makedirs(rdir, exist_ok=True)
    curl(DL.format(t=tag, f='qlib_bin.manifest.json'), f'{rdir}/qlib_bin.manifest.json')
    man = json.load(open(f'{rdir}/qlib_bin.manifest.json'))
    tgz = f'{rdir}/qlib_bin.tar.gz'
    curl(DL.format(t=tag, f='qlib_bin.tar.gz'), tgz + '.part', timeout=3600)
    if os.path.getsize(tgz + '.part') != man['archive_size_bytes']:
        raise SystemExit(f'archive size mismatch for {tag}')
    h = hashlib.sha256()
    with open(tgz + '.part', 'rb') as f:
        for b in iter(lambda: f.read(1 << 22), b''):
            h.update(b)
    if 'sha256:' + h.hexdigest() != man['archive_sha256']:
        raise SystemExit(f'sha256 mismatch for {tag}')
    os.replace(tgz + '.part', tgz)
    with tarfile.open(tgz) as t:
        t.extractall(f'{rdir}/extracted', filter='data')
    print(f'downloaded and verified {tag} ({time.time() - t0:.0f}s)', flush=True)
last_day = open(f'{qdir}/calendars/day.txt').read().split()[-1]
print('release', tag, 'last trading day', last_day, flush=True)

out = f'{L.PAPER_DATA}/{tag}'
run([PY, f'{HERE}/paper_build.py', '--qlib_dir', qdir, '--out', out])
prev = sorted(d for d in glob.glob(f'{L.PAPER_DATA}/20*') if os.path.basename(d) < tag)
if prev:   # compare with the previous forward build on the days both contain (labels excluded: they mature later)
    run([PY, f'{HERE}/paper_check.py', '--new', out, '--ref_data', prev[-1], '--ref_rel', prev[-1],
         '--lo', '2026-09-01', '--hi', json.load(open(f'{prev[-1]}/build.json'))['last_day']])
for u in ('csi300', 'csi800'):
    run([PY, f'{HERE}/paper_infer.py', '--data', out, '--set', f'fwd_{tag}', '--universe', u, '--lo', '2026-11-01'])
run([PY, f'{HERE}/paper_forward.py', '--release', rel])
print(f'done {tag} in {time.time() - t0:.0f}s', flush=True)

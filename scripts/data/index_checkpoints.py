"""Index the local model store and paper-trading checkpoints with relative symlinks."""
import os
import re
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
MODEL = ROOT / 'model'
THRESHOLD = ROOT / 'results/r08_paper/threshold/checkpoints'
CATALOG = ROOT / 'checkpoints/catalog'
ROUNDS = {
    'MARS_r4_ckpt': 'r04_fusion',
    'MARS_r6': 'r06_residuals',
    'MARS_r7': 'r07_rolling',
    'MARS_r8': 'r08_paper/rolling',
}


def entry(source):
    if source == MODEL / 'performance.xlsx':
        return Path('official/performance.xlsx')
    official = re.fullmatch(r'(csi300|csi800)_(opensource|original)_(\d+)\.pkl', source.name)
    if official and source.parent == MODEL:
        pool, dataset, seed = official.groups()
        return Path('official', pool, f'{dataset}_seed_{int(seed):02}.pkl')

    group = ('r08_paper/threshold' if source.parent == THRESHOLD
             else ROUNDS.get(source.relative_to(MODEL).parts[0]))
    match = re.fullmatch(r'(.+)_(csi300|csi800)(?:_(full|fold\d+|static|y\d{4}))?_(\d+)_e(\d+)\.pkl',
                         source.name)
    if group and match:
        tag, pool, split, seed, epoch = match.groups()
        return Path(group, tag, pool, split or '', f'seed_{int(seed):02}_epoch_{int(epoch):02}.pkl')


def main():
    total = created = 0
    for folder in (MODEL, THRESHOLD):
        for source in sorted(folder.rglob('*')):
            if not source.is_file():
                continue
            name = entry(source)
            if name is None:
                print(f'Skipping unknown file: {source}', file=sys.stderr)
                continue
            link = CATALOG / name
            target = os.path.relpath(source, link.parent)
            if not link.is_symlink() or os.readlink(link) != target:
                # symlink_to refuses to overwrite existing files or conflicting links.
                link.parent.mkdir(exist_ok=True, parents=True)
                link.symlink_to(target)
                created += 1
            total += 1
    print(f'{total} entries in {CATALOG} ({created} new)')


if __name__ == '__main__':
    main()

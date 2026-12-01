"""Collect independent scenes under a fixed raw-data budget."""
from pathlib import Path
import argparse, fcntl, json, os, shutil, subprocess, sys, time

R = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(R))

from world_model.provenance import sha
from paths import CONFIG, RESULTS

OUT = RESULTS


def write(path, value):
    temporary = path.with_suffix(path.suffix + '.tmp')
    temporary.write_text(json.dumps(value, indent=2))
    temporary.replace(path)


def main():
    p = argparse.ArgumentParser()
    p.add_argument('--train', type=int, default=360)
    p.add_argument('--val', type=int, default=40)
    p.add_argument('--output', type=Path, default=R / 'data/raw')
    a = p.parse_args()
    DATA = a.output.resolve()
    DATA.mkdir(parents=True, exist_ok=True)
    OUT.mkdir(parents=True, exist_ok=True)
    logs = OUT / 'collection_logs'
    logs.mkdir(exist_ok=True)
    lock = (DATA / 'collection.lock').open('a')
    fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
    targets = {'train': a.train, 'val': a.val}
    accepted = {'train': [], 'val': []}
    cursor = {'train': 20000, 'val': 50000}
    rejected = []
    started = time.time()

    def status(phase, **extra):
        write(
            OUT / 'collection_status.json',
            dict(phase=phase, pid=os.getpid(), updated_at=time.time(),
                 elapsed=time.time() - started, targets=targets, accepted={
                     s: len(x)
                     for s, x in accepted.items()
                 }, rejected=len(rejected), **extra))

    def manifest(complete=False):
        result = {
            'schema': 'hierarchical_multiview_v9',
            'repair_version': 'grasp_v11_collection',
            'complete': complete,
            'seed_groups': {},
            'trajectories': [],
            'split_unit': 'initialization including all variants',
            'raw_budget_gib': 100,
            'test_opened': False,
            'label_policy': 'v11 live labels for new records; versioned semantic repair for all training sources'
        }
        for split, reports in accepted.items():
            for record in reports:
                result['seed_groups'][str(record['seed'])] = split
                result['trajectories'].extend(record['trajectories'])
        return result

    try:
        # Read completed records before deciding whether the physical budget is full.
        for split in accepted:
            for path in sorted((DATA / 'collection').glob('*.json'), key=lambda p: int(p.stem)):
                seed = int(path.stem)
                if not ((split == 'train' and 20000 <= seed < 49000) or
                        (split == 'val' and 50000 <= seed < 59000)):
                    continue
                record = json.loads(path.read_text())
                cursor[split] = max(cursor[split], seed + 1)
                if record.get('eligible'):
                    for row in record['trajectories']:
                        row['sha256'] = sha(DATA / row['file'])
                    accepted[split].append(record)
                else:
                    rejected.append(record)
        while any(len(accepted[s]) < targets[s] for s in targets):
            raw_bytes = sum(p.stat().st_size for p in DATA.glob('*.h5'))
            if raw_bytes >= (100 - 4) * 1024**3: break
            if shutil.disk_usage(DATA).free < 40 * 1024**3:
                raise RuntimeError('Minimum free disk reserve reached; no deletion')
            split = min((s for s in targets if len(accepted[s]) < targets[s]),
                        key=lambda s: len(accepted[s]) / targets[s])
            seed = cursor[split]
            if seed >= (49000 if split == 'train' else 59000):
                raise RuntimeError('Eligibility pool exhausted')
            status('collecting', active_split=split, active_seed=seed, raw_bytes=raw_bytes)
            with (logs / f'{split}_{seed}.log').open('a') as log:
                result = subprocess.run([
                    sys.executable,
                    str(R / 'scripts/collect.py'), '--seed',
                    str(seed), '--split', split, '--config',
                    str(CONFIG), '--output',
                    str(DATA)
                ], stdout=log, stderr=subprocess.STDOUT)
            if result.returncode:
                raise RuntimeError(
                    f'Infrastructure failure for {seed}; retained log; no substituted seed')
            record = json.loads((DATA / 'collection' / f'{seed}.json').read_text())
            cursor[split] += 1
            if record.get('eligible'):
                for row in record['trajectories']:
                    row['sha256'] = sha(DATA / row['file'])
                accepted[split].append(record)
            else:
                rejected.append(record)
            write(DATA / 'manifest.in_progress.json', manifest())
            print(
                json.dumps({
                    'accepted': {
                        s: len(x)
                        for s, x in accepted.items()
                    },
                    'last_seed': seed
                }), flush=True)
        if len(accepted['train']) < 32 or len(accepted['val']) < 8:
            raise RuntimeError('Insufficient frozen expanded partitions')
        target = DATA / 'manifest.json'
        if target.exists(): raise ValueError('Expanded manifest already frozen')
        write(target, manifest(True))
        status('collected_pending_semantic_repair', manifest=str(target))
    except Exception as exc:
        status('failed', error=f'{type(exc).__name__}: {exc}')
        raise


if __name__ == '__main__': main()

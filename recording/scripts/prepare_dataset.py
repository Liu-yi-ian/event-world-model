"""Freeze source episodes and create auditable label sidecars, never edit raw HDF5."""
from pathlib import Path
import argparse, hashlib, json, os, sys
import h5py, numpy as np

R = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(R))
from grasp.labels import repair_labels, SCHEMA

from world_model.provenance import sha


def prepare(sources, output):
    out = Path(output).resolve()
    out.mkdir(parents=True, exist_ok=True)
    if (out / 'manifest.json').exists(): raise ValueError('Refuse to overwrite a frozen dataset')
    (out / 'labels').mkdir(exist_ok=True)
    result = {
        'schema': 'grasp_v11',
        'label_schema': SCHEMA,
        'complete': True,
        'seed_groups': {},
        'trajectories': [],
        'source_manifests': [],
        'test_opened': False,
        'raw_files_modified': False
    }
    seen = set()
    for source in sources:
        source = Path(source).resolve()
        raw = source.read_bytes()
        meta = json.loads(raw)
        result['source_manifests'].append({
            'path': str(source),
            'sha256': hashlib.sha256(raw).hexdigest()
        })
        for row in meta['trajectories']:
            if row['split'] not in ('train', 'val'): continue
            path = (source.parent / row['file']).resolve()
            if str(path) in seen: continue
            seen.add(str(path))
            seed = str(row['seed'])
            split = row['split']
            if result['seed_groups'].setdefault(seed, split) != split:
                raise ValueError('Initialization leakage')
            digest = sha(path)
            if row.get('sha256') and digest != row['sha256']:
                raise ValueError('Raw source changed: ' + str(path))
            with h5py.File(path, 'r') as f:
                if f.attrs.get('collection_error', ''):
                    raise ValueError('Infrastructure failure in source')
                ep = f['endpoints']
                times = ep['t'][:]
                pose = ep['target_pose'][:]
                rawlabels = ep['labels'][:]
                assert abs(times[0]) < 1e-9 and np.allclose(np.diff(times), .012, atol=1e-8)
                initial = float(f.attrs.get('label_initial_z', pose[0, 2]))
                threshold = float(f.attrs.get('label_lift_threshold', .03))
                labels, mask, stats = repair_labels(rawlabels, pose, initial, threshold)
                side = out / 'labels' / f'{digest}.npz'
                np.savez_compressed(side, labels=labels, mask=mask, initial_z=initial,
                                    threshold=threshold, source_sha256=digest, schema=SCHEMA)
                native_success = bool(f.attrs['native_success'])
                if native_success and not stats['ever_lifted']:
                    raise ValueError('Final success without recorded lift')
                role = str(f.attrs['proposal_role'])
                if role == 'controller_matched_desired_targets' and not native_success:
                    raise ValueError('Invalid imitation target')
                record = dict(
                    row, file=os.path.relpath(path, out), sha256=digest, frames=len(times),
                    label_file=str(side.relative_to(out)), label_sha256=sha(side),
                    label_audit=stats, success=native_success, proposal_role=role,
                    collection_protocol=str(
                        f.attrs.get('collection_protocol', 'legacy physical trajectory')),
                    plan_file=os.path.relpath(source.parent / 'plans' / f'seed_{seed}.pkl', out))
                result['trajectories'].append(record)
    if not result['trajectories']: raise ValueError('No training data')
    result['counts'] = {
        s: {
            'initializations': sum(v == s for v in result['seed_groups'].values()),
            'trajectories': sum(r['split'] == s for r in result['trajectories'])
        }
        for s in ['train', 'val']
    }
    target = out / 'manifest.json'
    target.write_text(json.dumps(result, indent=2, allow_nan=True))
    audit = {
        'passed': True,
        'scope': 'label semantics and immutable source provenance; not model performance',
        'manifest_sha256': sha(target),
        'counts': result['counts'],
        'lift_changed_frames': sum(r['label_audit']['lift_changed_frames']
                                   for r in result['trajectories']),
        'unknown_progress_frames': sum(r['label_audit']['unknown_progress_frames']
                                       for r in result['trajectories'])
    }
    (out / 'audit.json').write_text(json.dumps(audit, indent=2))
    return audit


if __name__ == '__main__':
    p = argparse.ArgumentParser()
    p.add_argument('--sources', nargs='+', required=True)
    p.add_argument('--output', required=True)
    a = p.parse_args()
    print(json.dumps(prepare(a.sources, a.output)), flush=True)

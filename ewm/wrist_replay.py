"""Replay renders for the `single`-family controlled-perturbation episodes: active-arm wrist latents
of every frame and (--context) the visual-level context tokens at the anchor frames.

Those episodes were recorded with the head camera only. They are re-simulated by replaying their
recorded 4 ms effective drive commands (the same stream the cache's `commands.npy` holds) from
the same initialisation and target-motion plan. The cameras are rendered at exactly the recorded
frame times, then encoded with the frozen LeWM encoder used for the expert cache (`cache.py`).
Replay fidelity is checked against the recorded measured joint positions and lift label at every
frame (--check) and against the recorded head latents (--context). Outputs in <cache>:
  wrist.npy (frames, 48, 224), aligned 1:1 with tokens.npy, and wrist_replay.json
  wrist_valid.json   valid prefix per episode (--check)
  ctx.npy            (anchors, 2, 192, 200), per-trajectory offsets in index.json, ctx_replay.json (--context)
Usage: python -m ewm.wrist_replay research/data/ewm/perturbed [more caches] --workers 5 [--check | --context]
"""
import argparse, json, time
from multiprocessing import get_context
from pathlib import Path
import numpy as np
import torch
from . import MANIFEST
from .encoder import FrozenLeWMEncoder, DIM

CMD = .004
_ENC = {}


def replay(job):
    root, row, plan_file = job
    part = Path(root) / 'wrist_parts' / (Path(row['file']).stem + '.npz')
    if part.exists():
        return json.loads(str(np.load(part)['fidelity']))
    torch.set_num_threads(4)   # several workers share the CPU; default threading oversubscribes it
    from .sim import Episode
    cache_cmd = np.load(Path(root) / 'commands.npy', mmap_mode='r')[row['cmd']:row['cmd'] + row['cmds']]
    frames = np.load(Path(root) / 'frames.npz')
    q_rec = frames['q'][row['frame']:row['frame'] + row['frames'], :14]
    lift_rec = frames['labels'][row['frame']:row['frame'] + row['frames'], 2]
    ep = Episode(row['seed'], plan_file, max_seconds=row['cmds'] * CMD + 1.)
    ep.render = lambda: dict(t=ep.t, events=np.empty((0, 4)))   # head camera / events are not needed
    shots, q, lift = [ep.render_wrist()], [ep.measured_q()[:14]], [0.]
    for j in range(row['cmds']):
        u = np.asarray(cache_cmd[j, 1:29], np.float64)
        ep.step(u[:14], u[14:])
        if int(round(ep.t / CMD)) % 3 == 0:
            ep.env._update_render()   # as in the closed loop, where the head render precedes it
            shots.append(ep.render_wrist()); q.append(ep.measured_q()[:14])
            lift.append(float(float(ep.env.can.get_pose().p[2]) - ep.start_z > .03))
    ep.close()
    assert len(shots) == row['frames'], (row['file'], len(shots), row['frames'])
    if 'enc' not in _ENC:
        _ENC['enc'] = FrozenLeWMEncoder().cuda()
    enc = _ENC['enc']
    z = []
    with torch.no_grad(), torch.autocast('cuda', dtype=torch.bfloat16):
        for s in range(0, len(shots), 128):
            c = shots[s:s + 128]
            z.append(enc(torch.as_tensor(np.stack([x['rgb'] for x in c]), device='cuda'),
                         torch.as_tensor(np.stack([x['depth'] for x in c]), device='cuda'),
                         torch.as_tensor(np.stack([x['valid'] for x in c]), device='cuda')).float().cpu().numpy())
    torch.cuda.empty_cache()
    dq = np.abs(np.stack(q) - q_rec)
    arm = [0, 1, 2, 3, 4, 5, 7, 8, 9, 10, 11, 12]
    fid = dict(file=row['file'], max_dq=float(dq[:, arm].max()), mean_dq=float(dq[:, arm].mean()),
               max_dgrip=float(dq[:, [6, 13]].max()), lift_agree=float((np.array(lift) == lift_rec).mean()),
               lift_rec=bool(lift_rec.max() > .5), lift_rep=bool(max(lift) > .5))
    part.parent.mkdir(exist_ok=True)
    np.savez(part, z=np.concatenate(z).astype(np.float16), fidelity=json.dumps(fid))
    return fid


ANCHOR_EVERY = 8   # frames: context tokens at every 8th frame, as in the expert cache (cache.py)


def context(job):
    """Unpooled head and wrist tokens (visual-level context) at the anchor frames of one episode,
    by replaying its recorded commands and rendering both views at those frames only."""
    root, row, plan_file = job
    part = Path(root) / 'ctx_parts' / (Path(row['file']).stem + '.npz')
    if part.exists():
        return json.loads(str(np.load(part)['check']))
    torch.set_num_threads(4)
    from .sim import Episode
    cache_cmd = np.load(Path(root) / 'commands.npy', mmap_mode='r')[row['cmd']:row['cmd'] + row['cmds']]
    ep = Episode(row['seed'], plan_file, max_seconds=row['cmds'] * CMD + 1.)
    head = type(ep).render.__get__(ep)                          # head RGB-D at the current state
    ep.render = lambda: dict(t=ep.t, events=np.empty((0, 4)))   # no rendering between anchors
    shots, frame = [(head(), ep.render_wrist())], 0
    for j in range(row['cmds']):
        u = np.asarray(cache_cmd[j, 1:29], np.float64)
        ep.step(u[:14], u[14:])
        if int(round(ep.t / CMD)) % 3 == 0:
            frame += 1
            if frame % ANCHOR_EVERY == 0 and frame < row['frames']:
                shots.append((head(), ep.render_wrist()))
    ep.close()
    assert len(shots) == -(-row['frames'] // ANCHOR_EVERY), (row['file'], len(shots), row['frames'])
    if 'enc' not in _ENC:
        _ENC['enc'] = FrozenLeWMEncoder().cuda()
    enc, out, pooled = _ENC['enc'], [], []
    with torch.no_grad(), torch.autocast('cuda', dtype=torch.bfloat16):
        for v in range(2):
            x = [s[v] for s in shots]
            p, c = enc(torch.as_tensor(np.stack([f['rgb'] for f in x]), device='cuda'),
                       torch.as_tensor(np.stack([f['depth'] for f in x]), device='cuda'),
                       torch.as_tensor(np.stack([f['valid'] for f in x]), device='cuda'), context=True)
            out.append(c.float().cpu().numpy()); pooled.append(p.float().cpu().numpy())
    torch.cuda.empty_cache()
    # agreement of the replayed head view with the recorded head latents at the anchors
    rec = np.load(Path(root) / 'tokens.npy', mmap_mode='r')[row['frame']:row['frame'] + row['frames']:ANCHOR_EVERY]
    check = dict(file=row['file'], head_max_abs=float(np.abs(pooled[0] - rec.astype(np.float32)).max()))
    part.parent.mkdir(exist_ok=True)
    np.savez(part, ctx=np.stack(out, 1).astype(np.float16), check=json.dumps(check))
    return check


TOL = dict(arm=.01, grip=.05, progress=.01)   # rad, normalised opening, route fraction


def valid_prefix(viol):
    """Frames in which the replayed scene is the recorded one, judged geometrically: arm joints and
    gripper opening within TOL, and DOMINO progress (1 - |EE - can| / initial distance, initial ~0.3-0.5 m)
    within TOL, which with the arm matched pins the can's distance from the end effector to a few mm
    (a dropped, slipped or pushed can shows up here). Success must agree. The thresholded contact
    (finger touches can) and lift (can > 3 cm) labels are not used: on these data they flip a frame or
    two apart at the threshold while arm, gripper and progress agree (arm within 0.002 rad), i.e. on
    millimetre differences that leave the image unchanged."""
    return min([viol[k][str(TOL[k])] for k in TOL] + [viol['success']])


def check(job):
    """Per-frame replay/recording agreement -> length of the prefix in which the replayed scene is
    the recorded one. The cache stores the gripper command as a normalised float32, so arbitrary
    commands map back to drive targets that can differ by ~1 ulp; this is
    invisible in free motion but contact with the can amplifies it, so late in some episodes the
    replay (and thus its wrist view) drifts from the recorded head view. Frames after the first
    disagreement are excluded from dual-view training (data.py, wrist_state)."""
    root, row, plan_file = job
    torch.set_num_threads(4)
    from .sim import Episode
    cache_cmd = np.load(Path(root) / 'commands.npy', mmap_mode='r')[row['cmd']:row['cmd'] + row['cmds']]
    frames = np.load(Path(root) / 'frames.npz')
    q_rec = frames['q'][row['frame']:row['frame'] + row['frames'], :14]
    lab_rec = frames['labels'][row['frame']:row['frame'] + row['frames']]
    ep = Episode(row['seed'], plan_file, max_seconds=row['cmds'] * CMD + 1.)
    ep.render = lambda: dict(t=ep.t, events=np.empty((0, 4)))
    q, lab = [ep.measured_q()[:14]], [ep.labels()]   # labels() advances the progress tracker, as when recorded
    for j in range(row['cmds']):
        u = np.asarray(cache_cmd[j, 1:29], np.float64)
        ep.step(u[:14], u[14:])
        if int(round(ep.t / CMD)) % 3 == 0:
            q.append(ep.measured_q()[:14]); lab.append(ep.labels())
    ep.close()
    q, lab = np.stack(q), np.stack(lab)
    arm = [0, 1, 2, 3, 4, 5, 7, 8, 9, 10, 11, 12]
    d_arm, d_grip = np.abs(q - q_rec)[:, arm].max(1), np.abs(q - q_rec)[:, [6, 13]].max(1)
    d_prog = np.abs(lab[:, 0] - lab_rec[:, 0])
    first = lambda bad: int(np.argmax(bad)) if bad.any() else len(bad)
    # first violating frame per criterion and tolerance (so the tolerance can be chosen afterwards)
    viol = dict(arm={str(x): first(d_arm > x) for x in (.002, .005, .01, .02, .05)},
                grip={str(x): first(d_grip > x) for x in (.02, .05, .1)},
                progress={str(x): first(d_prog > x) for x in (.002, .005, .01, .02, .05)},
                **{k: first(lab[:, c] != lab_rec[:, c]) for c, k in ((1, 'contact'), (2, 'lift'), (3, 'success'))})
    return dict(file=row['file'], frames=row['frames'], valid=valid_prefix(viol), viol=viol,
                first_contact=int(np.argmax(lab_rec[:, 1] > .5)) if (lab_rec[:, 1] > .5).any() else None)


def write_valid(root, out):
    (root / 'wrist_valid.json').write_text(json.dumps(dict(
        tolerance=dict(TOL, labels=['success']), episodes={r['file']: r['valid'] for r in out}, detail=out), indent=1))
    kept = sum(r['valid'] for r in out) / sum(r['frames'] for r in out)
    print(root.name, 'valid frame fraction', round(kept, 4), 'episodes truncated',
          sum(r['valid'] < r['frames'] for r in out), '/', len(out), flush=True)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('caches', type=Path, nargs='+')
    parser.add_argument('--workers', type=int, default=6)
    parser.add_argument('--limit', type=int, default=0, help='first N episodes per cache (speed test)')
    parser.add_argument('--check', action='store_true',
                        help='per-frame replay agreement only -> <cache>/wrist_valid.json (valid prefix per episode)')
    parser.add_argument('--revalid', action='store_true',
                        help='recompute the valid prefixes of an existing wrist_valid.json with valid_prefix (no replay)')
    parser.add_argument('--context', action='store_true',
                        help='visual-level context tokens at the anchor frames -> <cache>/ctx.npy, index offsets')
    args = parser.parse_args(argv)
    if args.revalid:
        for root in args.caches:
            out = json.loads((root / 'wrist_valid.json').read_text())['detail']
            for r in out:
                r['valid'] = valid_prefix(r['viol'])
            write_valid(root, out)
        return
    plans = {(r['seed'], r['variant']): MANIFEST.parent / r['plan_file']
             for r in json.loads(MANIFEST.read_text())['trajectories']}
    for root in args.caches:
        root = root.resolve()
        index = json.loads((root / 'index.json').read_text())['trajectories']
        rows = index[:args.limit or None]
        jobs = [(str(root), r, str(plans[(r['seed'], r['variant'])])) for r in rows]
        if args.context:
            started, checks = time.time(), []
            with get_context('spawn').Pool(args.workers, maxtasksperchild=10) as pool:
                for i, res in enumerate(pool.imap_unordered(context, jobs)):
                    checks.append(res)
                    if i % 20 == 0 or i == len(jobs) - 1:
                        print(f'context {root.name} {i + 1}/{len(jobs)} {time.time() - started:.0f}s {res}', flush=True)
            if args.limit:
                continue
            full = json.loads((root / 'index.json').read_text())
            n = sum(-(-r['frames'] // ANCHOR_EVERY) for r in full['trajectories'])
            first = np.load(root / 'ctx_parts' / (Path(full['trajectories'][0]['file']).stem + '.npz'))['ctx']
            out = np.lib.format.open_memmap(root / 'ctx.npy', mode='w+', dtype=np.float16, shape=(n, ) + first.shape[1:])
            off = 0
            for r in full['trajectories']:
                c = np.load(root / 'ctx_parts' / (Path(r['file']).stem + '.npz'))['ctx']
                out[off:off + len(c)] = c
                r['ctx'] = off
                off += len(c)
            out.flush()
            full['anchor_every'] = ANCHOR_EVERY
            (root / 'index.json').write_text(json.dumps(full, indent=1))
            (root / 'ctx_replay.json').write_text(json.dumps(checks, indent=1))
            print(root.name, 'ctx.npy', n, 'anchors; head replay max abs diff (median, max)',
                  float(np.median([c['head_max_abs'] for c in checks])), float(max(c['head_max_abs'] for c in checks)), flush=True)
            continue
        if args.check:
            started, out = time.time(), []
            with get_context('spawn').Pool(args.workers, maxtasksperchild=10) as pool:
                for i, res in enumerate(pool.imap_unordered(check, jobs)):
                    out.append(res)
                    if i % 20 == 0 or i == len(jobs) - 1:
                        print(f'check {root.name} {i + 1}/{len(jobs)} {time.time() - started:.0f}s {res}', flush=True)
            if not args.limit:
                write_valid(root, out)
            continue
        started, fids = time.time(), []
        with get_context('spawn').Pool(args.workers, maxtasksperchild=10) as pool:
            for i, fid in enumerate(pool.imap_unordered(replay, jobs)):
                fids.append(fid)
                if i % 20 == 0 or i == len(jobs) - 1:
                    print(f'{root.name} {i + 1}/{len(jobs)} {time.time() - started:.0f}s {fid}', flush=True)
        if args.limit:
            continue
        total = sum(r['frames'] for r in index)
        out = np.lib.format.open_memmap(root / 'wrist.npy', mode='w+', dtype=np.float16, shape=(total, 48, DIM))
        for r in index:
            out[r['frame']:r['frame'] + r['frames']] = np.load(root / 'wrist_parts' / (Path(r['file']).stem + '.npz'))['z']
        out.flush()
        (root / 'wrist_replay.json').write_text(json.dumps(fids, indent=1))
        print(root.name, 'wrist.npy', total, 'frames; max_dq median', float(np.median([f['max_dq'] for f in fids])),
              'lift outcome agreement', float(np.mean([f['lift_rec'] == f['lift_rep'] for f in fids])), flush=True)


if __name__ == '__main__':
    main()

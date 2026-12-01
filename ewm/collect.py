"""Controlled perturbations of actions and execution timing.

Replays recorded evaluation-motion command streams of TRAIN initialisations in DOMINO under one of
two perturbation families, and records the same quantities as the training data (frozen latents
every 12 ms, raw events, measured q, effective 4 ms commands, native labels).

  single    one perturbation from an onset: time warp (arriving early/late), joint offsets of the
            active arm, shifted gripper timing, or a mild combination (wrist latents and context
            tokens come from ewm.wrist_replay)
  segments  the planner's candidate family (agent.py), re-drawn every 0.3-1.5 s as the planner
            re-chooses: speed rate 0.6-1.6, active-arm joint offsets up to +-0.12 rad ramped in over
            0.384 s, and the gripper taking the opposite of the recorded command from a switch time
            to the end of the segment. Wrist latents of every frame and the context tokens of the
            anchor frames are recorded directly.

Each episode is written to <out>/episodes/<seed>_<k>.npz; `merge` builds a cache directory.
"""
import argparse, json, os, time
from multiprocessing import get_context
from pathlib import Path
import h5py
import numpy as np
import torch
from . import MANIFEST, RESEARCH
from .encoder import FrozenLeWMEncoder, DIM

ANCHOR_EVERY = 8   # frames between context anchors (96 ms), as in cache.py

CMD = .004


def perturbation(rng, duration, active):
    kind = rng.choice(['warp', 'offset', 'gripper', 'combo'])
    onset = float(rng.uniform(.5, max(.6, min(3.5, duration - 1.5))))
    p = dict(kind=str(kind), onset=onset, rate=1., offset=np.zeros(14), grip_shift=0.)
    scale = .5 if kind == 'combo' else 1.
    if kind in ('warp', 'combo'):
        p['rate'] = float(1 + scale * rng.choice([-1, 1]) * rng.uniform(.15, .4))
    if kind in ('offset', 'combo'):
        joints = rng.choice(active[:6], size=int(rng.integers(1, 3)), replace=False)
        p['offset'][joints] = scale * rng.choice([-1, 1], len(joints)) * rng.uniform(.03, .12, len(joints))
    if kind == 'gripper' and rng.random() < .5:
        # close the gripper for a while before the recorded grasp, then reopen (closed but empty)
        start = float(rng.uniform(.5, max(.6, duration * .4)))
        p['pulse'] = (start, start + float(rng.uniform(.3, 1.2)))
    elif kind in ('gripper', 'combo'):
        p['grip_shift'] = float(scale * rng.choice([-1, 1]) * rng.uniform(.3, 1.5))
    return p


def commanded(cmd, t, p, grip_index):
    """Perturbed command (28) at physical time t from the recorded 4 ms stream."""
    def at(tt):
        r = int(np.clip(np.floor(tt / CMD + 1e-6), 0, len(cmd) - 1))
        return cmd[r, 2:30].copy()
    tau = t if t < p['onset'] else p['onset'] + (t - p['onset']) * p['rate']
    u = at(tau)
    u[14:] *= p['rate'] if t >= p['onset'] else 1.
    ramp = np.clip((t - p['onset']) / .5, 0, 1)
    u[:14] += ramp * p['offset']
    g = at(t - p['grip_shift'] if t >= p['onset'] else t)
    u[grip_index], u[14 + grip_index] = g[grip_index], g[14 + grip_index]
    pulse = p.get('pulse')
    if pulse is not None and pulse[0] <= t < pulse[1]:
        u[grip_index], u[14 + grip_index] = 0., 0.
    return u


RATE, OFFSET, RAMP = (.6, 1.6), .12, .384   # as the planner's candidate family (agent.py)


def segments(rng, horizon, active):
    """Per-4 ms schedule of the segments family over `horizon` seconds: source time tau,
    speed rate, active-arm offsets (ramped) and gripper override (nan = recorded command)."""
    n = int(round(horizon / CMD))
    rate, offset, switch = np.ones(n), np.zeros((n, 14)), np.full(n, np.nan)
    t, prev = 0., np.zeros(14)
    plan = []
    while t < horizon:
        end = t + float(rng.uniform(.3, 1.5))
        r = float(rng.uniform(*RATE)) if rng.random() < .8 else 1.
        off = np.zeros(14)
        off[active[:6]] = rng.uniform(-OFFSET, OFFSET, 6) * (rng.random(6) < .5)
        sw = float(rng.uniform(t, end)) if rng.random() < .3 else None
        plan.append(dict(start=round(t, 3), end=round(end, 3), rate=round(r, 3), offset=np.round(off[active[:6]], 4).tolist(),
                         switch=None if sw is None else round(sw, 3)))
        a, b = int(round(t / CMD)), min(n, int(round(end / CMD)))
        rate[a:b] = r
        ramp = np.clip((np.arange(a, b) * CMD - t) / RAMP, 0, 1)[:, None]
        offset[a:b] = prev + ramp * (off - prev)
        prev = offset[b - 1].copy() if b > a else prev
        if sw is not None:
            switch[int(round(sw / CMD)):b] = 1.   # marks the override; value set from the recorded command
        t = end
    tau = np.concatenate(([0.], np.cumsum(rate[:-1] * CMD)))
    return dict(tau=tau, rate=rate, offset=offset, switch=switch, plan=plan)


def commanded_segments(cmd, j, sched, grip_index):
    """Perturbed command (28) at 4 ms step j of the segments family."""
    at = lambda tt: cmd[int(np.clip(np.floor(tt / CMD + 1e-6), 0, len(cmd) - 1)), 2:30].copy()
    u = at(sched['tau'][j])
    u[14:] *= sched['rate'][j]
    u[:14] += sched['offset'][j]
    if not np.isnan(sched['switch'][j]):
        start = j
        while start > 0 and not np.isnan(sched['switch'][start - 1]):
            start -= 1
        u[grip_index] = 1. - np.round(at(sched['tau'][start])[grip_index])   # opposite of the command at the switch
        u[14 + grip_index] = 0.
    return u


def run(job):
    row, k, out = job[:3]
    family = job[3] if len(job) > 3 else 'single'
    from .sim import Episode
    target = Path(out) / 'episodes' / f'{row["seed"]}_{k}.npz'
    if target.exists():
        return None
    rng = np.random.default_rng(row['seed'] * 100 + k)
    with h5py.File(MANIFEST.parent / row['file'], 'r') as f:
        cmd = f['commands/effective_start_end_position_velocity'][:]
        g = float(f.attrs['task_condition'])
    active = list(range(7, 14)) if g > 0 else list(range(7))
    encoder = FrozenLeWMEncoder().cuda()
    if family == 'single':
        p = perturbation(rng, len(cmd) * CMD, active)
        ep = Episode(row['seed'], MANIFEST.parent / row['plan_file'], max_seconds=len(cmd) * CMD + 2.)
    else:
        horizon = 12.   # the evaluation episode length
        sched = segments(rng, horizon, active)
        p = dict(kind='segments', plan=sched['plan'])
        ep = Episode(row['seed'], MANIFEST.parent / row['plan_file'], max_seconds=horizon)
    frames, q, labels, commands, events = [ep.frame], [ep.measured_q()], [ep.labels()], [], [ep.frame['events']]
    wrists = [ep.render_wrist()] if family == 'segments' else None
    j = 0
    while not ep.done:
        t = ep.t
        u = commanded(cmd, t, p, active[6]) if family == 'single' else \
            commanded_segments(cmd, min(j, len(sched['rate']) - 1), sched, active[6])
        frame = ep.step(u[:14], u[14:])
        j += 1
        commands.append(np.r_[t, ep.drive_state()])
        events.append(frame['events'])
        if int(round(ep.t / CMD)) % 3 == 0:
            frames.append(frame); q.append(ep.measured_q()); labels.append(ep.labels())
            if wrists is not None:
                wrists.append(ep.render_wrist())
    with torch.no_grad(), torch.autocast('cuda', dtype=torch.bfloat16):
        z = torch.cat([encoder(torch.as_tensor(np.stack([f['rgb'] for f in frames[i:i + 256]]), device='cuda'),
                               torch.as_tensor(np.stack([f['depth'] for f in frames[i:i + 256]]), device='cuda'),
                               torch.as_tensor(np.stack([f['valid'] for f in frames[i:i + 256]]), device='cuda')).float()
                       for i in range(0, len(frames), 256)])
        extra = {}
        if wrists is not None:   # wrist latents of every frame, context tokens of the anchor frames
            enc = lambda fs, ctx: encoder(torch.as_tensor(np.stack([f['rgb'] for f in fs]), device='cuda'),
                                          torch.as_tensor(np.stack([f['depth'] for f in fs]), device='cuda'),
                                          torch.as_tensor(np.stack([f['valid'] for f in fs]), device='cuda'), context=ctx)
            zw = torch.cat([enc(wrists[i:i + 256], False).float() for i in range(0, len(wrists), 256)])
            ch = enc(frames[::ANCHOR_EVERY], True)[1].float()
            cw = enc(wrists[::ANCHOR_EVERY], True)[1].float()
            extra = dict(wrist=zw.cpu().numpy().astype(np.float16), ctx=torch.stack((ch, cw), 1).cpu().numpy().astype(np.float16))
    ev = np.concatenate([e for e in events if len(e)]) if any(len(e) for e in events) else np.empty((0, 4))
    target.parent.mkdir(parents=True, exist_ok=True)
    np.savez(target, **extra, tokens=z.cpu().numpy().astype(np.float16), t=np.array([f['t'] for f in frames]),
             q=np.stack(q), labels=np.stack(labels), commands=np.stack(commands).astype(np.float32),
             ev_t=ev[:, 2].astype(np.float32), ev_x=ev[:, 0].astype(np.uint8), ev_y=ev[:, 1].astype(np.uint8),
             ev_p=ev[:, 3].astype(np.int8),
             meta=json.dumps(dict(seed=row['seed'], source=row['file'], variant=row['variant'], g=g,
                                  success=bool(ep.success), reason=ep.reason, lifted=bool(ep.lifted),
                                  perturbation={k2: (v.tolist() if isinstance(v, np.ndarray) else v)
                                                for k2, v in p.items()})))
    result = dict(seed=row['seed'], k=k, kind=p['kind'], success=ep.success, reason=ep.reason, lifted=ep.lifted,
                  seconds=ep.t)
    ep.close()
    return result


def merge(out, role='perturbed_replay', val_every=0, name='cache', delete_merged=False):
    """Assemble <out>/episodes/*.npz not already in another <out>/cache* directory into <out>/<name>
    (the main cache's format). val_every > 0: initialisation seeds with seed % val_every == 0 form
    the held-out split 'val_<role suffix>'.
    delete_merged removes the merged episode files afterwards (the cache holds the same data)."""
    done = set()
    for idx in Path(out).glob('cache*/index.json'):
        if idx.parent.name != name:
            done |= {r['file'] for r in json.loads(idx.read_text())['trajectories']}
    files = sorted(f for f in (Path(out) / 'episodes').glob('*.npz')
                   if time.time() - f.stat().st_mtime > 60 and f.name not in done)
    dest = Path(out) / name
    if dest.exists():
        import shutil
        shutil.rmtree(dest)
    dest.mkdir(parents=True)
    n = sum(len(np.load(f)['t']) for f in files)
    tokens = np.lib.format.open_memmap(dest / 'tokens.npy', mode='w+', dtype=np.float16, shape=(n, 48, DIM))
    recorded = 'wrist' in np.load(files[0]).files   # segments family: wrist and context recorded directly
    if recorded:
        n_ctx = sum(len(np.load(f)['ctx']) for f in files)
        wrist = np.lib.format.open_memmap(dest / 'wrist.npy', mode='w+', dtype=np.float16, shape=(n, 48, DIM))
        ctx = np.lib.format.open_memmap(dest / 'ctx.npy', mode='w+', dtype=np.float16,
                                        shape=(n_ctx, ) + np.load(files[0])['ctx'].shape[1:])
    ft, fq, fl, fm, cm, et, ex, ey, ep_, index = [], [], [], [], [], [], [], [], [], []
    off = coff = eoff = xoff = 0
    for f in files:
        d = np.load(f)
        meta = json.loads(str(d['meta']))
        m = len(d['t'])
        tokens[off:off + m] = d['tokens']
        if recorded:
            assert len(d['ctx']) == -(-m // ANCHOR_EVERY), f
            wrist[off:off + m] = d['wrist']
            ctx[xoff:xoff + len(d['ctx'])] = d['ctx']
        ft.append(d['t']); fq.append(d['q']); fl.append(d['labels']); fm.append(np.ones_like(d['labels']))
        cm.append(d['commands']); et.append(d['ev_t']); ex.append(d['ev_x']); ey.append(d['ev_y']); ep_.append(d['ev_p'])
        split = 'val_' + role.split('_')[-1] if val_every and meta['seed'] % val_every == 0 else 'train'
        index.append(dict(file=f.name, split=split, success=meta['success'], role=role,
                          seed=meta['seed'], variant=meta['variant'], g=meta['g'], frame=off, frames=m,
                          cmd=coff, cmds=len(d['commands']), ev=eoff, evs=len(d['ev_t']),
                          perturbation=meta['perturbation'], reason=meta['reason'], **(dict(ctx=xoff) if recorded else {})))
        off += m; coff += len(d['commands']); eoff += len(d['ev_t'])
        if recorded:
            xoff += len(d['ctx'])
    tokens.flush()
    if recorded:
        wrist.flush(); ctx.flush()
    np.savez(dest / 'frames.npz', t=np.concatenate(ft), q=np.concatenate(fq), labels=np.concatenate(fl),
             mask=np.concatenate(fm))
    np.save(dest / 'commands.npy', np.concatenate(cm))
    np.savez(dest / 'events.npz', t=np.concatenate(et), x=np.concatenate(ex), y=np.concatenate(ey), p=np.concatenate(ep_))
    (dest / 'index.json').write_text(json.dumps(dict(trajectories=index, **(dict(anchor_every=ANCHOR_EVERY) if recorded else {})), indent=1))
    print('merged', len(files), 'episodes', n, 'frames into', dest)
    if delete_merged:
        for f in files:
            f.unlink()


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--out', type=Path, default=RESEARCH / 'data/ewm/single')
    parser.add_argument('--per-seed', type=int, default=2)
    parser.add_argument('--seeds', type=int, default=0, help='number of train initialisations (0 = all)')
    parser.add_argument('--workers', type=int, default=3)
    parser.add_argument('--family', choices=['single', 'segments'], default='single')
    parser.add_argument('--episodes', type=int, default=200,
                        help='segments family: number of episodes, one per train initialisation (fixed random subset)')
    parser.add_argument('--merge', action='store_true')
    args = parser.parse_args(argv)
    args.out = args.out.resolve()
    if args.merge:
        merge(args.out)
        return
    rows = json.loads(MANIFEST.read_text())['trajectories']
    source = {}
    for r in rows:   # evaluation-motion streams (variants 1/2) of TRAIN initialisations
        if r['split'] == 'train' and r['variant'] in (1, 2) and r['success']:
            source.setdefault(r['seed'], r)
    if args.family == 'single':
        seeds = sorted(source)[:args.seeds or None]
        jobs = [(source[s], k, str(args.out)) for s in seeds for k in range(args.per_seed)]
    else:   # k = 10 keeps the random streams apart from the single family (k = 0, 1)
        seeds = np.random.default_rng(0).permutation(sorted(source))[:args.episodes]
        jobs = [(source[int(s)], 10, str(args.out), 'segments') for s in seeds]
    args.out.mkdir(parents=True, exist_ok=True)
    log = (args.out / 'collect.jsonl').open('a')
    started = time.time()
    with get_context('spawn').Pool(args.workers, maxtasksperchild=4) as pool:
        for i, res in enumerate(pool.imap_unordered(run, jobs)):
            if res is not None:
                log.write(json.dumps(res) + '\n'); log.flush()
            if i % 10 == 0:
                print(f'{i + 1}/{len(jobs)} {time.time() - started:.0f}s {res}', flush=True)


if __name__ == '__main__':
    main()

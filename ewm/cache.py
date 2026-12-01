"""Build the training cache from the recorded expert trajectories (read-only on the source data).

Output (CACHE directory):
  tokens.npy   (frames, 48, 224) head-camera latents of every 12 ms frame (frozen LeWM, pooled)
  wrist.npy    (frames, 48, 224) active-arm wrist-camera latents of the same frames
  ctx.npy      (anchors, 2, 192, 200) unpooled head and wrist tokens at every 8th frame of a
               trajectory (the RGB-D anchors used in training; context of the visual level)
  frames.npz   per-frame t, q, labels, label mask
  commands.npy per-4ms executed control rows [t_start, position(14), velocity(14)]
  events.npz   per-event t (s, relative to trajectory), x, y (uint8), polarity (int8)
  index.json   per-trajectory offsets/metadata and train-split normalisation statistics
"""
import argparse, json, time
from multiprocessing import Pool
from pathlib import Path
import h5py
import numpy as np
import torch
from . import MANIFEST, CACHE
from .encoder import FrozenLeWMEncoder, DIM, CTX_TOKENS, CTX_DIM

ANCHOR_EVERY = 8    # frames (96 ms, the RGB-D period)


class Moments:
    def __init__(self, shape):
        self.s1, self.s2, self.n = np.zeros(shape), np.zeros(shape), 0

    def add(self, x):   # x (n, ..., shape)
        x = x.reshape((-1, ) + self.s1.shape).astype(np.float64)
        self.s1 += x.sum(0); self.s2 += (x ** 2).sum(0); self.n += len(x)

    def result(self):
        mean = self.s1 / self.n
        return mean.tolist(), np.sqrt(np.maximum(self.s2 / self.n - mean ** 2, 1e-8)).tolist()


def encode(encoder, rgb, depth, valid, anchors):
    """Pooled latents of all frames and context tokens of the anchor frames of one view."""
    z, ctx = [], []
    for s in range(0, len(rgb), 512):
        with torch.no_grad(), torch.autocast('cuda', dtype=torch.bfloat16):
            pooled, c = encoder(torch.as_tensor(rgb[s:s + 512], device='cuda'),
                                torch.as_tensor(depth[s:s + 512].astype(np.float32), device='cuda'),
                                torch.as_tensor(valid[s:s + 512], device='cuda'), context=True)
        z.append(pooled.float().cpu().numpy())
        keep = anchors[(anchors >= s) & (anchors < s + 512)] - s
        ctx.append(c[torch.as_tensor(keep, device='cuda')].float().cpu().numpy())
    return np.concatenate(z), np.concatenate(ctx)


def view_index(g):
    return 2 if g > 0 else 1   # views = (head, left, right); g = +1 right arm, -1 left arm


def read(args):
    root, row = args
    with h5py.File(root / row['file'], 'r') as f:
        ep = f['endpoints']
        g = float(f.attrs['task_condition'])
        k = view_index(g)
        out = dict(t=ep['t'][:], rgb=ep['view_rgb'][:, 0], depth=ep['view_depth'][:, 0],
                   valid=ep['view_valid'][:, 0], wrgb=ep['view_rgb'][:, k], wdepth=ep['view_depth'][:, k],
                   wvalid=ep['view_valid'][:, k], q=ep['q'][:],
                   commands=f['commands/effective_start_end_position_velocity'][:],
                   ev_t=f['events/t'][:], ev_xy=f['events/xy'][:], ev_p=f['events/p'][:], g=g)
    with np.load(root / row['label_file']) as labels:
        out['labels'], out['mask'] = labels['labels'], labels['mask']
    return out


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--manifest', type=Path, default=MANIFEST)
    parser.add_argument('--out', type=Path, default=CACHE)
    parser.add_argument('--limit', type=int, help='first N trajectories only (smoke test)')
    parser.add_argument('--workers', type=int, default=12)
    args = parser.parse_args(argv)
    root = args.manifest.parent
    rows = json.loads(args.manifest.read_text())['trajectories']
    if args.limit:
        rows = rows[:args.limit]
    args.out.mkdir(parents=True, exist_ok=False)
    total = sum(r['frames'] for r in rows)
    n_anchor = sum(-(-r['frames'] // ANCHOR_EVERY) for r in rows)
    memmap = lambda name, shape: np.lib.format.open_memmap(args.out / name, mode='w+', dtype=np.float16, shape=shape)
    tokens, wrist = memmap('tokens.npy', (total, 48, DIM)), memmap('wrist.npy', (total, 48, DIM))
    context = memmap('ctx.npy', (n_anchor, 2, CTX_TOKENS, CTX_DIM))
    encoder = FrozenLeWMEncoder().cuda()
    frame_t, frame_q, frame_labels, frame_mask = [], [], [], []
    commands, ev_t, ev_x, ev_y, ev_p, index = [], [], [], [], [], []
    head_m, wrist_m, ctx_m = Moments(DIM), Moments(DIM), Moments((2, CTX_DIM))
    offset = ctx_offset = cmd_offset = ev_offset = 0
    started = time.time()

    def bounded(pool):  # at most 2*workers decoded trajectories in memory at once
        step = 2 * args.workers
        for s in range(0, len(rows), step):
            yield from pool.map(read, [(root, r) for r in rows[s:s + step]])

    with Pool(args.workers) as pool:
        for i, (row, d) in enumerate(zip(rows, bounded(pool))):
            n = len(d['t'])
            if n != row['frames'] or not np.allclose(np.diff(d['t']), .012, atol=1e-6):
                raise ValueError(f'unexpected frame clock in {row["file"]}')
            anchors = np.arange(0, n, ANCHOR_EVERY)
            z, ch = encode(encoder, d['rgb'], d['depth'], d['valid'], anchors)
            zw, cw = encode(encoder, d['wrgb'], d['wdepth'], d['wvalid'], anchors)
            ctx = np.stack((ch, cw), 1)
            tokens[offset:offset + n] = z.astype(np.float16)
            wrist[offset:offset + n] = zw.astype(np.float16)
            context[ctx_offset:ctx_offset + len(anchors)] = ctx.astype(np.float16)
            if row['split'] == 'train':
                head_m.add(z); wrist_m.add(zw); ctx_m.add(ctx.transpose(0, 2, 1, 3))
            frame_t.append(d['t']); frame_q.append(d['q'])
            frame_labels.append(d['labels']); frame_mask.append(d['mask'])
            c = d['commands']
            commands.append(np.concatenate((c[:, :1], c[:, 2:30]), 1).astype(np.float32))
            ev_t.append(d['ev_t'].astype(np.float32))
            ev_x.append(d['ev_xy'][:, 0].astype(np.uint8)); ev_y.append(d['ev_xy'][:, 1].astype(np.uint8))
            ev_p.append(d['ev_p'].astype(np.int8))
            index.append(dict(file=row['file'], split=row['split'], success=bool(row['success']),
                              role=row['proposal_role'], seed=row['seed'], variant=row['variant'],
                              g=d['g'], frame=offset, frames=n, ctx=ctx_offset, cmd=cmd_offset, cmds=len(c),
                              ev=ev_offset, evs=len(d['ev_t'])))
            offset += n; ctx_offset += len(anchors); cmd_offset += len(c); ev_offset += len(d['ev_t'])
            if i % 50 == 0:
                print(f'{i + 1}/{len(rows)} trajectories, {offset} frames, '
                      f'{time.time() - started:.0f}s', flush=True)
    for m in (tokens, wrist, context):
        m.flush()
    q = np.concatenate(frame_q)
    train_q = np.concatenate([frame_q[i] for i, r in enumerate(index) if r['split'] == 'train'])
    np.savez(args.out / 'frames.npz', t=np.concatenate(frame_t), q=q,
             labels=np.concatenate(frame_labels), mask=np.concatenate(frame_mask))
    np.save(args.out / 'commands.npy', np.concatenate(commands))
    np.savez(args.out / 'events.npz', t=np.concatenate(ev_t), x=np.concatenate(ev_x),
             y=np.concatenate(ev_y), p=np.concatenate(ev_p))
    (tm, ts), (wm, ws), (cm, cs) = head_m.result(), wrist_m.result(), ctx_m.result()
    (args.out / 'index.json').write_text(json.dumps(dict(
        trajectories=index, token_mean=tm, token_std=ts, wrist_mean=wm, wrist_std=ws, ctx_mean=cm, ctx_std=cs,
        q_mean=train_q.mean(0).tolist(), q_std=np.maximum(train_q.std(0), 1e-3).tolist(),
        anchor_every=ANCHOR_EVERY, manifest=str(args.manifest),
        encoder='LeWM OGBench-Cube ViT-tiny, frozen; 168x224 input; 2x2 pooled patch tokens + 4x4 depth '
        'mean/valid per token; context: unpooled patch tokens + 2x2 depth mean/valid per token'), indent=1))
    print('done', offset, 'frames', f'{time.time() - started:.0f}s')


if __name__ == '__main__':
    main()

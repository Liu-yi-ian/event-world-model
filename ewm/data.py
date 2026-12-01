"""Batches from the cache: visual latents, raw events (voxelised on GPU), controls, labels.

Physical time layout of one sample (12 ms frame clock):
  frames f_s-Hh .. f_s   history windows (context = recorded RGB-D latents)
  frames f_s .. f_t      observation windows after the RGB-D anchor f_s (age m = f_t - f_s)
  f_t + k*S, k=1..L      future query endpoints (S frames = one change-level interval)
RGB-D anchors f_s lie on every 8th frame of a trajectory (96 ms, the RGB-D period); the unpooled
context tokens of the anchor (head and wrist) are the visual level's view of the scene.
"""
import json
import numpy as np
import torch
from . import CACHE

FRAME = .012
CMD = .004
ANCHOR_EVERY = 8   # frames between RGB-D anchors (96 ms)
EXPERT_ROLES = ('original_expert_world_only', 'controller_matched_desired_targets')


class Stats:
    """Normalisation statistics and voxelisation only (online use: no trajectory arrays)."""

    def __init__(self, root=CACHE, device='cuda'):
        main = json.loads((root / 'index.json').read_text())
        f = lambda k: torch.tensor(main[k], device=device, dtype=torch.float32)
        self.tok_mean, self.tok_std, self.q_mean, self.q_std = f('token_mean'), f('token_std'), f('q_mean'), f('q_std')
        self.wrist_mean, self.wrist_std = f('wrist_mean'), f('wrist_std')
        self.ctx_mean, self.ctx_std = f('ctx_mean'), f('ctx_std')   # (views, CTX_DIM)
        self.device = device

    def norm_ctx(self, c):
        """(B, views, 192, CTX_DIM) -> (B, views*192, CTX_DIM), each view with its own statistics."""
        c = (torch.as_tensor(c, device=self.device).float() - self.ctx_mean[:, None]) / self.ctx_std[:, None]
        return c.flatten(1, 2)

    def norm_tokens(self, z):
        return (torch.as_tensor(z, device=self.device).float() - self.tok_mean) / self.tok_std

    def norm_wrist(self, z):
        return (torch.as_tensor(z, device=self.device).float() - self.wrist_mean) / self.wrist_std

    def norm_q(self, q):
        return (torch.as_tensor(q, device=self.device).float() - self.q_mean) / self.q_std

    def voxelize(self, ev, start, length, count, b):
        return Cache.voxelize(self, ev, start, length, count, b)


MODEL_DATA_ROLES = ('perturbed_replay', )


class Cache:

    def __init__(self, roots=(CACHE, ), device='cuda'):
        """roots[0] is the main cache (normalisation statistics); further roots (e.g. perturbed
        replays) are appended. Small arrays are concatenated; token memmaps stay per root."""
        roots = [roots] if not isinstance(roots, (list, tuple)) else list(roots)
        main = json.loads((roots[0] / 'index.json').read_text())
        self.traj, self.tokens, self.wrist, self.ctx = [], [], [], []
        arrays = {k: [] for k in ('t', 'q', 'labels', 'mask', 'cmd', 'ev_t', 'ev_x', 'ev_y', 'ev_p')}
        f_off = c_off = e_off = 0
        for src, root in enumerate(roots):
            index = main if src == 0 else json.loads((root / 'index.json').read_text())
            self.tokens.append(np.load(root / 'tokens.npy', mmap_mode='r'))
            self.wrist.append(np.load(root / 'wrist.npy', mmap_mode='r'))
            self.ctx.append(np.load(root / 'ctx.npy', mmap_mode='r'))
            assert index.get('anchor_every', ANCHOR_EVERY) == ANCHOR_EVERY, root
            # replayed wrist views (wrist_replay.py) are used only while the replay matches the recording
            valid = json.loads((root / 'wrist_valid.json').read_text())['episodes'] \
                if (root / 'wrist_valid.json').exists() else {}
            frames = np.load(root / 'frames.npz')
            ev = np.load(root / 'events.npz')
            cmd = np.load(root / 'commands.npy')
            for name, value in (('t', frames['t']), ('q', frames['q']), ('labels', frames['labels']),
                                ('mask', frames['mask']), ('cmd', cmd), ('ev_t', ev['t']), ('ev_x', ev['x']),
                                ('ev_y', ev['y']), ('ev_p', ev['p'])):
                arrays[name].append(value)
            for r in index['trajectories']:
                r = dict(r, src=src, tok=r['frame'], wrist_frames=valid.get(r['file'], r['frames']))
                r['frame'] += f_off; r['cmd'] += c_off; r['ev'] += e_off
                self.traj.append(r)
            f_off += len(frames['t']); c_off += len(cmd); e_off += len(ev['t'])
        cat = {k: np.concatenate(v) for k, v in arrays.items()}
        self.t, self.q, self.labels, self.label_mask, self.cmd = cat['t'], cat['q'], cat['labels'], cat['mask'], cat['cmd']
        self.ev_t, self.ev_x, self.ev_y, self.ev_p = cat['ev_t'], cat['ev_x'], cat['ev_y'], cat['ev_p']
        self.device = device
        f = lambda k: torch.tensor(main[k], device=device, dtype=torch.float32)
        self.tok_mean, self.tok_std = f('token_mean'), f('token_std')
        self.q_mean, self.q_std = f('q_mean'), f('q_std')
        self.wrist_mean, self.wrist_std = f('wrist_mean'), f('wrist_std')
        self.ctx_mean, self.ctx_std = f('ctx_mean'), f('ctx_std')
        for r in self.traj:   # motion onset: the scripted expert idles a fixed ~1.7 s before moving
            arm = list(range(7, 13)) if r['g'] > 0 else list(range(6))
            c = self.cmd[r['cmd']:r['cmd'] + r['cmds'], 1:15][:, arm]
            moved = np.abs(c - c[0]).max(1) > .02
            r['onset'] = float(np.argmax(moved) * CMD) if moved.any() else 0.
        self.split = {s: np.array([i for i, r in enumerate(self.traj) if r['split'] == s])
                      for s in {'train', 'val'} | {r['split'] for r in self.traj}}

    # ---------------------------------------------------------------- helpers
    def norm_tokens(self, z):
        return (torch.as_tensor(z, device=self.device).float() - self.tok_mean) / self.tok_std

    def norm_wrist(self, z):
        return (torch.as_tensor(z, device=self.device).float() - self.wrist_mean) / self.wrist_std

    def norm_q(self, q):
        return (torch.as_tensor(q, device=self.device).float() - self.q_mean) / self.q_std

    norm_ctx = Stats.norm_ctx

    def controls(self, ids, times):
        """Executed (position, velocity) command in force at physical times (B, ...) -> (B, ..., 28)."""
        r = np.floor(times / CMD + 1e-6).astype(np.int64)
        off = np.array([self.traj[i]['cmd'] for i in ids])
        cnt = np.array([self.traj[i]['cmds'] for i in ids])
        shape = (-1, ) + (1, ) * (times.ndim - 1)
        r = np.clip(r, 0, cnt.reshape(shape) - 1) + off.reshape(shape)
        return self.cmd[r, 1:29]

    def interval_controls(self, ids, start, length):
        """4 control samples inside each interval [start, start+length): start (B, K) -> (B, K, 4, 28)."""
        times = start[..., None] + (np.arange(4) + .5) / 4 * length[..., None]
        return self.controls(ids, times)

    def voxelize(self, ev, start, length, count, b):
        """Events -> (B, count, 6, 48, 64) log1p counts; channels = polarity x 3 time bins."""
        t, x, y, p, s = ev
        rel = (t - start[s]) / length
        w = torch.floor(rel)
        keep = (w >= 0) & (w < count)
        w = w.long()
        ch = (p > 0).long() * 3 + ((rel - w) * 3).long().clamp(0, 2)
        flat = (((s * count + w) * 6 + ch) * 48 + (y // 2)) * 64 + (x // 2)
        vox = torch.zeros(b * count * 6 * 48 * 64, device=self.device)
        vox.index_add_(0, flat[keep], torch.ones(int(keep.sum()), device=self.device))
        return torch.log1p(vox).view(b, count, 6, 48, 64)

    # ---------------------------------------------------------------- sampling
    def sample(self, split, b, m, cfg, rng):
        hh, L, S = cfg['history_windows'], cfg['future_steps'], cfg['step_frames']
        pool = self.split[split]
        role_w = {'perturbed_replay': cfg.get('perturbed_weight', 1.)}
        w = np.array([role_w.get(self.traj[i]['role'], 1.) for i in pool])
        # dual-view state: an episode ends where its replayed wrist view stops matching the recording
        n_key = 'wrist_frames' if cfg.get('wrist_state') or cfg.get('wrist_windows') else 'frames'
        ids, ft = [], []
        while len(ids) < b:
            i = int(rng.choice(pool, p=w / w.sum()))
            n = self.traj[i][n_key]
            lo, hi = -(-hh // ANCHOR_EVERY), (n - 1 - S - m) // ANCHOR_EVERY   # anchor f_s on the RGB-D grid
            if hi < lo:
                continue
            ids.append(i)
            ft.append(int(rng.integers(lo, hi + 1)) * ANCHOR_EVERY + m)
        ids, ft = np.array(ids), np.array(ft)
        n = np.array([self.traj[i][n_key] for i in ids])
        base = np.array([self.traj[i]['frame'] for i in ids])
        fs = ft - m
        a_local = (fs - hh)[:, None] + np.arange(hh + m + 1)[None]
        b_local = ft[:, None] + S * (np.arange(L) + 1)[None]
        b_mask = (b_local <= n[:, None] - 1).astype(np.float32)
        b_local = np.minimum(b_local, n[:, None] - 1)
        local = np.concatenate((a_local, b_local), 1)
        rows = local + base[:, None]
        src = np.array([self.traj[i]['src'] for i in ids])
        tok = local + np.array([self.traj[i]['tok'] for i in ids])[:, None]
        z = np.empty(tok.shape + (48, self.tokens[0].shape[-1]), np.float16)
        for s_ in np.unique(src):
            sel = src == s_
            flat = tok[sel].ravel()
            order = np.argsort(flat)
            buf = np.empty((len(flat), 48, z.shape[-1]), np.float16)
            buf[order] = self.tokens[s_][flat[order]]
            z[sel] = buf.reshape(sel.sum(), tok.shape[1], 48, -1)
        z = self.norm_tokens(z).view(b, -1, 48, z.shape[-1])
        if cfg.get('wrist_state'):   # dual-view state: the active-arm wrist latent of every frame
            zw = np.empty(tok.shape + (48, z.shape[-1]), np.float16)
            for s_ in np.unique(src):
                assert self.wrist[s_] is not None, 'wrist_state needs wrist.npy in every cache root'
                sel = src == s_
                flat = tok[sel].ravel()
                order = np.argsort(flat)
                buf = np.empty((len(flat), 48, z.shape[-1]), np.float16)
                buf[order] = self.wrist[s_][flat[order]]
                zw[sel] = buf.reshape(sel.sum(), tok.shape[1], 48, -1)
            z = torch.cat((z, self.norm_wrist(zw).view(b, -1, 48, z.shape[-1])), 2)
        # unpooled head and wrist tokens of the RGB-D anchor f_s (visual-level context)
        ctx = np.empty((b, ) + self.ctx[0].shape[1:], np.float16)
        cidx = fs // ANCHOR_EVERY + np.array([self.traj[i]['ctx'] for i in ids])
        for s_ in np.unique(src):
            sel = np.where(src == s_)[0]
            order = np.argsort(cidx[sel])
            ctx[sel[order]] = self.ctx[s_][cidx[sel][order]]
        ctx = self.norm_ctx(ctx)
        # active-arm wrist latent of the RGB-D anchor frame f_s (zeros where not recorded)
        anchor = fs + np.array([self.traj[i]['tok'] for i in ids])
        wr = np.zeros((b, 48, z.shape[-1]), np.float16)
        has = np.zeros(b, np.float32)
        for s_ in np.unique(src):
            if self.wrist[s_] is None:
                continue
            sel = np.where(src == s_)[0]
            order = np.argsort(anchor[sel])
            wr[sel[order]] = self.wrist[s_][anchor[sel][order]]
            has[sel] = 1.
        wrist = self.norm_wrist(wr) * torch.as_tensor(has, device=self.device)[:, None, None] \
            if self.wrist_mean is not None else torch.zeros(b, 48, z.shape[-1], device=self.device)
        na = hh + m + 1
        dt_f = S * FRAME
        t_start = (fs - hh) * FRAME
        t_now = ft * FRAME
        # Controls: per 12 ms observation window, per change-level interval, nominal q at ends.
        win_start = t_start[:, None] + FRAME * np.arange(hh + m)[None]
        act1 = self.interval_controls(ids, win_start, np.full_like(win_start, FRAME))
        step_start = t_now[:, None] + dt_f * np.arange(L)[None]
        actF = self.interval_controls(ids, step_start, np.full_like(step_start, dt_f))
        qnom = self.controls(ids, t_now[:, None] + dt_f * (np.arange(L) + 1)[None])
        # Proposal targets: executed joint targets at knot times, successful expert trajectories.
        knots = t_now[:, None] + cfg['proposal_dt'] * (np.arange(cfg['proposal_knots']) + 1)[None]
        prop = self.controls(ids, knots)[..., :14]
        expert = np.array([self.traj[i]['success'] and self.traj[i]['role'] in EXPERT_ROLES for i in ids])
        prop_mask = (knots <= (n[:, None] - 1) * FRAME) & expert[:, None]
        # the idle pause before the expert's first motion is a fixed scripted delay, not a decision
        onset = np.array([self.traj[i]['onset'] for i in ids])
        prop_mask &= (t_now >= onset - .1)[:, None]
        # proposal input: current joint positions + small noise (robustness to off-expert states)
        prop_q = self.q[rows[:, hh + m]].copy()
        prop_q[:, :14] += rng.normal(0., cfg.get('proposal_q_noise', 0.), (b, 14))
        # Events covering [t_start, t_now + L*dt_f).
        parts = []
        for j, i in enumerate(ids):
            r = self.traj[i]
            ts = self.ev_t[r['ev']:r['ev'] + r['evs']]
            lo, hi = np.searchsorted(ts, [t_start[j], t_now[j] + L * dt_f])
            sl = slice(r['ev'] + lo, r['ev'] + hi)
            parts.append((self.ev_t[sl], self.ev_x[sl], self.ev_y[sl], self.ev_p[sl], np.full(hi - lo, j)))
        cat = [np.concatenate(x) for x in zip(*parts)]
        dev = self.device
        ev = (torch.as_tensor(cat[0], device=dev), torch.as_tensor(cat[1].astype(np.int64), device=dev),
              torch.as_tensor(cat[2].astype(np.int64), device=dev), torch.as_tensor(cat[3], device=dev),
              torch.as_tensor(cat[4], device=dev))
        vox1 = self.voxelize(ev, torch.as_tensor(t_start, device=dev, dtype=torch.float32), FRAME, hh + m, b)
        vox2 = self.voxelize(ev, torch.as_tensor(t_now, device=dev, dtype=torch.float32), dt_f, L, b)
        g = lambda x: torch.as_tensor(np.ascontiguousarray(x), device=dev, dtype=torch.float32)
        lab = self.labels[rows]
        lmask = self.label_mask[rows] * np.concatenate((np.ones((b, na)), b_mask), 1)[..., None]
        qn = lambda x: (g(x) - self.q_mean) / self.q_std
        value = {}
        if cfg.get('value_discount'):
            # Monte-Carlo task value: discount^(seconds until the episode ends in success), 0 if it fails.
            # A recorded episode ends at the step its success check passes.
            succ = np.array([float(self.traj[i]['success']) for i in ids])
            t_end = np.array([self.t[self.traj[i]['frame'] + self.traj[i]['frames'] - 1] for i in ids])
            ret = succ[:, None] * cfg['value_discount'] ** np.maximum(t_end[:, None] - self.t[rows], 0.)
            value = dict(retA=g(ret[:, :na]), retB=g(ret[:, na:]))
        return dict(**value, ctx=ctx,
            m=m, ids=ids, zA=z[:, :na], zB=z[:, na:], maskB=g(b_mask),
            qA=qn(self.q[rows[:, :na]]), qB=qn(self.q[rows[:, na:]]),
            vox1=vox1, vox2=vox2, act1=qn(act1), actF=qn(actF), qnom=qn(qnom),
            dt1=torch.full((b, ), FRAME, device=dev), dtF=torch.full((b, L), dt_f, device=dev),
            tau=g(dt_f * (np.arange(L) + 1)[None].repeat(b, 0)),
            labA=g(lab[:, :na]), lmA=g(lmask[:, :na]), labB=g(lab[:, na:]), lmB=g(lmask[:, na:]),
            g=g([[self.traj[i]['g']] for i in ids]),
            prop=(g(prop) - self.q_mean[:14]) / self.q_std[:14], prop_mask=g(prop_mask) * g(has)[:, None], prop_q=qn(prop_q), wrist=wrist)

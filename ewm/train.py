"""Joint training of G/U/F/V/S/O (+ proposal) on cached frozen LeWM latents.

Every feature-space loss is reported relative to the trivial "copy" reference with the same
start and target (1.0 = no better than holding the latent). Validation also reruns the model
with events removed and with shuffled actions, so event use and action dependence are measured.
"""
import argparse, json, math, queue, threading, time
from pathlib import Path
import numpy as np
import torch
import torch.nn.functional as TF
from . import RESEARCH, LEWM_WEIGHTS
from .data import Cache
from .model import EventWorldModel, N

CONFIG = dict(
    width=192, change_dim=128, fast_depth=4, visual_depth=6, history_items=16, proposal_knots=8,
    history_windows=8, obs_ages=[0, 2, 4, 8, 12, 16], future_steps=16, step_frames=8,
    query_steps=[0, 1, 3, 7, 15], proposal_dt=.192, rgbd_lag=.024,
    batch=128, lr=3e-4, weight_decay=1e-3, warmup=500, steps=20000, clip=1.0,
    eval_every=1000, v_init='lewm', wrist_state=True, perturbed_weight=3., proposal_q_noise=.03,
    value_discount=.9,   # per second: task value = 0.9^(seconds to success), 0 on failure
    weights=dict(obs=1., obs_long=1., roll=1., fast=1., fine=1., effect=.5, score=1., refresh=.1,
                 proposal=.5, value=1.))


def dist(a, b):
    """Squared feature error averaged over channels and over the tokens of each view
    -> (leading..., views). One view (head 6x8) or two (wrist_state: [head ; wrist])."""
    d = (a.float() - b.float()).square().mean(-1)
    return d.unflatten(-1, (d.shape[-1] // N, N)).mean(-1)


def mmean(x, m):
    return (x * m).sum() / m.sum().clamp_min(1)


def rel(err, ref, mask=None):
    """Error relative to the copy reference (detached), masked mean over samples; per view, each
    against its own copy reference, then averaged over views. The wrist camera moves with the arm:
    its tokens change several times more than the head view's, so a reference pooled
    over both views would leave the head view (where the events are) ~10% of the dynamics loss."""
    if mask is None:
        mask = torch.ones_like(err[..., 0])
    return torch.stack([mmean(err[..., v], mask) / mmean(ref[..., v].detach(), mask).clamp_min(1e-8)
                        for v in range(err.shape[-1])]).mean()


def score_loss(logits, labels, mask):
    p = torch.sigmoid(logits.float())
    prog = mmean((p[..., 0] - labels[..., 0]).square(), mask[..., 0])
    bce = TF.binary_cross_entropy_with_logits(logits[..., 1:].float(), labels[..., 1:], reduction='none')
    return prog + mmean(bce, mask[..., 1:])


def forward(model, b, cfg, zero_events=False, shuffle_actions=False, extra=False):
    hh, L, Q = cfg['history_windows'], cfg['future_steps'], cfg['query_steps']
    m = b['m']
    zA, zB, maskB = b['zA'], b['zB'], b['maskB']
    vox1, vox2 = b['vox1'], b['vox2']
    if zero_events:
        vox1, vox2 = torch.zeros_like(vox1), torch.zeros_like(vox2)
    actF, qnom = b['actF'], b['qnom']
    if shuffle_actions:
        perm = torch.roll(torch.arange(len(zA), device=zA.device), 1)
        actF, qnom = actF[perm], qnom[perm]
    B, nW = len(zA), hh + m
    out, logs = {}, {}
    dt1 = b['dt1']
    # (1) one-step observed update from the recorded latent (all windows, teacher forced)
    z_prev = zA[:, :-1].flatten(0, 1)
    c_tf = model.G(vox1.flatten(0, 1), z_prev, b['qA'][:, :-1].flatten(0, 1), b['act1'].flatten(0, 1),
                   dt1.repeat_interleave(nW))
    z_one = model.U(z_prev, c_tf, dt1.repeat_interleave(nW))
    out['obs'] = rel(dist(z_one, zA[:, 1:].flatten(0, 1)), dist(z_prev, zA[:, 1:].flatten(0, 1)))
    c_tf = c_tf.view(B, nW, *c_tf.shape[1:])
    hist = model.empty_history(zA[:, 0])
    for w in range(hh):
        hist = hist.push(c_tf[:, w], dt1, predicted=False)
    # (2) observation path from the RGB-D anchor: events advance the estimate with its own context
    z = zA[:, hh]
    roll, roll_ref, refresh = [], [], []
    for k in range(m):
        w = hh + k
        z, c = model.observe(z, vox1[:, w], b['qA'][:, w], b['act1'][:, w], dt1)
        hist = hist.push(c, dt1, predicted=False)
        err = dist(z, zA[:, w + 1])
        roll.append(err)
        roll_ref.append(dist(zA[:, hh], zA[:, w + 1]))
        lag = torch.full_like(dt1, cfg['rgbd_lag'])
        o = model.O(z.detach(), hist.detach(), b['qA'][:, w + 1], dt1 * (k + 1) + lag, lag)
        refresh.append((torch.log1p(o * 100) - torch.log1p(err.mean(-1).detach() * 100)).square().mean())   # all tokens
    zero = zA.sum() * 0
    out['roll'] = rel(torch.stack(roll), torch.stack(roll_ref)) if m else zero
    out['refresh'] = torch.stack(refresh).mean() if m else zero
    # (3) change level + shared U from the current estimate, recorded (or shuffled) controls
    coarse, chat = model.rollout(z, hist, b['qA'][:, -1], actF, qnom, b['dtF'])
    err_f = dist(coarse, zB)                                   # (B, L)
    copy_now = dist(zA[:, -1:].expand_as(zB), zB)              # copy of the true current latent
    out['fast'] = torch.stack([rel(err_f[:, k], copy_now[:, k], maskB[:, k]) for k in range(L)]).mean()
    # (4) observed changes over the same intervals (true starting context): long-window U target
    zstart = torch.cat((zA[:, -1:], zB[:, :-1]), 1)
    mstart = torch.cat((torch.ones_like(maskB[:, :1]), maskB[:, :-1]), 1) * maskB
    qstart = torch.cat((b['qA'][:, -1:], b['qB'][:, :-1]), 1)
    dtF = b['dtF'].flatten()
    c_obs = model.G(vox2.flatten(0, 1), zstart.flatten(0, 1), qstart.flatten(0, 1),
                    b['actF'].flatten(0, 1), dtF)
    z_obs = model.U(zstart.flatten(0, 1), c_obs, dtF)
    step_ref = dist(zstart, zB)
    out['obs_long'] = rel(dist(z_obs, zB.flatten(0, 1)).view(B, L, -1), step_ref, mstart)
    # Effect consistency: predicted and observed change, same start, same interval (sg on observed).
    z_pred = model.U(zstart.detach().flatten(0, 1), chat.flatten(0, 1), dtF)
    out['effect'] = rel(dist(z_pred, z_obs.detach()).view(B, L, -1), step_ref, mstart)
    # (5) visual level at the common query times; F's forecast is its fixed reference
    r = model.V(b['ctx'], hist.detach(), coarse[:, Q].detach(), chat[:, Q].detach(), qnom[:, Q],
                actF[:, Q], b['tau'][:, Q])
    fine = coarse[:, Q].detach() + r
    err_v = dist(fine, zB[:, Q])
    out['fine'] = torch.stack([rel(err_v[:, i], copy_now[:, k], maskB[:, k]) for i, k in enumerate(Q)]).mean()
    # (6) shared task readout on recorded latents and on both prediction levels
    g = b['g']
    s_true = model.S(torch.cat((zA, zB), 1).flatten(0, 1), torch.cat((b['qA'], b['qB']), 1).flatten(0, 1),
                     g.repeat_interleave(zA.shape[1] + L, 0))
    lab = torch.cat((b['labA'], b['labB']), 1).flatten(0, 1)
    lm = torch.cat((b['lmA'], b['lmB']), 1).flatten(0, 1)
    gq = g.repeat_interleave(len(Q), 0)
    s_coarse = model.S(coarse[:, Q].detach().flatten(0, 1), qnom[:, Q].flatten(0, 1), gq)
    s_fine = model.S(fine.detach().flatten(0, 1), qnom[:, Q].flatten(0, 1), gq)
    labQ, lmQ = b['labB'][:, Q].flatten(0, 1), b['lmB'][:, Q].flatten(0, 1)
    out['score'] = (score_loss(s_true, lab, lm) + score_loss(s_coarse, labQ, lmQ) +
                    score_loss(s_fine, labQ, lmQ)) / 3
    # (6b) task value: the same readout inputs as S (recorded latents and both prediction levels)
    if hasattr(model, 'value'):
        v_true = model.value(torch.cat((zA, zB), 1).flatten(0, 1), torch.cat((b['qA'], b['qB']), 1).flatten(0, 1),
                             g.repeat_interleave(zA.shape[1] + L, 0))[:, 0]
        v_coarse = model.value(coarse[:, Q].detach().flatten(0, 1), qnom[:, Q].flatten(0, 1), gq)[:, 0]
        v_fine = model.value(fine.detach().flatten(0, 1), qnom[:, Q].flatten(0, 1), gq)[:, 0]
        ret = torch.cat((b['retA'], b['retB']), 1).flatten(0, 1)
        vm = torch.cat((torch.ones_like(b['retA']), maskB), 1).flatten(0, 1)
        retQ, vmQ = b['retB'][:, Q].flatten(0, 1), maskB[:, Q].flatten(0, 1)
        vloss = lambda lg, y, mk: mmean(TF.binary_cross_entropy_with_logits(lg.float(), y, reduction='none'), mk)
        out['value'] = (vloss(v_true, ret, vm) + vloss(v_coarse, retQ, vmQ) + vloss(v_fine, retQ, vmQ)) / 3
        if extra:
            logs['value'] = {k: (torch.sigmoid(x.float()).detach(), y, mk) for k, (x, y, mk) in
                             dict(true=(v_true, ret, vm), coarse=(v_coarse, retQ, vmQ), fine=(v_fine, retQ, vmQ)).items()}
    # (7) proposal (candidate generator only)
    prop = model.P(z.detach(), b['prop_q'], g, None if cfg.get('wrist_state') else b['wrist'])
    out['proposal'] = mmean((prop - b['prop']).square().mean(-1), b['prop_mask'])
    out['total'] = sum(cfg['weights'][k] * out[k] for k in cfg['weights'] if k in out)
    if extra:
        logs['copy_now_abs'] = [float(mmean(copy_now[:, k].mean(-1), maskB[:, k])) for k in Q]
        logs['fast_abs'] = [float(mmean(err_f[:, k].mean(-1), maskB[:, k])) for k in Q]
        logs['fine_abs'] = [float(mmean(err_v[:, i].mean(-1), maskB[:, k])) for i, k in enumerate(Q)]
        logs['fast_rel_q'] = [float(rel(err_f[:, k], copy_now[:, k], maskB[:, k])) for k in Q]
        logs['fine_rel_q'] = [float(rel(err_v[:, i], copy_now[:, k], maskB[:, k])) for i, k in enumerate(Q)]
        if cfg.get('wrist_state'):   # per view (head = comparable with the head-only model)
            for v, name in enumerate(('head', 'wrist')):
                sv = slice(v, v + 1)
                logs[f'fast_rel_q_{name}'] = [float(rel(err_f[:, k, sv], copy_now[:, k, sv], maskB[:, k])) for k in Q]
                logs[f'fine_rel_q_{name}'] = [float(rel(err_v[:, i, sv], copy_now[:, k, sv], maskB[:, k]))
                                              for i, k in enumerate(Q)]
                logs[f'obs_{name}'] = float(rel(dist(z_one, zA[:, 1:].flatten(0, 1))[:, sv],
                                                dist(z_prev, zA[:, 1:].flatten(0, 1))[:, sv]))
        logs['state_rel'] = float(rel(dist(z, zA[:, -1]), dist(zA[:, hh], zA[:, -1]))) if m else 0.
        # moving tokens: top-5 of 48 by true change from now to the query time
        mov = (zB - zA[:, -1:]).float().square().mean(-1)
        top = mov.topk(5, -1).indices
        gat = lambda x: x.float().square().mean(-1).gather(-1, top).mean(-1)
        logs['dyn_copy'] = [float(mmean(gat(zA[:, -1:].expand_as(zB) - zB)[:, k], maskB[:, k])) for k in Q]
        logs['dyn_fast'] = [float(mmean(gat(coarse - zB)[:, k], maskB[:, k])) for k in Q]
        topQ = top[:, Q]
        dyn_fine = (fine - zB[:, Q]).float().square().mean(-1).gather(-1, topQ).mean(-1)
        logs['dyn_fine'] = [float(mmean(dyn_fine[:, i], maskB[:, k])) for i, k in enumerate(Q)]
        logs['s_true'] = (torch.sigmoid(s_true).detach(), lab, lm)
        logs['s_fine'] = (torch.sigmoid(s_fine).detach(), labQ, lmQ)
    return out, logs


def forward_proposal(model, b, cfg):
    """Proposal only: event-updated estimate from the RGB-D anchor (no gradient), then P."""
    hh, m = cfg['history_windows'], b['m']
    with torch.no_grad():
        z = b['zA'][:, hh]
        for k in range(m):
            z, _ = model.observe(z, b['vox1'][:, hh + k], b['qA'][:, hh + k], b['act1'][:, hh + k], b['dt1'])
    prop = model.P(z.detach(), b['prop_q'], b['g'], None if cfg.get('wrist_state') else b['wrist'])
    loss = mmean((prop - b['prop']).square().mean(-1), b['prop_mask'])
    return dict(proposal=loss, total=loss)


def load_init(model, path):
    """Load matching weights; parameters whose shape differs stay freshly initialised."""
    state = torch.load(path, map_location='cuda', weights_only=False)['model']
    own = model.state_dict()
    keep = {k: v for k, v in state.items() if k in own and own[k].shape == v.shape}
    skipped = sorted(set(own) - set(keep))
    model.load_state_dict(keep, strict=False)
    print('init from', path, '| fresh:', sorted({k.split('.')[0] + '.' + k.split('.')[1] for k in skipped}), flush=True)


def auc(p, y, m):
    p, y, m = p.float().cpu().numpy(), y.float().cpu().numpy(), m.float().cpu().numpy() > 0
    pos, neg = p[m & (y > .5)], p[m & (y <= .5)]
    if not len(pos) or not len(neg):
        return float('nan')
    neg = np.sort(neg)
    return float(np.searchsorted(neg, pos, side='left').mean() / len(neg))


@torch.no_grad()
def validate(model, cache, cfg, batches=3):
    model.eval()
    report = {}
    runs = [('', 'val', m) for m in (0, 8, 16)]
    for prefix, split, m in runs:
        rng = np.random.default_rng(1000 + m)
        rows = []
        for _ in range(batches):
            b = cache.sample(split, cfg['batch'], m, cfg, rng)
            with torch.autocast('cuda', dtype=torch.bfloat16):
                full, logs = forward(model, b, cfg, extra=True)
                noev, nlogs = forward(model, b, cfg, zero_events=True, extra=bool(cfg.get('wrist_state')))
                shuf, _ = forward(model, b, cfg, shuffle_actions=True)
            row = {k: float(v) for k, v in full.items()}
            row.update({f'noevent_{k}': float(noev[k]) for k in ('obs', 'obs_long', 'roll', 'fast')})
            row.update({f'noevent_{k}': nlogs[k] for k in ('obs_head', 'obs_wrist') if k in nlogs})
            row['shuffled_actions_fast'] = float(shuf['fast'])
            for k, v in logs.items():
                if k == 'value':
                    row.update(value_metrics(v))
                elif k.startswith('s_'):
                    p, y, mk = v
                    row[f'{k}_auc_contact'] = auc(p[:, 1], y[:, 1], mk[:, 1])
                    row[f'{k}_auc_lift'] = auc(p[:, 2], y[:, 2], mk[:, 2])
                else:
                    row[k] = v
            rows.append(row)
        report[f'{prefix}age{m}'] = {k: (np.nanmean([r[k] for r in rows], 0).tolist()) for k in rows[0]}
    model.train()
    return report


def value_metrics(v):
    """Task value: error against the Monte-Carlo target and AUC for 'the episode ends in success'."""
    out = {}
    for name, (p, y, mk) in v.items():
        out[f'value_{name}_mse'] = float(mmean((p - y).square(), mk))
        out[f'value_{name}_auc'] = auc(p, (y > 0).float(), mk)
    return out


@torch.no_grad()
def validate_value(model, cache, cfg, batches=3):
    model.eval()
    report = {}
    for split in ['val']:
        for m in (0, 8):
            rng, rows = np.random.default_rng(2000 + m), []
            for _ in range(batches):
                with torch.autocast('cuda', dtype=torch.bfloat16):
                    out, logs = forward(model, cache.sample(split, cfg['batch'], m, cfg, rng), cfg, extra=True)
                rows.append(dict(value=float(out['value']), **value_metrics(logs['value'])))
            report[f'{split}_age{m}'] = {k: float(np.nanmean([r[k] for r in rows])) for k in rows[0]}
    model.train()
    return report


def prefetch(cache, cfg, rng, steps, depth=3):
    """Training batches from a background thread: disk reads overlap GPU compute. Only this thread
    draws from rng, in the same order as sequential sampling, so the batch sequence is unchanged."""
    q = queue.Queue(depth)

    def work():
        try:
            for _ in range(steps):
                q.put(cache.sample('train', cfg['batch'], int(rng.choice(cfg['obs_ages'])), cfg, rng))
        except BaseException as e:   # surface sampling errors in the training loop
            q.put(e)

    threading.Thread(target=work, daemon=True).start()
    for _ in range(steps):
        b = q.get()
        if isinstance(b, BaseException):
            raise b
        yield b


def lr_at(step, cfg):
    if step < cfg['warmup']:
        return cfg['lr'] * step / cfg['warmup']
    p = (step - cfg['warmup']) / max(1, cfg['steps'] - cfg['warmup'])
    return cfg['lr'] * .5 * (1 + math.cos(math.pi * min(p, 1.)))


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--out', type=Path, default=RESEARCH / 'results/ewm/run1')
    parser.add_argument('--steps', type=int)
    parser.add_argument('--seed', type=int, default=0)
    parser.add_argument('--init', type=Path, help='continue from this checkpoint (weights only)')
    parser.add_argument('--extra-cache', type=Path, nargs='*', default=[],
                        help='additional cache roots, e.g. perturbed replays (train split)')
    parser.add_argument('--lr', type=float)
    parser.add_argument('--warmup', type=int)
    parser.add_argument('--only', choices=['proposal', 'value'], help='train only this module (others frozen, '
                        'from --init); value: the task-value readout on a trained world model')
    args = parser.parse_args(argv)
    cfg = dict(CONFIG)
    if args.only == 'value':   # the world model's own configuration; only the value readout is new
        init_cfg = torch.load(args.init, map_location='cpu', weights_only=False)['cfg']
        cfg = {**CONFIG, **init_cfg, 'weights': {**CONFIG['weights'], **init_cfg['weights']},
               'value_discount': CONFIG['value_discount']}
    if args.steps:
        cfg['steps'] = args.steps
    if args.lr:
        cfg['lr'] = args.lr
    if args.warmup is not None:
        cfg['warmup'] = args.warmup
    args.out.mkdir(parents=True, exist_ok=True)
    torch.manual_seed(args.seed)
    rng = np.random.default_rng(args.seed)
    from . import CACHE
    cache = Cache([CACHE] + list(args.extra_cache))
    model = EventWorldModel(cfg).cuda()
    if args.init:
        load_init(model, args.init)
    elif cfg['v_init'] == 'lewm':
        model.V.load_lewm_predictor(LEWM_WEIGHTS)
    trained = {'proposal': model.P, 'value': getattr(model, 'value', None)}.get(args.only, model)
    params = trained.parameters()
    if args.only:
        model.requires_grad_(False); trained.requires_grad_(True)
    opt = torch.optim.AdamW(params, lr=cfg['lr'], weight_decay=cfg['weight_decay'])
    (args.out / 'config.json').write_text(json.dumps(cfg, indent=1))
    log = (args.out / 'train.jsonl').open('a')
    started, t_data = time.time(), 0.
    print(f'parameters {sum(p.numel() for p in model.parameters()) / 1e6:.1f}M', flush=True)
    batches = prefetch(cache, cfg, rng, cfg['steps'])
    for step in range(1, cfg['steps'] + 1):
        t0 = time.time()
        b = next(batches)
        t_data += time.time() - t0   # time spent waiting for data
        for group in opt.param_groups:
            group['lr'] = lr_at(step, cfg)
        with torch.autocast('cuda', dtype=torch.bfloat16):
            if args.only == 'proposal':
                out = forward_proposal(model, b, cfg)
            elif args.only == 'value':
                out = forward(model, b, cfg)[0]
                out['total'] = out['value']
            else:
                out = forward(model, b, cfg)[0]
        opt.zero_grad(set_to_none=True)
        out['total'].backward()
        gn = torch.nn.utils.clip_grad_norm_(model.parameters(), cfg['clip'])
        opt.step()
        if step % 50 == 0 or step == 1:
            row = dict(step=step, lr=lr_at(step, cfg), grad=float(gn), sec=time.time() - started,
                       data_sec=t_data, **{k: float(v) for k, v in out.items()})
            log.write(json.dumps(row) + '\n'); log.flush()
            print(' '.join(f'{k}={v:.4g}' if isinstance(v, float) else f'{k}={v}' for k, v in row.items()),
                  flush=True)
        if (step % cfg['eval_every'] == 0 or step == cfg['steps']) and args.only == 'value':
            report = validate_value(model, cache, cfg)
            log.write(json.dumps(dict(step=step, validation=report)) + '\n'); log.flush()
            print('VAL', step, json.dumps({a: {k: round(v, 4) for k, v in r.items()} for a, r in report.items()}), flush=True)
            torch.save(dict(model=model.state_dict(), cfg=cfg, step=step), args.out / 'last.pt')
        elif (step % cfg['eval_every'] == 0 or step == cfg['steps']) and args.only:
            model.eval()
            with torch.no_grad(), torch.autocast('cuda', dtype=torch.bfloat16):
                vr = np.random.default_rng(7)
                val = float(np.mean([float(forward_proposal(model, cache.sample('val', cfg['batch'], int(a), cfg, vr),
                                                            cfg)['proposal']) for a in (0, 8, 16) for _ in range(2)]))
            model.train()
            log.write(json.dumps(dict(step=step, validation=dict(proposal=val))) + '\n'); log.flush()
            print('VAL', step, 'proposal', round(val, 4), flush=True)
            torch.save(dict(model=model.state_dict(), cfg=cfg, step=step), args.out / 'last.pt')
        elif step % cfg['eval_every'] == 0 or step == cfg['steps']:
            report = validate(model, cache, cfg)
            log.write(json.dumps(dict(step=step, validation=report)) + '\n'); log.flush()
            print('VAL', step, json.dumps({a: {k: report[a][k] for k in (
                'obs', 'noevent_obs', 'roll', 'noevent_roll', 'fast', 'noevent_fast',
                'shuffled_actions_fast', 'fine', 'obs_long', 'noevent_obs_long', 'effect')}
                for a in report}), flush=True)
            torch.save(dict(model=model.state_dict(), cfg=cfg, step=step), args.out / 'last.pt')


if __name__ == '__main__':
    main()

"""Online system: event-updated snapshot, F/V receding-horizon planning,
selective visual-level calls and RGB-D requests.

Clock (seconds, physics time): events of the 12 ms window [w, w+12ms) are usable at
w + 12ms + EVENT_LAG; an RGB-D frame captured at s is usable at s + RGBD_LAG. When a newer RGB-D
becomes usable, the estimate is corrected at s and the buffered windows after s are replayed with
the corrected context. The snapshot time t is the end of the newest processed window. Candidates
share the commands already sent before the replanning time T and differ afterwards; all
candidates and both levels are evaluated at the same absolute query times t + tau.

Planner. A candidate is a timed action sequence: active-arm joint targets and gripper command at
K knots t + 0.192 k (k = 1..K, horizon 1.536 s). The candidates are controlled perturbations of the
path proposed by P, from the same family as the perturbation training data (ewm/collect.py):
  theta = (rate, gripper switch time, 6 arm offsets), ranges as in the training data;
  rate:    the path is followed faster or slower;
  offsets: active-arm joint offsets, ramped in over 0.384 s;
  switch:  from this time on the gripper takes the opposite of P's command (close earlier or
           later, release); past the horizon = P's gripper command unchanged.
The planner searches theta with CEM (theta = P unchanged is always a candidate); the continuation
of the current plan (m0) is always a candidate too, so a decision persists until a better one is
found. Every candidate is scored with
  J = sum_l w_l value(z_l, q_l, g) - lambda_a C_a,
w_l = the time share of query point l in the horizon (time average of the task value along the
predicted trajectory), C_a = amplitude and smoothness of the active-arm motion. F scores all
candidates; when V is called it rescores the shortlist (top F candidates and m0) under the same J.
"""
import time
from collections import defaultdict
from dataclasses import dataclass
from typing import Optional
import numpy as np
import torch
from .encoder import FrozenLeWMEncoder
from .model import History

FRAME, CMD = .012, .004
EVENT_LAG, RGBD_LAG = .004, .024


RATE_RANGE, OFFSET_MAX = (.6, 1.6), .12   # perturbation ranges covered by the training data


def key(t):
    return int(round(t / CMD))


@dataclass
class PlanConfig:
    mode: str = 'plan'              # 'plan': world-model planning | 'proposal': execute P unchanged (reference)
    samples: int = 64               # the planner's own samples per CEM iteration (m0 and P come on top)
    iterations: int = 3
    elites: int = 8
    shortlist: int = 8              # F candidates rescored by V (m0 is always added)
    sigma_rate: float = .15
    sigma_switch: float = .768      # s, initial std of the gripper switch time (initial mean = horizon end)
    sigma_offset: float = .03       # rad, active-arm joint offsets
    action_cost: float = 2.         # lambda_a: weight of the action cost C_a in J
    vmax: float = 3.0               # rad/s, hard limit for arm joints (the expert reaches ~2 rad/s)
    replan: float = .096
    commit_lead: float = 0.         # candidates share the previous plan on [T, T+lead) (continuous protocol)
    visual: str = 'adaptive'        # 'always' | 'never' | 'adaptive' (on demand) | 'periodic'
    visual_period: float = .384     # s, V call period of 'periodic'
    eps_threshold: float = 1.       # forecast error of the present relative to "nothing changed": above 1 the F forecast is no better than copying
    adv_threshold: Optional[float] = None   # F advantage of the best candidate over m0, in J units (= F's scoring error, ewm.calibrate)
    interact_threshold: float = .5  # predicted contact probability within the horizon: contact more likely than not
    gap_threshold: Optional[float] = None   # top-2 J gap under predicted interaction, in J units (= F's scoring error, ewm.calibrate)
    max_review: float = .768
    rgbd: str = 'periodic'          # 'periodic' | 'adaptive'
    rgbd_period: float = .096
    refresh_threshold: float = .1
    rgbd_max_age: float = .384


@dataclass
class Snapshot:
    t: float
    z: torch.Tensor
    hist: History
    q: torch.Tensor
    anchor: float
    wrist: torch.Tensor
    ctx: torch.Tensor     # unpooled head + wrist tokens of the latest RGB-D (visual-level context)


class Agent:

    def __init__(self, model, cache, cfg, g, limits, plan=PlanConfig(), device='cuda'):
        self.model, self.cache, self.cfg, self.p, self.dev = model.eval(), cache, cfg, plan, device
        if plan.mode == 'plan' and plan.visual == 'adaptive' and None in (plan.adv_threshold, plan.gap_threshold):
            raise ValueError('adaptive V calls need adv_threshold and gap_threshold (J units, calibrated on val)')
        self.encoder = FrozenLeWMEncoder().to(device)
        self.g = torch.tensor([[g]], device=device)
        self.arm = list(range(7, 14)) if g > 0 else list(range(0, 7))
        self.joints, self.grip = self.arm[:6], self.arm[6]
        self.inactive = [j for j in range(14) if j not in self.arm]
        self.limits = limits
        self.knot_t = cfg['proposal_dt'] * (np.arange(cfg['proposal_knots']) + 1)    # relative to the snapshot
        tau = cfg['step_frames'] * FRAME * (np.asarray(cfg['query_steps']) + 1)
        self.w_query = torch.tensor(np.diff(np.r_[0., tau]) / tau[-1], device=device, dtype=torch.float32)
        self.frames, self.q, self.cmd = {}, {}, {}
        self.events = defaultdict(list)          # window index -> event arrays
        self.captures = []                       # RGB-D capture times
        self.wrists = {}                         # capture time key -> wrist RGB-D frame
        self.wrist_z, self.ctx = None, None
        self.anchor, self.z, self.t, self.changes = None, None, None, []
        self.plan_fn, self.cached, self.last_review = None, None, -1.
        self.trigger, self.trigger_values = None, None
        self.log = []
        self.stats = dict(windows=0, F_candidates=0, V_candidates=0, V_calls=0, plans=0, rgbd=0,
                          sec=defaultdict(float))

    # ---------------------------------------------------------------- recording
    def record_command(self, t, u):
        self.cmd[key(t)] = np.asarray(u, np.float32)

    def record_frame(self, frame, q):
        t = frame['t']
        ev = frame['events']
        if len(ev):
            w = np.floor(ev[:, 2] / FRAME + 1e-9).astype(int)
            for i in np.unique(w):
                self.events[int(i)].append(ev[w == i])
        if key(t) % 3 == 0:
            self.frames[key(t)] = frame
            self.q[key(t)] = q

    def request_rgbd(self, t, wrist):
        """RGB-D acquisition at t: head frame (already recorded) and the active-arm wrist frame."""
        self.captures.append(t)
        self.wrists[key(t)] = wrist
        self.stats['rgbd'] += 1

    def command_at(self, t):
        k = key(t)
        while k not in self.cmd and k > 0:
            k -= 1
        return self.cmd[k]

    # ---------------------------------------------------------------- observation
    def _timed(self, name, fn, *args):
        torch.cuda.synchronize()
        t0 = time.perf_counter()
        out = fn(*args)
        torch.cuda.synchronize()
        self.stats['sec'][name] += time.perf_counter() - t0
        return out

    def _encode(self, t):
        """Head and wrist RGB-D of the capture at t -> pooled latents (state) and unpooled context."""
        out = []
        for f in (self.frames[key(t)], self.wrists[key(t)]):
            out.append(self.encoder(torch.as_tensor(f['rgb'][None], device=self.dev),
                                    torch.as_tensor(f['depth'][None], device=self.dev),
                                    torch.as_tensor(f['valid'][None], device=self.dev), context=True))
        (zh, ch), (zw, cw) = out
        return self.cache.norm_tokens(zh), self.cache.norm_wrist(zw), self.cache.norm_ctx(torch.stack((ch, cw), 1))

    def _window(self, w0):
        i = int(round(w0 / FRAME))
        ev = np.concatenate(self.events[i]) if self.events[i] else np.empty((0, 4))
        tt = lambda x, d: torch.as_tensor(x, device=self.dev, dtype=d)
        vox = self.cache.voxelize((tt(ev[:, 2], torch.float32), tt(ev[:, 0], torch.long), tt(ev[:, 1], torch.long),
                                   tt(ev[:, 3], torch.int8), torch.zeros(len(ev), dtype=torch.long, device=self.dev)),
                                  torch.tensor([w0], device=self.dev, dtype=torch.float32), FRAME, 1, 1)[:, 0]
        acts = np.stack([self.command_at(w0 + (j + .5) / 4 * FRAME) for j in range(4)])
        return vox, self.cache.norm_q(self.q[key(w0)][None]), self.cache.norm_q(acts[None])

    def advance(self, now):
        """Process every usable event window; correct and replay when a newer RGB-D is usable."""
        usable = [s for s in self.captures if s + RGBD_LAG <= now + 1e-9]
        newest = max(usable)
        target = max(np.floor((now - EVENT_LAG) / FRAME + 1e-9) * FRAME, newest)
        m, dt = self.model, torch.tensor([FRAME], device=self.dev)
        with torch.no_grad(), torch.autocast('cuda', dtype=torch.bfloat16):
            if self.anchor is None or newest > self.anchor + 1e-9:
                self.anchor = newest
                self.z, self.wrist_z, self.ctx = self._timed('E', self._encode, newest)
                self.z, self.wrist_z = self.z.to(torch.bfloat16), self.wrist_z.float()
                if self.cfg.get('wrist_state'):   # dual-view state: [head ; active-arm wrist]
                    self.z = torch.cat((self.z, self.wrist_z.to(torch.bfloat16)), 1)
                self.t = newest
                self.changes = [c for c in self.changes if c[0] < newest - 1e-9]
            while self.t + FRAME <= target + 1e-9:
                vox, q, a = self._window(self.t)
                c = self._timed('G', m.G, vox, self.z, q, a, dt)
                self.z = self._timed('U', m.U, self.z, c, dt)
                self.changes.append((self.t, c))
                self.t = round(self.t + FRAME, 6)
                self.stats['windows'] += 1
        keep = self.changes[-self.cfg['history_items']:]
        M = self.cfg['history_items']
        tokens = torch.zeros(1, M, self.z.shape[1], self.cfg['change_dim'], device=self.dev)
        age, dur, src, mask = (torch.zeros(1, M, device=self.dev) for _ in range(4))
        for j, (w0, c) in enumerate(keep):
            i = M - len(keep) + j
            tokens[0, i], age[0, i], dur[0, i], mask[0, i] = c[0].float(), self.t - (w0 + FRAME), FRAME, 1.
        hist = History(tokens, age, dur, src, mask)
        return Snapshot(self.t, self.z.float(), hist, self.cache.norm_q(self.q[key(self.t)][None]), self.anchor,
                        self.wrist_z, self.ctx)

    # ---------------------------------------------------------------- candidates
    def _controls(self, snap, now, knots):
        """Candidate knot targets (M,K,14) at snapshot+0.192j -> 4 ms piecewise-linear commands,
        rate- and joint-limited from the command at the replanning time `now`."""
        M, K = knots.shape[:2]
        L, S = self.cfg['future_steps'], self.cfg['step_frames'] * FRAME
        times = snap.t + self.knot_t
        commit = now + self.p.commit_lead
        old = self.plan_fn
        prior = (lambda x: old[0](x)[old[1], 0]) if (old is not None and self.p.commit_lead > 0) else \
            (lambda x: self.command_at(now))
        start = prior(commit)[:14]
        keep = times > commit + 1e-6
        full = knots.copy()           # knots before the commit time are superseded by the prior plan
        knots = knots[:, keep].copy()
        times = times[keep]
        K = len(times)
        prev, prev_t = np.broadcast_to(start, (M, 14)).copy(), commit
        for j in range(K):
            span = max(times[j] - prev_t, 1e-3)
            step = np.clip(knots[:, j] - prev, -self.p.vmax * span, self.p.vmax * span)
            step[:, [6, 13]] = knots[:, j, [6, 13]] - prev[:, [6, 13]]
            knots[:, j] = np.clip(prev + step, self.limits[:, 0], self.limits[:, 1])
            prev, prev_t = knots[:, j], times[j]
        kt = np.r_[commit, times]
        kp = np.concatenate((np.broadcast_to(start, (M, 1, 14)), knots), 1)

        def command(tq):
            tq = np.atleast_1d(np.asarray(tq, float))
            idx = np.clip(np.searchsorted(kt, tq, side='right') - 1, 0, K - 1)
            w = np.clip((tq - kt[idx]) / (kt[idx + 1] - kt[idx]), 0, 1)
            pos = kp[:, idx] + w[None, :, None] * (kp[:, idx + 1] - kp[:, idx])
            vel = (kp[:, idx + 1] - kp[:, idx]) / (kt[idx + 1] - kt[idx])[None, :, None]
            vel = np.where((tq <= kt[-1])[None, :, None], vel, 0.)
            return np.concatenate((pos, vel), -1)   # (M, T, 28)

        def actual(tq):  # sent before `now`; committed previous plan on [now, commit); candidate after
            out = command(tq)
            for i, x in enumerate(np.atleast_1d(tq)):
                if x < now - 1e-9:
                    out[:, i] = self.command_at(x)
                elif x < commit - 1e-9:
                    out[:, i] = prior(x)
            return out

        def executed(tq):  # what the controller will actually send from `now` on
            tq = np.atleast_1d(np.asarray(tq, float))
            out = command(tq)
            for i, x in enumerate(tq):
                if x < commit - 1e-9:
                    out[:, i] = prior(x)
            return out

        sample_t = snap.t + S * np.arange(L)[:, None] + (np.arange(4) + .5) / 4 * S
        acts = actual(sample_t.ravel()).reshape(M, L, 4, 28)
        qnom = actual(snap.t + S * (np.arange(L) + 1))
        full[:, keep] = knots
        return self.cache.norm_q(acts), self.cache.norm_q(qnom), executed, full

    def _proposal(self, snap, now):
        """P's knots (K, 14): active arm and gripper from P, the other arm held at its command."""
        with torch.no_grad(), torch.autocast('cuda', dtype=torch.bfloat16):
            prop = self._timed('P', self.model.P, snap.z, snap.q, self.g,
                               None if self.cfg.get('wrist_state') else snap.wrist).float()[0]
        knots = (prop * self.cache.q_std[:14] + self.cache.q_mean[:14]).cpu().numpy().astype(np.float64)
        knots[:, [6, 13]] = knots[:, [6, 13]].clip(0, 1)
        knots[:, self.inactive] = self.command_at(now)[:14][self.inactive]
        return knots

    def _family(self, now, nominal, theta):
        """Knots (M, K, 14) of the family members theta (M, 8) around the nominal path (K, 14)."""
        K, dt = len(self.knot_t), self.cfg['proposal_dt']
        tk = np.r_[0., self.knot_t]
        path = np.concatenate((self.command_at(now)[None, :14], nominal), 0)   # (K+1, 14)

        def sample(tq):   # nominal path at relative times tq (M, k)
            tq = np.clip(tq, 0, tk[-1])
            i = np.clip(np.searchsorted(tk, tq, side='right') - 1, 0, K - 1)
            return path[i] + ((tq - tk[i]) / dt)[..., None] * (path[i + 1] - path[i])

        rate, switch, offset = theta[:, :1], theta[:, 1:2], theta[:, 2:]
        tj = self.knot_t[None]
        knots = sample(rate * tj)
        target = 1. - np.round(sample(switch)[..., self.grip])                # opposite of P at the switch
        knots[..., self.grip] = np.where(tj >= switch, target, nominal[None, :, self.grip])
        knots[..., self.joints] += np.clip(tj / .384, 0, 1)[..., None] * offset[:, None, :]
        return knots

    def _action_cost(self, knots, now):
        """C_a: amplitude and smoothness of the active-arm motion, (rad/s / vmax)^2 averaged over knots."""
        u = self.command_at(now)
        dt = self.cfg['proposal_dt']
        pos = np.concatenate((np.broadcast_to(u[self.joints], (len(knots), 1, 6)), knots[..., self.joints]), 1)
        vel = np.diff(pos, axis=1) / dt
        vel0 = np.broadcast_to(u[14 + np.asarray(self.joints)], (len(knots), 1, 6))
        acc = np.diff(np.concatenate((vel0, vel), 1), axis=1)
        return ((vel / self.p.vmax) ** 2).mean((1, 2)) + ((acc / self.p.vmax) ** 2).mean((1, 2))

    # ---------------------------------------------------------------- scoring
    def _task_value(self, z, q):
        """Task value of states z (n, N, D) with nominal joints q (n, 28) -> (n,) in [0, 1]."""
        n = len(z)
        logit = self._timed('S', self.model.value, z.float(), q.float(), self.g.expand(n, -1))
        return torch.sigmoid(logit.float())[:, 0]

    def _labels(self, z, q):
        """S labels (progress, contact, lift, success) at the query points, (n, Lq, 4)."""
        n, l = z.shape[:2]
        logits = self._timed('S', self.model.S, z.flatten(0, 1).float(), q.flatten(0, 1).float(),
                             self.g.expand(n * l, -1))
        return torch.sigmoid(logits.float()).view(n, l, 4)

    def _objective(self, z, q, cost):
        """J for predicted states z (M, Lq, N, D) at the query points."""
        M, Lq = z.shape[:2]
        v = self._task_value(z.flatten(0, 1), q.flatten(0, 1)).view(M, Lq)
        return ((v * self.w_query).sum(1) - self.p.action_cost * torch.as_tensor(cost, device=self.dev).float()), v

    def _evaluate(self, snap, acts, qnom, cost):
        """Change level for all candidates: J, S labels at the query points and the F rollout."""
        m, cfg = self.model, self.cfg
        M, L, Q = acts.shape[0], cfg['future_steps'], cfg['query_steps']
        dt = torch.full((M, L), cfg['step_frames'] * FRAME, device=self.dev)
        with torch.no_grad(), torch.autocast('cuda', dtype=torch.bfloat16):
            coarse, chat = self._timed('F', m.rollout, snap.z.expand(M, -1, -1), snap.hist.expand(M),
                                       snap.q.expand(M, -1), acts, qnom, dt)
            J, v = self._objective(coarse[:, Q], qnom[:, Q], cost)
            s = self._labels(coarse[:, Q], qnom[:, Q])
        self.stats['F_candidates'] += M
        return J.float().cpu().numpy(), s, dict(coarse=coarse, chat=chat, dt=dt, value=v)

    def _refine(self, snap, idx, roll, acts, qnom, cost):
        """Visual level for the shortlist `idx`: J of the refined predictions."""
        m, Q = self.model, self.cfg['query_steps']
        i = torch.as_tensor(idx, device=self.dev)
        tau = roll['dt'][i].cumsum(1)[:, Q]
        with torch.no_grad(), torch.autocast('cuda', dtype=torch.bfloat16):
            coarse = roll['coarse'][i][:, Q]
            r = self._timed('V', m.V, snap.ctx.expand(len(i), -1, -1), snap.hist.expand(len(i)), coarse,
                            roll['chat'][i][:, Q], qnom[i][:, Q], acts[i][:, Q], tau)
            J, v = self._objective(coarse + r, qnom[i][:, Q], cost[idx])
        self.stats['V_candidates'] += len(idx)
        self.stats['V_calls'] += 1
        return J.float().cpu().numpy(), v

    # ---------------------------------------------------------------- planning
    def plan(self, now):
        p, cfg = self.p, self.cfg
        snap = self.advance(now)
        prop = self._proposal(snap, now)
        if p.mode == 'proposal':   # reference: P executed unchanged, no world-model selection
            _, _, command, _ = self._controls(snap, now, prop[None])
            self.plan_fn = (command, 0)
            self.stats['plans'] += 1
            self.log.append(dict(t=now, snapshot=snap.t, anchor=snap.anchor))
            return command, 0
        cont = None
        if self.plan_fn is not None:
            fn, b = self.plan_fn
            cont = fn(snap.t + self.knot_t)[b, :, :14]
        nf = int(cont is not None)                                  # index 0 = m0 when it exists
        beyond = self.knot_t[-1] + self.knot_t[0]                   # switch time meaning "no switch"
        sigma = np.r_[p.sigma_rate, p.sigma_switch, np.full(6, p.sigma_offset)]
        lo = np.r_[RATE_RANGE[0], 0., np.full(6, -OFFSET_MAX)]
        hi = np.r_[RATE_RANGE[1], np.inf, np.full(6, OFFSET_MAX)]
        unchanged = np.r_[1., np.inf, np.zeros(6)]                  # P's path itself
        mean, std = np.r_[1., self.knot_t[-1], np.zeros(6)], sigma.copy()
        rng = np.random.default_rng(key(now))
        for _ in range(p.iterations):
            theta = np.clip(mean + rng.standard_normal((p.samples, 8)) * std, lo, hi)
            theta[0] = unchanged
            cand = self._family(now, prop, theta)
            if cont is not None:
                cand = np.concatenate((cont[None], cand))
            acts, qnom, command, cand = self._controls(snap, now, cand)
            cost = self._action_cost(cand, now)
            J, s, roll = self._evaluate(snap, acts, qnom, cost)
            elite = theta[np.argsort(-J[nf:])[:p.elites]].copy()
            elite[:, 1] = np.minimum(elite[:, 1], beyond)
            mean, std = elite.mean(0), np.maximum(elite.std(0), .2 * sigma)
        order = np.argsort(-J)
        refine = self._should_refine(snap, now, J, s, cont is not None)
        if refine:
            short = list(dict.fromkeys(([0] if cont is not None else []) + order[:p.shortlist].tolist()))
            Jv, _ = self._refine(snap, short, roll, acts, qnom, cost)
            best, score = short[int(np.argmax(Jv))], float(Jv.max())
            self.last_review = now
            shortlist = dict(J_F=np.round(J[short], 4).tolist(), J_V=np.round(Jv, 4).tolist())
        else:
            best, score = int(order[0]), float(J[order[0]])
            shortlist = None
        self.plan_fn = (command, best)
        self.cached = (snap.t + cfg['step_frames'] * FRAME * (np.arange(cfg['future_steps']) + 1),
                       roll['coarse'][best].float(), snap.z)
        self.stats['plans'] += 1
        with torch.no_grad(), torch.autocast('cuda', dtype=torch.bfloat16):
            state_value = float(self._task_value(snap.z, snap.q)[0])
        th = theta[best - nf] if best >= nf else None
        source = 'continuation' if th is None else 'proposal' if best == nf else 'family'
        self.log.append(dict(t=now, snapshot=snap.t, anchor=snap.anchor, refined=bool(refine), trigger=self.trigger,
                             trigger_values=self.trigger_values, J=round(score, 4), J_F=round(float(J[best]), 4),
                             J_m0=round(float(J[0]), 4) if cont is not None else None,
                             J_P=round(float(J[nf]), 4), cost=round(float(cost[best]), 4),
                             value=np.round(roll['value'][best].float().cpu().numpy(), 3).tolist(),
                             state_value=round(state_value, 4), source=source,
                             theta=None if th is None else [round(float(th[0]), 3),
                                                            None if th[1] > self.knot_t[-1] else round(float(th[1]), 3)]
                             + np.round(th[2:], 3).tolist(),
                             labels=np.round(s[best].cpu().numpy(), 3).tolist(), shortlist=shortlist))
        return command, best

    def _should_refine(self, snap, now, J, s, has_cont):
        """On-demand V call. Triggers: forecast mismatch eps (event estimate vs the
        cached F forecast for this time, relative to holding the previous snapshot), F advantage of
        the best candidate over m0, near-tie under predicted interaction, or the review interval."""
        p = self.p
        self.trigger, self.trigger_values = None, None
        if self.cached is not None:   # signals are logged in every mode (threshold calibration)
            self.trigger_values = self._signals(snap, J, s, has_cont)
        if p.visual in ('always', 'never'):
            self.trigger = 'always' if p.visual == 'always' else None
            return p.visual == 'always'
        if p.visual == 'periodic':   # fixed-period V calls
            hit = self.trigger_values is None or now - self.last_review >= p.visual_period - 1e-9
            self.trigger = 'periodic' if hit else None
            return hit
        if self.trigger_values is None or now - self.last_review >= p.max_review - 1e-9:
            self.trigger = 'review'
            return True
        sig = self.trigger_values
        for name, hit in (('mismatch', sig['eps'] > p.eps_threshold), ('advantage', sig['adv'] > p.adv_threshold),
                          ('tie', sig['interact'] > p.interact_threshold and sig['gap'] < p.gap_threshold)):
            if hit:
                self.trigger = name
                return True
        return False

    def _signals(self, snap, J, s, has_cont):
        """Signals of the on-demand V call: eps, advantage, top-2 gap and interaction."""
        times, zc, zprev = self.cached
        i = int(np.argmin(abs(times - snap.t)))
        h = slice(0, 48)   # head view: where the events are observed
        eps = (float((snap.z[:, h] - zc[i:i + 1, h]).square().mean()) /
               max(float((zprev[:, h] - snap.z[:, h]).square().mean()), 1e-8)
               if abs(times[i] - snap.t) < .007 else 0.)
        adv = float(J.max() - J[0]) if has_cont else 0.
        top = np.sort(J)[::-1]
        gap = float(top[0] - top[1]) if len(top) > 1 else 1.
        interact = float(s[..., 1].max())
        return dict(eps=round(eps, 4), adv=round(adv, 4), gap=round(gap, 4), interact=round(interact, 3))

    def wants_rgbd(self, now):
        p = self.p
        last = max(self.captures) if self.captures else -1.
        if p.rgbd == 'periodic' or self.z is None:
            return now - last >= p.rgbd_period - 1e-9
        if now - last >= p.rgbd_max_age - 1e-9:
            return True
        snap = self.advance(now)
        with torch.no_grad(), torch.autocast('cuda', dtype=torch.bfloat16):
            lag = torch.tensor([RGBD_LAG], device=self.dev)
            o = float(self._timed('O', self.model.O, snap.z, snap.hist, snap.q,
                                  torch.tensor([snap.t - snap.anchor], device=self.dev) + lag, lag))
        return o > p.refresh_threshold

"""G (event aggregation), U (shared update), F (change level),
V (visual level), S (task readout), O (RGB-D need readout) and an action proposal.

All transformer blocks are LeWorldModel AdaLN-zero blocks (attention over spatial tokens).
Shapes: B batch, N=48 spatial tokens per view, D=224 visual latent, C change latent, W block width.

Dual-view state (cfg['wrist_state']): z = [head 48 tokens ; active-arm wrist 48 tokens], each view
normalised with its own statistics, with a learned embedding per view and patch. Both views stay
in the state and are predicted (following DUET-DINO, arXiv 2609.10506). Every block attends jointly over
both views, so each view queries the other. Events come from the head camera only: wrist tokens
change through attention to the head's event features, the robot motion and their own context.
Without the flag the state is the head view alone.
"""
import math
from dataclasses import dataclass
import torch
from torch import nn
import torch.nn.functional as F
from torch.utils.checkpoint import checkpoint
from .encoder import DIM, CTX_TOKENS, CTX_DIM
from .lewm import SpatialBlock, Embedder

N = 48


def state_tokens(cfg):
    return 2 * N if cfg.get('wrist_state') else N


def time_features(t):
    """Physical durations/horizons in seconds -> (..., 14)."""
    t = t.float()[..., None]
    freq = torch.tensor([.25, .5, 1., 2., 4., 8.], device=t.device) * 2 * math.pi
    return torch.cat((t, torch.log(t + 1e-3), torch.sin(t * freq), torch.cos(t * freq)), -1)


def mlp(i, o, h=None):
    h = h or o
    return nn.Sequential(nn.Linear(i, h), nn.SiLU(), nn.Linear(h, o))


class Stack(nn.Module):
    def __init__(self, width, depth, heads, dim_head, mlp_dim):
        super().__init__()
        self.blocks = nn.ModuleList(SpatialBlock(width, heads, dim_head, mlp_dim) for _ in range(depth))
        self.norm = nn.LayerNorm(width)

    def forward(self, x, c):
        for block in self.blocks:
            if self.training and torch.is_grad_enabled():
                x = checkpoint(block, x, c, use_reentrant=False)  # recompute activations
            else:
                x = block(x, c)
        return self.norm(x)


@dataclass
class History:
    """Ordered change latents with physical timing; ages are measured to the current time."""
    tokens: torch.Tensor  # (B, M, N, C)
    age: torch.Tensor     # (B, M) seconds since the window ended
    dur: torch.Tensor     # (B, M) window duration
    src: torch.Tensor     # (B, M) 0 observed / 1 predicted
    mask: torch.Tensor    # (B, M) 1 valid

    def push(self, tokens, dur, predicted):
        age = torch.cat((self.age[:, 1:] + dur[:, None], torch.zeros_like(dur)[:, None]), 1)
        src = torch.full_like(dur, float(predicted))[:, None]
        return History(torch.cat((self.tokens[:, 1:], tokens[:, None]), 1), age,
                       torch.cat((self.dur[:, 1:], dur[:, None]), 1),
                       torch.cat((self.src[:, 1:], src), 1),
                       torch.cat((self.mask[:, 1:], torch.ones_like(dur)[:, None]), 1))

    def detach(self):
        return History(self.tokens.detach(), self.age, self.dur, self.src, self.mask)

    def expand(self, k):  # repeat each history for k candidates
        r = lambda x: x.repeat_interleave(k, 0)
        return History(r(self.tokens), r(self.age), r(self.dur), r(self.src), r(self.mask))


class HistoryPool(nn.Module):
    """Per-token attention over the ordered history, queried by the current visual token, or by a
    learned query per token position (learned=N: the visual level, which reads no pooled state)."""

    def __init__(self, c, w, learned=0):
        super().__init__()
        self.value = nn.Linear(c, w)
        self.timing = mlp(14 * 2 + 1, w)
        if learned:
            self.learned = nn.Parameter(torch.randn(1, learned, w) * .02)
        else:
            self.query = nn.Linear(DIM, w)

    def forward(self, z, h):
        if self.training and torch.is_grad_enabled() and z is not None:
            return checkpoint(self._pool, z, h.tokens, h.age, h.dur, h.src, h.mask, use_reentrant=False)
        return self._pool(z, h.tokens, h.age, h.dur, h.src, h.mask)

    def _pool(self, z, tokens, age, dur, src, mask):
        h = History(tokens, age, dur, src, mask)
        timing = self.timing(torch.cat((time_features(h.age), time_features(h.dur), h.src[..., None]), -1))
        v = self.value(h.tokens) + timing[:, :, None]                       # (B,M,N,W)
        query = self.learned if z is None else self.query(z)
        logits = (v * query[:, None]).sum(-1) / math.sqrt(v.shape[-1])     # (B,M,N)
        logits = logits.masked_fill(h.mask[:, :, None] < .5, -1e4)
        weights = logits.softmax(1) * (h.mask.sum(1) > 0).float()[:, None, None]
        return (weights[..., None] * v).sum(1)                              # (B,N,W)


class EventAggregator(nn.Module):
    """G: events in [t_{k-1}, t_k) + retained visual context + robot motion -> change latent c_k."""

    def __init__(self, cfg):
        super().__init__()
        w, c = cfg['width'], cfg['change_dim']
        # Overlapping (3x3, stride 2) supports: each token sees its neighbours' boundary events.
        self.stem = nn.Sequential(nn.Conv2d(6, 48, 3, 2, 1), nn.GELU(), nn.Conv2d(48, 96, 3, 2, 1), nn.GELU(),
                                  nn.Conv2d(96, w, 3, 2, 1))
        self.counts = nn.Linear(3, w)
        self.context = nn.Linear(DIM, w)
        self.pos = nn.Parameter(torch.randn(1, state_tokens(cfg), w) * .02)
        if cfg.get('wrist_state'):   # wrist tokens: no events of their own
            self.wrist_context = nn.Linear(DIM, w)
        self.motion = mlp(28 + 4 * 28 + 14, w)
        self.blocks = Stack(w, 2, 4, w // 4, 4 * w)
        self.out = nn.Linear(w, c)

    def forward(self, voxel, z, q, actions, dt):
        """voxel (B,6,48,64) log1p counts [pol x 3 time bins]; z (B,N or 2N,D); q (B,28); actions (B,4,28)."""
        e = self.stem(voxel).flatten(2).transpose(1, 2)
        counts = F.avg_pool2d(voxel, 8)  # (B,6,6,8) mean log-count per token
        stats = torch.stack((counts[:, :3].sum(1), counts[:, 3:].sum(1), (counts.sum(1) > 0).float()), -1)
        x = e + self.counts(stats.flatten(1, 2).reshape(len(z), N, 3)) + self.context(z[:, :N])
        if z.shape[1] > N:
            x = torch.cat((x, self.wrist_context(z[:, N:])), 1)
        x = x + self.pos
        cond = self.motion(torch.cat((q, actions.flatten(1), time_features(dt)), -1))[:, None]
        return self.out(self.blocks(x, cond))


class SharedUpdate(nn.Module):
    """U: z_k = z_{k-1} + R(z_{k-1}, c_k, delta_k). Used by observed AND predicted changes."""

    def __init__(self, cfg):
        super().__init__()
        w = cfg['width']
        self.inp = nn.Linear(DIM + cfg['change_dim'], w)
        self.pos = nn.Parameter(torch.randn(1, state_tokens(cfg), w) * .02)
        self.time = mlp(14, w)
        self.blocks = Stack(w, 2, 4, w // 4, 4 * w)
        self.out = nn.Linear(w, DIM)
        nn.init.zeros_(self.out.weight)
        nn.init.zeros_(self.out.bias)  # identity at initialisation: the copy baseline

    def forward(self, z, c, dt):
        x = self.inp(torch.cat((z, c), -1)) + self.pos
        return z + self.out(self.blocks(x, self.time(time_features(dt))[:, None]))


class ActionEncoder(nn.Module):
    """LeWM Embedder over the timed control samples of one interval."""

    def __init__(self, w):
        super().__init__()
        self.embed = Embedder(input_dim=28, smoothed_dim=w // 2, emb_dim=w // 2)
        self.out = nn.Linear(4 * (w // 2), w)

    def forward(self, actions):  # (B,4,28)
        return self.out(self.embed(actions).flatten(1))


class ChangeLevel(nn.Module):
    """F: (z_hat, H_hat, q_hat, A_interval, Delta) -> predicted change latent c_hat."""

    def __init__(self, cfg):
        super().__init__()
        w = cfg['width']
        self.history = HistoryPool(cfg['change_dim'], w)
        self.inp = nn.Linear(DIM, w)
        self.pos = nn.Parameter(torch.randn(1, state_tokens(cfg), w) * .02)
        self.actions = ActionEncoder(w)
        self.cond = mlp(w + 28 + 14, w)
        self.blocks = Stack(w, cfg['fast_depth'], 4, w // 4, 4 * w)
        self.out = nn.Linear(w, cfg['change_dim'])

    def forward(self, z, hist, q, actions, dt):
        x = self.inp(z) + self.history(z, hist) + self.pos
        cond = self.cond(torch.cat((self.actions(actions), q, time_features(dt)), -1))[:, None]
        return self.out(self.blocks(x, cond))


class VisualLevel(nn.Module):
    """V: refinement of F's forecast at the common query times.

    V reads the current scene at full patch resolution: the unpooled 12x16 tokens of the latest
    RGB-D (head and active-arm wrist), which F never sees, together with the change history since
    then, F's forecasts and predicted changes, the actions and the query times. It reads no pooled
    state. Its output is a correction r for every pooled token of F's forecast (z_v = z_f + r), so
    the refined forecast enters the same task readouts. Alignment: a pooled token is the 2x2 average
    of unpooled patches; each context token carries the position embedding of its pooled cell plus
    an embedding of its place inside the 2x2 block, so V knows which patches form which pooled token.
    Width/depth/heads follow the LeWM predictor (192, 6, 16x64, 2048) so its pretrained blocks
    initialise this level.
    """

    def __init__(self, cfg):
        super().__init__()
        w = 192
        n = state_tokens(cfg)
        self.history = HistoryPool(cfg['change_dim'], w, learned=n)
        self.inp = nn.Linear(DIM + cfg['change_dim'], w)
        self.pos = nn.Parameter(torch.randn(1, 1, n, w) * .02)       # pooled cell (and view)
        self.sub = nn.Parameter(torch.randn(4, w) * .02)              # place inside the 2x2 block
        self.ctx_in = nn.Linear(CTX_DIM, w)
        self.ctx_cond = nn.Parameter(torch.zeros(1, 1, w))
        rows, cols = torch.meshgrid(torch.arange(12), torch.arange(16), indexing='ij')
        cell = ((rows // 2) * 8 + cols // 2).flatten()
        views = n // N
        self.register_buffer('ctx_cell', torch.cat([cell + v * N for v in range(views)]), persistent=False)
        self.register_buffer('ctx_sub', ((rows % 2) * 2 + cols % 2).flatten().repeat(views), persistent=False)
        self.query_time = mlp(14, w)
        self.actions = ActionEncoder(w)
        self.cond = mlp(w + 28 + 14, w)
        self.blocks = Stack(w, cfg['visual_depth'], 16, 64, 2048)
        self.out = nn.Linear(w, DIM)
        nn.init.normal_(self.out.weight, std=1e-3)
        nn.init.zeros_(self.out.bias)

    def forward(self, ctx, hist, coarse, changes, q, actions, tau):
        """ctx (B, views*192, 200) normalised context tokens; coarse (B,L,N,D) F forecasts;
        changes (B,L,N,C); q (B,L,28); actions (B,L,4,28); tau (B,L)."""
        b, l, n = coarse.shape[:3]
        x = self.inp(torch.cat((coarse, changes), -1))
        x = x + self.history(None, hist)[:, None] + self.pos + self.query_time(time_features(tau))[:, :, None]
        a = self.actions(actions.flatten(0, 1)).reshape(b, l, -1)
        cond = self.cond(torch.cat((a, q, time_features(tau)), -1))[:, :, None].expand(-1, -1, n, -1)
        c = self.ctx_in(ctx) + self.pos[0, 0, self.ctx_cell] + self.sub[self.ctx_sub]
        seq = torch.cat((x.flatten(1, 2), c), 1)
        conds = torch.cat((cond.flatten(1, 2), self.ctx_cond.expand(b, c.shape[1], -1)), 1)
        y = self.blocks(seq, conds)[:, :l * n]
        return self.out(y).reshape(b, l, n, DIM)

    def load_lewm_predictor(self, path):
        state = torch.load(path, map_location='cpu', weights_only=True)
        prefix = 'predictor.transformer.layers.'
        for i, block in enumerate(self.blocks.blocks):
            block.load_state_dict({k[len(prefix) + len(str(i)) + 1:]: v for k, v in state.items()
                                   if k.startswith(f'{prefix}{i}.')}, strict=True)


class TaskReadout(nn.Module):
    """S: (z, q, g) -> logits for [progress, contact, lift, success]; shared by both levels.
    The same readout with one output is the task value (EventWorldModel.value)."""

    def __init__(self, cfg, outputs=4):
        super().__init__()
        w = cfg['width']
        self.tokens = nn.Linear(DIM, w)
        self.pos = nn.Parameter(torch.randn(1, state_tokens(cfg), w) * .02)
        self.context = mlp(28 + 1, w)
        self.score = mlp(2 * w + 28 + 1, outputs, w)
        mask = torch.zeros(28)
        mask[self.ARM] = 1.
        self.register_buffer('arm_mask', mask, persistent=False)

    # Nominal future q comes from commands: a commanded-closed gripper is indistinguishable from a
    # gripper closed on the can. Grasp state must therefore be read from the visual latent.
    ARM = [0, 1, 2, 3, 4, 5, 7, 8, 9, 10, 11, 12, 14, 15, 16, 17, 18, 19, 21, 22, 23, 24, 25, 26]

    def forward(self, z, q, g):
        q = q * self.arm_mask
        t = self.tokens(z) + self.pos
        ctx = self.context(torch.cat((q, g), -1))
        weights = ((torch.tanh(t) * ctx[:, None]).sum(-1) / math.sqrt(t.shape[-1])).softmax(-1)
        pooled = (weights[..., None] * t).sum(1)
        return self.score(torch.cat((pooled, t.mean(1), q, g), -1))


class RefreshReadout(nn.Module):
    """O: expected correction a new RGB-D frame would bring to the event-updated estimate."""

    def __init__(self, cfg):
        super().__init__()
        w = cfg['width']
        self.tokens = nn.Linear(DIM, w)
        self.history = HistoryPool(cfg['change_dim'], w)
        self.net = mlp(2 * w + 28 + 28, 1, w)

    def forward(self, z, hist, q, age, lag):
        pooled = (self.tokens(z) + self.history(z, hist)).mean(1)
        return F.softplus(self.net(torch.cat((pooled, self.tokens(z).amax(1), q, time_features(age),
                                              time_features(lag)), -1)))[:, 0]


class Proposal(nn.Module):
    """Candidate generator for the planner: joint targets at knot times (not a scorer).

    Inputs: event-updated head z, active-arm wrist z of the latest RGB-D, arm joint positions.
    Two heads: the arm head is also conditioned on the measured gripper openings; the gripper head
    is not, so its closing decision comes from the images only.
    """
    ARM_POS = [0, 1, 2, 3, 4, 5, 7, 8, 9, 10, 11, 12]
    GRIP = [6, 13]

    def __init__(self, cfg):
        super().__init__()
        w = cfg['width']
        self.knots = cfg['proposal_knots']
        self.tokens = nn.Linear(DIM, w)
        self.wrist = nn.Linear(DIM, w)
        self.pos = nn.Parameter(torch.randn(1, 2 * N, w) * .02)
        self.query = nn.Parameter(torch.randn(1, self.knots, w) * .02)
        self.cond = mlp(len(self.ARM_POS) + len(self.GRIP) + 1, w)
        self.blocks = Stack(w, 3, 4, w // 4, 4 * w)
        self.out = nn.Linear(w, 14)
        self.grip_cond = mlp(len(self.ARM_POS) + 1, w)
        self.grip_blocks = Stack(w, 2, 4, w // 4, 4 * w)
        self.grip_out = nn.Linear(w, len(self.GRIP))

    def forward(self, z, q, g, wrist=None):
        if wrist is None:   # dual-view state: the wrist view is part of z (event/U-updated)
            z, wrist = z[:, :N], z[:, N:]
        x = torch.cat((self.tokens(z), self.wrist(wrist)), 1) + self.pos
        x = torch.cat((x, self.query.expand(len(z), -1, -1)), 1)
        arm = self.out(self.blocks(x, self.cond(torch.cat((q[..., self.ARM_POS + self.GRIP], g), -1))[:, None])[:, 2 * N:])
        grip = self.grip_out(self.grip_blocks(x, self.grip_cond(torch.cat((q[..., self.ARM_POS], g), -1))[:, None])[:, 2 * N:])
        out = arm.clone()
        out[..., self.GRIP] = grip
        return out


class EventWorldModel(nn.Module):

    def __init__(self, cfg):
        super().__init__()
        self.cfg = cfg
        self.G, self.U, self.F = EventAggregator(cfg), SharedUpdate(cfg), ChangeLevel(cfg)
        self.V, self.S, self.O = VisualLevel(cfg), TaskReadout(cfg), RefreshReadout(cfg)
        self.P = Proposal(cfg)
        if cfg.get('value_discount'):
            # task value of a state: logit of E[discount^(time to task success)] (0 if the task fails);
            # read from recorded and predicted states like S, so the planner can score a whole task,
            # not only the next 1.5 s of labels
            self.value = TaskReadout(cfg, outputs=1)

    def observe(self, z, voxel, q, actions, dt):
        c = self.G(voxel, z, q, actions, dt)
        return self.U(z, c, dt), c

    def empty_history(self, z):
        b, m = len(z), self.cfg['history_items']
        zeros = torch.zeros(b, m, device=z.device)
        return History(torch.zeros(b, m, z.shape[1], self.cfg['change_dim'], device=z.device, dtype=z.dtype),
                       zeros, zeros, zeros, zeros.clone())

    def rollout(self, z, hist, q0, actions, qnom, dt):
        """Change level + shared U over L intervals. actions (B,L,4,28); qnom (B,L,28) nominal q at
        each interval end (K, from the control interface); dt (B,L). Returns coarse (B,L,N,D)."""
        coarse, changes, q = [], [], q0
        for k in range(actions.shape[1]):
            c = self.F(z, hist, q, actions[:, k], dt[:, k])
            z = self.U(z, c, dt[:, k])
            hist = hist.push(c, dt[:, k], predicted=True)
            q = qnom[:, k]
            coarse.append(z)
            changes.append(c)
        return torch.stack(coarse, 1), torch.stack(changes, 1)

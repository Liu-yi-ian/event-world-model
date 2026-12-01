"""Causal bounded commands shared by planning and physical execution."""
from dataclasses import dataclass
import numpy as np


@dataclass
class WaypointPlan:
    start: float
    times: np.ndarray
    targets: np.ndarray
    initial: np.ndarray
    candidate: int
    version: int
    parent: object = None
    physics_dt: float = .004

    def position(self, t):
        if t < self.start - 1e-9:
            return self.parent.position(t) if self.parent is not None else self.initial.copy()
        i = int(np.searchsorted(self.times, t + 1e-9, side='right'))
        if i >= len(self.times): return self.targets[-1].copy()
        start = self.start if i == 0 else self.times[i - 1]
        previous = self.initial if i == 0 else self.targets[i - 1]
        duration = self.times[i] - start
        alpha = np.clip((t - start) / max(duration, 1e-8), 0, 1)
        return previous + (self.targets[i] - previous) * alpha

    def command(self, t):
        if t < self.start - 1e-9:
            return self.parent.command(t) if self.parent is not None else np.r_[self.initial,
                                                                                np.zeros(14)]
        position = self.position(t)
        i = int(np.searchsorted(self.times, t + 1e-9, side='right'))
        if i >= len(self.times): velocity = np.zeros(14)
        else:
            start = self.start if i == 0 else self.times[i - 1]
            previous = self.initial if i == 0 else self.targets[i - 1]
            velocity = (self.targets[i] - previous) / max(self.times[i] - start, 1e-8)
        # DOMINO's gripper setter derives normalized velocity from the change
        # in its drive target, multiplied by .05 (not an arm TOPP velocity).
        velocity[[6, 13]] = .05 * (position[[6, 13]] - self.position(t - self.physics_dt)[[6, 13]])
        return np.r_[position, velocity]


class WaypointHistory:

    def __init__(self, initial, dt=.004):
        self.initial = np.asarray(initial)
        self.dt = dt
        self.records = []
        self.plan = None

    def command(self, t):
        if self.records and t < self.records[-1][0] + self.dt - 1e-8:
            index = min(int(round(t / self.dt)), len(self.records) - 1)
            return self.records[index][1].copy()
        return self.plan.command(t) if self.plan is not None else self.initial.copy()

    def position(self, t):
        return self.command(t)[:14]

    def record(self, t, u):
        self.records.append((t, np.asarray(u).copy()))

    def schedule(self, start, times, replace, targets):
        """All candidates include the same executed/committed physical prefix."""
        targets = np.asarray(targets)
        m, h, _ = targets.shape
        initial = self.command(replace)[:14]
        result = []
        previous = start
        for k, end in enumerate(times):
            # Physical control intervals, including shorter boundaries.
            cuts = np.r_[
                previous,
                np.arange(np.ceil((previous + 1e-8) / self.dt) * self.dt, end - 1e-8, self.dt), end]
            cuts = np.unique(np.round(cuts, 9))
            rows = []
            for a, b in zip(cuts[:-1], cuts[1:]):
                if a < replace - 1e-8:
                    u = np.broadcast_to(self.command(a), (m, 28)).copy()
                else:
                    prior = np.broadcast_to(initial, (m, 14)) if k == 0 else targets[:, k - 1]
                    begin = replace if k == 0 else times[k - 1]
                    dur = end - begin
                    alpha = np.clip((a - begin) / max(dur, 1e-8), 0, 1)
                    u = np.concatenate((prior + (targets[:, k] - prior) * alpha,
                                        (targets[:, k] - prior) / max(dur, 1e-8)), 1)
                    if a >= begin + self.dt - 1e-8:
                        last_position = prior + (targets[:, k] - prior) * np.clip(
                            (a - self.dt - begin) / max(dur, 1e-8), 0, 1)
                    elif k == 0:
                        last_position = np.broadcast_to(self.command(a - self.dt)[:14], (m, 14))
                    else:
                        prev_start = replace if k == 1 else times[k - 2]
                        prev_initial = np.broadcast_to(initial,
                                                       (m, 14)) if k == 1 else targets[:, k - 2]
                        last_position = prev_initial + (targets[:, k - 1] - prev_initial) * np.clip(
                            (a - self.dt - prev_start) / max(begin - prev_start, 1e-8), 0, 1)
                    u[:, [20, 27]] = .05 * (u[:, [6, 13]] - last_position[:, [6, 13]])
                    # Candidate zero is the exact current-plan continuation.
                    if m > 1: u[0] = self.command(a)
                rows.append(np.c_[u, np.full(m, b - a)])
            result.append(np.stack(rows, 1))
            previous = end
        maxn = max(x.shape[1] for x in result)
        padded = []
        for x in result:
            pad = np.zeros((m, maxn - x.shape[1], 29))
            pad[:, :, :28] = x[:, -1:, :28]
            padded.append(np.concatenate((x, pad), 1))
        return np.stack(padded, 1).astype(np.float32)


SETTINGS = {'acceleration': 3., 'velocity': 2., 'gripper_speed': 1.25, 'kp': 100., 'kd': 20.}
BOUNDS = np.array([[-10., 10.]] * 14)
BOUNDS[[6, 13]] = [0., 1.]
ARMS = np.array([0, 1, 2, 3, 4, 5, 7, 8, 9, 10, 11, 12])
GRIPS = np.array([6, 13])


def set_bounds(bounds):
    global BOUNDS
    BOUNDS = np.array(bounds, copy=True)


def advance(state, desired, dt, bounds):
    """Integrate bounded planned acceleration, with native gripper drive units."""
    p = state[..., :14]
    v = state[..., 14:]
    new = state.copy()
    acceleration = np.clip(
        SETTINGS['kp'] * (desired[..., :14] - p) + SETTINGS['kd'] * (desired[..., 14:] - v),
        -SETTINGS['acceleration'], SETTINGS['acceleration'])
    # Brake near the task/robot search bounds without clipping position jumps.
    braking_speed = np.sqrt(2 * SETTINGS['acceleration'] *
                            np.maximum(np.minimum(p - bounds[:, 0], bounds[:, 1] - p), 0))
    cap = np.minimum(SETTINGS['velocity'], braking_speed)
    wanted = np.clip(v + acceleration * dt, -cap, cap)
    dv = np.clip(wanted - v, -SETTINGS['acceleration'] * dt, SETTINGS['acceleration'] * dt)
    new[..., 14:] = v + dv
    new[..., :14] = p + (v + .5 * dv) * dt
    # Arm position bounds are imposed on waypoints; this continuous braking
    # rule avoids a hidden instantaneous velocity reset at a search boundary.
    step = np.clip(desired[..., GRIPS] - p[..., GRIPS], -SETTINGS['gripper_speed'] * dt,
                   SETTINGS['gripper_speed'] * dt)
    new[..., GRIPS] = np.clip(p[..., GRIPS] + step, 0, 1)
    new[..., 14 + GRIPS] = .05 * (new[..., GRIPS] - p[..., GRIPS])
    return new


class Plan(WaypointPlan):

    def _initialize(self):
        if hasattr(self, '_commands'): return
        dt = self.physics_dt
        self._raw = WaypointPlan(self.start, self.times, self.targets, self.initial, self.candidate,
                                 self.version, self.parent, dt)
        state = self.parent.command(
            self.start).copy() if self.parent is not None else np.r_[self.initial,
                                                                     np.zeros(14)]
        self._commands = [state.copy()]
        self._bounds = BOUNDS.copy()

    def command(self, t):
        if t < self.start - 1e-9:
            return self.parent.command(t) if self.parent is not None else np.r_[self.initial,
                                                                                np.zeros(14)]
        self._initialize()
        x = (t - self.start) / self.physics_dt
        i = max(0, int(np.floor(x + 1e-8)))
        alpha = np.clip(x - i, 0, 1)
        while len(self._commands) <= i + 1:
            at = self.start + (len(self._commands) - 1) * self.physics_dt
            self._commands.append(
                advance(self._commands[-1], self._raw.command(float(at)), self.physics_dt,
                        self._bounds))
        return self._commands[i] * (1 - alpha) + self._commands[i + 1] * alpha

    def position(self, t):
        return self.command(t)[:14]


class ControlHistory(WaypointHistory):

    def set_limits(self, bounds):
        set_bounds(bounds)

    def schedule(self, start, times, replace, targets):
        raw = super().schedule(start, times, replace, targets)
        m = len(raw)
        state = np.broadcast_to(self.command(replace), (m, 28)).copy().astype(np.float64)
        t = float(start)
        for k in range(raw.shape[1]):
            for j in range(raw.shape[2]):
                dt = float(round(float(raw[0, k, j, -1]), 9))
                if dt <= 0: continue
                if t >= replace - 1e-7:
                    desired = raw[:, k, j, :28].astype(np.float64).copy()
                    raw[:, k, j, :28] = state
                    if m > 1: raw[0, k, j, :28] = self.command(t)
                    state = advance(state, desired, dt, BOUNDS)
                t = round(t + dt, 9)
        return raw

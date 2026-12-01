"""Closed-loop DOMINO episodes with the event-assisted hierarchical world model.

Protocols:
  sync        physics pauses while the system computes (DOMINO native timing semantics)
  continuous  physics keeps running during computation: the previous plan is executed for the
              measured compute time before the new plan takes over
The target always moves on the 96 ms physical policy clock used to record the training data.
"""
import argparse, hashlib, json, math, time
from dataclasses import asdict, fields
from pathlib import Path
import numpy as np
import torch
from . import MANIFEST, RESEARCH, TEST_MANIFEST
from .agent import Agent, PlanConfig, CMD, FRAME, RGBD_LAG
from .data import Stats
from .model import EventWorldModel
from .sim import Episode


def run_episode(model, cache, cfg, seed, plan_file, pc, protocol, max_seconds, out=None, video=False):
    ep = Episode(seed, plan_file, max_seconds)
    if ep.env.check_success():   # DOMINO marks this initialisation successful before any action
        ep.close()
        return dict(seed=seed, success=False, reason='degenerate_initial_success', lifted=False, sim_seconds=0.,
                    first_contact=None, wall_seconds=0., protocol=protocol, stats={})
    trace, writer = [], None
    if video and out is not None:
        import subprocess
        writer = subprocess.Popen(['ffmpeg', '-y', '-loglevel', 'error', '-f', 'rawvideo', '-pixel_format', 'rgb24',
                                   '-video_size', '256x192', '-framerate', '28', '-i', '-', '-pix_fmt', 'yuv420p',
                                   '-vcodec', 'libx264', str(out / f'seed_{seed}.mp4')], stdin=subprocess.PIPE)
    agent = Agent(model, cache, cfg, ep.g, ep.joint_limits(), pc)
    q0 = ep.measured_q()
    hold = np.concatenate((q0[:14], np.zeros(14))).astype(np.float32)
    agent.record_frame(ep.frame, q0)
    agent.request_rgbd(0., ep.render_wrist())
    plan, next_plan, pending = None, RGBD_LAG, None
    t_wall = time.time()
    contact_t = None
    while not ep.done:
        t = ep.t
        if abs(t / FRAME - round(t / FRAME)) < 1e-6 and t > 0 and agent.wants_rgbd(t):
            agent.request_rgbd(t, ep.render_wrist())
        if t >= next_plan - 1e-9:
            t0 = time.perf_counter()
            new = agent.plan(t)
            latency = time.perf_counter() - t0
            if protocol == 'sync':
                plan = new
            else:  # the new plan takes effect when computed; candidates share the committed prefix
                ready = t + math.ceil(latency / CMD) * CMD
                late = ready > t + pc.commit_lead + 1e-9
                agent.stats['late_plans'] = agent.stats.get('late_plans', 0) + int(late)
                pending = (new, ready)
            next_plan = t + pc.replan
        if pending is not None and t >= pending[1] - 1e-9:
            plan, pending = pending[0], None
        u = plan[0](t)[plan[1], 0] if plan is not None else hold
        agent.record_command(t, u)
        frame = ep.step(u[:14], u[14:])
        agent.record_frame(frame, ep.measured_q())
        if contact_t is None and ep.contact():
            contact_t = ep.t
        if int(round(ep.t / CMD)) % 9 == 0:   # every 36 ms
            q = ep.measured_q()
            trace.append(dict(t=ep.t, can_z=float(ep.env.can.get_pose().p[2] - ep.start_z), contact=ep.contact(),
                              grip=float(q[13] if ep.g > 0 else q[6]), grip_cmd=float(u[13] if ep.g > 0 else u[6])))
            if writer is not None:
                img = frame['rgb'].copy()
                ev = frame['events']
                if len(ev):
                    img[ev[:, 1].astype(int), ev[:, 0].astype(int)] = np.where(ev[:, 3:4] > 0, [255, 60, 60], [60, 140, 255])
                writer.stdin.write(np.kron(img, np.ones((2, 2, 1), np.uint8)).tobytes())
    result = dict(seed=seed, success=ep.success, reason=ep.reason, lifted=ep.lifted, sim_seconds=ep.t,
                  first_contact=contact_t, wall_seconds=time.time() - t_wall, protocol=protocol,
                  stats={k: (dict(v) if isinstance(v, dict) else v) for k, v in agent.stats.items()})
    if writer is not None:
        writer.stdin.close(); writer.wait()
    if out is not None:
        (out / f'seed_{seed}.json').write_text(json.dumps(dict(result=result, decisions=agent.log, trace=trace), indent=1))
    ep.close()
    return result


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--checkpoint', type=Path, required=True)
    parser.add_argument('--out', type=Path, required=True)
    parser.add_argument('--split', choices=['val', 'test'], default='val',
                        help='val: validation scenes (tuning); test: the held-out test scenes (reporting only)')
    parser.add_argument('--seeds', type=int, nargs='*', help='scene seeds of the split (default: all)')
    parser.add_argument('--limit', type=int, default=10)
    parser.add_argument('--protocol', choices=['sync', 'continuous'], default='sync')
    parser.add_argument('--max-seconds', type=float, default=15.)
    parser.add_argument('--video', action='store_true')
    for f in fields(PlanConfig):
        parser.add_argument('--' + f.name.replace('_', '-'), type=float if f.default is None else type(f.default),
                            default=f.default)
    args = parser.parse_args(argv)
    args.out, args.checkpoint = args.out.resolve(), args.checkpoint.resolve()  # Episode changes cwd
    pc = PlanConfig(**{f.name: getattr(args, f.name) for f in fields(PlanConfig)})
    ck = torch.load(args.checkpoint, map_location='cuda', weights_only=False)
    cfg = ck['cfg']
    model = EventWorldModel(cfg).cuda()
    model.load_state_dict(ck['model'])
    cache = Stats()
    plans = {}
    if args.split == 'val':
        for r in json.loads(MANIFEST.read_text())['trajectories']:
            if r['split'] == 'val':
                plans.setdefault(r['seed'], MANIFEST.parent / r['plan_file'])
    else:
        for r in json.loads(TEST_MANIFEST.read_text())['test_plans']:
            f = TEST_MANIFEST.parent / r['file']
            if hashlib.sha256(f.read_bytes()).hexdigest() != r['sha256']:
                raise SystemExit(f'checksum mismatch: {f}')
            plans[r['seed']] = f
    seeds = args.seeds or sorted(plans)[:args.limit]
    args.out.mkdir(parents=True, exist_ok=True)
    (args.out / 'config.json').write_text(json.dumps(dict(checkpoint=str(args.checkpoint), step=ck['step'],
                                                          split=args.split, protocol=args.protocol, plan=asdict(pc), seeds=seeds,
                                                          max_seconds=args.max_seconds), indent=1))
    results = []
    for seed in seeds:
        res = run_episode(model, cache, cfg, seed, plans[seed], pc, args.protocol, args.max_seconds, args.out, args.video)
        results.append(res)
        print(json.dumps({k: v for k, v in res.items() if k != 'stats'}), flush=True)
    results = [r for r in results if r['reason'] != 'degenerate_initial_success'] + \
        [r for r in results if r['reason'] == 'degenerate_initial_success']
    valid = [r for r in results if r['reason'] != 'degenerate_initial_success']
    summary = dict(episodes=len(valid), excluded_degenerate=len(results) - len(valid), success=sum(r['success'] for r in valid),
                   lifted=sum(r['lifted'] for r in valid),
                   contact=sum(r['first_contact'] is not None for r in valid),
                   reasons={x: sum(r['reason'] == x for r in valid) for x in {r['reason'] for r in valid}})
    (args.out / 'summary.json').write_text(json.dumps(dict(summary=summary, results=results), indent=1))
    print('SUMMARY', json.dumps(summary))


if __name__ == '__main__':
    main()

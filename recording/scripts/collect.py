"""Screen a fresh initialization and record synchronized, calibrated three-view data.

Eligibility uses the native expert and native trajectory-extension screening,
never the learned controller. Test scenes store plans only, never train data.
"""
from pathlib import Path
import argparse, copy, dataclasses, fcntl, hashlib, json, pickle, sys, time
import h5py
import numpy as np

R = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(R))
sys.path.insert(0, str(R / 'scripts'))
from world_model.domino import new_task, drive_state, joint_limits
from world_model.domino import apply_command
from multiview.sensors import Recorder
from multiview.protocol import initialize, after_policy_step
from world_model import control as smoother
from paths import CONFIG


def close(env):
    env.close_env(clear_cache=True)
    env.release_episode_resources()


def collect(seed, split, cfg, out):
    out.mkdir(parents=True, exist_ok=True)
    plans = out / 'plans'
    plans.mkdir(exist_ok=True)
    planpath = plans / f'seed_{seed}.pkl'
    if not planpath.exists():
        env, args = new_task(seed, True)
        try:
            try:
                env.play_once()
            except RuntimeError as exc:
                if 'Failed to generate dynamic trajectory' in str(exc):
                    return {'seed': seed, 'eligible': False, 'reason': str(exc)}
                raise
            if not (env.plan_success and env.check_success()):
                return {'seed': seed, 'eligible': False, 'reason': 'native expert failed'}
            plan = {
                'left_joint_path': copy.deepcopy(env.left_joint_path),
                'right_joint_path': copy.deepcopy(env.right_joint_path),
                'dynamic_motion_info': copy.deepcopy(env._saved_dynamic_motion_info)
            }
            info = plan['dynamic_motion_info']
            if not env._check_extension_avoids_prohibited_areas(
                    info['end_position'], info['trajectory_params'], info['table_bounds']):
                return {
                    'seed': seed,
                    'eligible': False,
                    'reason': 'native extension screening failed'
                }
            with planpath.open('wb') as f:
                pickle.dump(plan, f)
        finally:
            close(env)
    with planpath.open('rb') as f:
        plan = pickle.load(f)
    report = {
        'seed': seed,
        'split': split,
        'eligible': True,
        'plan_sha256': hashlib.sha256(planpath.read_bytes()).hexdigest(),
        'trajectories': []
    }
    if split == 'test':
        return report
    expert = out / f'seed_{seed}_v0.h5'
    if not expert.exists():
        env, args = new_task(seed, False)
        env._loaded_dynamic_motion_info = copy.deepcopy(plan['dynamic_motion_info'])
        env.set_path_lst(
            dict(need_plan=False, left_joint_path=plan['left_joint_path'],
                 right_joint_path=plan['right_joint_path']))
        rec = Recorder(env, cfg['sensor'], expert, seed, 0)
        error = None
        try:
            env.play_once()
        except Exception as exc:
            error = f'{type(exc).__name__}: {exc}'
        finally:
            try:
                if rec.frames:
                    result = rec.close(error)
                else:
                    expert.with_suffix('.empty_capture.json').write_text(
                        json.dumps({
                            'error': error,
                            'seed': seed,
                            'variant': 0
                        }))
            finally:
                close(env)
        if error and not expert.exists():
            raise RuntimeError(f'Expert capture failed before first frame: {error}')
        with h5py.File(expert, 'a') as f:
            f.attrs['proposal_role'] = 'original_expert_world_only'
            f.attrs['expert_start_time'] = float('inf')
            f.attrs['collection_protocol'] = 'native expert execution, physical-clock trajectory'
            f.attrs['collection_error'] = error or ''
        if error:
            raise RuntimeError(f'Expert replay infrastructure error retained at {expert}: {error}')
    with h5py.File(expert, 'r') as f:
        if f.attrs.get('collection_error', ''):
            raise RuntimeError(f'Unresolved collection error in {expert}')
        source = f['commands/effective_start_end_position_velocity'][:, 2:]
        report['trajectories'].append({
            'file': expert.name,
            'seed': seed,
            'variant': 0,
            'split': split,
            'frames': len(f['endpoints/t']),
            'success': bool(f.attrs['native_success']),
            'expert_start_time': float('inf')
        })
    # Two global timing scales, identical across all scenes. They are data
    # collection settings, fixed before learned validation or test results.
    for variant, time_scale in [(1, 1.), (2, 1.2)]:
        path = out / f'seed_{seed}_v{variant}.h5'
        if not path.exists():
            env, args = new_task(seed, False, True)
            state, tracker = initialize(env, plan['dynamic_motion_info'], args)
            rec = Recorder(env, cfg['sensor'], path, seed, variant)
            filtered = drive_state(env.robot).astype(np.float64)
            bounds = joint_limits(env.robot)
            desired_rows = []
            reason = None
            success = False
            capture_error = None
            try:
                for tick in range(
                        int(cfg['evaluation']['max_seconds'] / cfg['sensor']['physics_dt'])):
                    if tick % 24 == 0: env.take_action_cnt += 1
                    index = min(int(tick / time_scale), len(source) - 1)
                    desired = source[index].copy()
                    desired[14:] /= time_scale
                    desired_rows.append(np.r_[tick * .004, desired])
                    command = filtered.copy()
                    filtered = smoother.advance(filtered, desired, .004, bounds)
                    apply_command(env, command)
                    if (tick + 1) % 24 == 0:
                        success, reason = after_policy_step(env, state, tracker)
                        if reason: break
            except Exception as exc:
                capture_error = f'{type(exc).__name__}: {exc}'
                raise
            finally:
                try:
                    if rec.frames:
                        result = rec.close(capture_error or reason or 'time_limit')
                        with h5py.File(path, 'a') as f:
                            f.create_dataset('proposal/desired_time_position_velocity',
                                             data=np.asarray(desired_rows))
                            f.attrs['collection_error'] = capture_error or ''
                            f.attrs['native_success'] = bool(success)
                            f.attrs[
                                'proposal_role'] = 'controller_matched_desired_targets' if success else 'failed_replay_world_only'
                            f.attrs['expert_start_time'] = 0. if success else float('inf')
                            f.attrs[
                                'collection_protocol'] = 'bounded-drive data extension; fixed 96ms physical macro clock; shared 4ms command limiter; not native TOPP execution'
                            f.attrs['native_metrics'] = json.dumps(
                                dataclasses.asdict(
                                    tracker.get_episode_metrics(success, reason, seed)))
                            f.attrs['global_expert_time_scale'] = time_scale
                    else:
                        path.with_suffix('.empty_capture.json').write_text(
                            json.dumps({
                                'error': capture_error,
                                'seed': seed,
                                'variant': variant
                            }))
                finally:
                    close(env)
        with h5py.File(path, 'r') as f:
            report['trajectories'].append({
                'file': path.name,
                'seed': seed,
                'variant': variant,
                'split': split,
                'frames': len(f['endpoints/t']),
                'success': bool(f.attrs['native_success']),
                'proposal_role': f.attrs['proposal_role'],
                'expert_start_time': float(f.attrs['expert_start_time'])
            })
    return report


if __name__ == '__main__':
    p = argparse.ArgumentParser()
    p.add_argument('--seed', type=int, required=True)
    p.add_argument('--split', choices=['train', 'val', 'test'], required=True)
    p.add_argument('--config', default=str(CONFIG))
    p.add_argument('--output', default=str(R / 'data/raw'))
    p.add_argument('--skip-if-locked', action='store_true',
                   help='Return 75 when another collector owns this scene')
    a = p.parse_args()
    out = Path(a.output).resolve()
    cfg = json.loads(Path(a.config).read_text())
    target = out / 'collection'
    target.mkdir(parents=True, exist_ok=True)
    locks = out / 'locks'
    locks.mkdir(exist_ok=True)
    with (locks / f'{a.seed}.lock').open('w') as lock:
        try:
            fcntl.flock(lock, fcntl.LOCK_EX | (fcntl.LOCK_NB if a.skip_if_locked else 0))
        except BlockingIOError:
            sys.exit(75)
        existing = target / f'{a.seed}.json'
        if not existing.exists():
            for partial in sorted(out.glob(f'seed_{a.seed}_v*.h5')):
                try:
                    with h5py.File(partial, 'r') as f:
                        valid = all(k in f for k in [
                            'endpoints/t', 'endpoints/view_rgb',
                            'commands/effective_start_end_position_velocity'
                        ])
                        valid = valid and f.attrs.get(
                            'schema') == 'hierarchical_multiview_v9' and 'proposal_role' in f.attrs
                        valid = valid and not f.attrs.get('collection_error', '')
                except OSError:
                    valid = False
                if not valid:
                    archive = out / 'incomplete_attempts'
                    archive.mkdir(exist_ok=True)
                    destination = archive / f'{partial.stem}.{time.time_ns()}.h5'
                    partial.rename(destination)
                    print(
                        json.dumps({
                            'incomplete_attempt_retained': str(destination),
                            'retry_same_seed': a.seed
                        }), flush=True)
        result = json.loads(existing.read_text()) if existing.exists() else collect(
            a.seed, a.split, cfg, out)
        if result.get('eligible') and result['split'] != a.split:
            raise ValueError('Cannot move a collected seed to another split')
        if not existing.exists():
            temporary = existing.with_suffix('.json.tmp')
            temporary.write_text(json.dumps(result, indent=2))
            temporary.replace(existing)
    print(json.dumps(result), flush=True)

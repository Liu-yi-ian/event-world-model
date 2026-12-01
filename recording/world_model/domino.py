"""Instrument actual DOMINO physics, commands, calibration and sensors.

The upstream scene/robot are delegated to unchanged. Data uses actual qpos/qvel,
not get_*_jointState (which returns drive targets). Rendering is sensor cost.
"""
from pathlib import Path
import copy
import os, sys, json, time, dataclasses
import numpy as np
import h5py
import yaml
from .events import EventSensor, event_grid

R = Path(__file__).resolve().parents[1]
REPO = R / 'external/DOMINO'


def setup_imports():
    os.chdir(REPO)
    sys.path.insert(0, str(REPO))
    sys.path.insert(0, str(REPO / 'script'))
    os.environ.pop('DEBUG', None)


def task_args():
    setup_imports()
    args = yaml.safe_load((REPO / 'task_config/demo_clean_dynamic.yml').read_text())
    embodiments = yaml.safe_load((REPO / 'task_config/_embodiment_config.yml').read_text())
    robot = embodiments['aloha-agilex']['file_path']
    robot_args = yaml.safe_load((Path(robot) / 'config.yml').read_text())
    args.update(task_name='move_can_pot', task_config='demo_clean_dynamic', left_robot_file=robot,
                right_robot_file=robot, left_embodiment_config=robot_args,
                right_embodiment_config=robot_args, dual_arm_embodied=True,
                embodiment_name='aloha-agilex', save_data=False, save_freq=None, render_freq=0,
                eval_video_save_dir=None)
    return args


def new_task(seed, plan=False, eval_mode=False):
    args = task_args()
    from envs.move_can_pot import move_can_pot
    env = move_can_pot()
    args.update(need_plan=plan, eval_mode=eval_mode)
    try:
        env.setup_demo(now_ep_num=0, seed=seed, **copy.deepcopy(args))
    except Exception:
        try:
            env.close_env(clear_cache=True)
            env.release_episode_resources()
        except Exception:
            pass
        raise
    return env, args


def measured_state(robot):
    positions = []
    velocities = []
    for arm in ('left', 'right'):
        entity = getattr(robot, arm + '_entity')
        joints = entity.get_active_joints()
        qp = entity.get_qpos()
        qv = entity.get_qvel()
        ids = [joints.index(j) for j in getattr(robot, arm + '_arm_joints')]
        positions.extend(qp[ids])
        velocities.extend(qv[ids])
        grip = getattr(robot, arm + '_gripper')
        scale = getattr(robot, arm + '_gripper_scale')
        index = joints.index(grip[0][0])
        multiplier = grip[0][1]
        offset = grip[0][2]
        span = scale[1] - scale[0]
        positions.append(float(np.clip(((qp[index] - offset) / multiplier - scale[0]) / span, 0,
                                       1)))
        velocities.append(float(qv[index] / multiplier / span))
    return np.asarray(positions + velocities, np.float32)


def drive_state(robot):
    p = []
    v = []
    for arm in ('left', 'right'):
        for joint in getattr(robot, arm + '_arm_joints'):
            p.append(float(joint.get_drive_target()[0]))
            v.append(float(joint.get_drive_velocity_target()[0]))
        grip = getattr(robot, arm + '_gripper')[0]
        scale = getattr(robot, arm + '_gripper_scale')
        span = scale[1] - scale[0]
        p.append(float(((grip[0].get_drive_target()[0] - grip[2]) / grip[1] - scale[0]) / span))
        v.append(float(grip[0].get_drive_velocity_target()[0] / grip[1] / span))
    return np.asarray(p + v, np.float32)


def joint_limits(robot):
    limits = []
    for arm in ('left', 'right'):
        entity = getattr(robot, arm + '_entity')
        active = entity.get_active_joints()
        bounds = entity.get_qlimits()
        limits.extend(bounds[active.index(joint)].tolist()
                      for joint in getattr(robot, arm + '_arm_joints'))
        limits.append([0., 1.])
    return np.asarray(limits, np.float32)


class SensorRig:

    def __init__(self, env, cfg):
        self.env = env
        self.cfg = cfg
        head = env.cameras.static_camera_list[env.cameras.static_camera_name.index('head_camera')]
        self.camera = env.scene.add_camera('research_head_rgbd_event', cfg['width'], cfg['height'],
                                           head.fovy, .1, 100.)
        self.camera.entity.set_pose(head.entity.get_pose())
        self.events = EventSensor(cfg['contrast_positive'], cfg['contrast_negative'])
        self.calibration = {
            'intrinsic_cv': self.camera.get_intrinsic_matrix().tolist(),
            'extrinsic_cv': self.camera.get_extrinsic_matrix().tolist(),
            'cam2world_gl': self.camera.get_model_matrix().tolist(),
            'depth': 'metres; positive camera optical Z = -Position[...,2]',
            'event_alignment': 'same optical centre, intrinsic matrix and resolution as research RGB-D',
            'render_dt': cfg['physics_dt'],
            'event_time_interpolation': 'linear log intensity between rendered physics endpoints',
            'sensor_config': cfg
        }

    def capture(self, t):
        self.env._update_render()
        self.camera.take_picture()
        color = self.camera.get_picture('Color')
        rgb = (np.clip(color[..., :3], 0, 1) * 255).astype(np.uint8)
        position = self.camera.get_picture('Position')
        depth = -position[..., 2]
        valid = np.isfinite(depth) & (depth > .1) & (depth < 10) & (color[..., 3] > 0)
        depth = np.where(valid, depth, 0).astype(np.float32)
        events = self.events.push(rgb, t)
        result = {'rgb': rgb, 'depth': depth, 'valid': valid, 'events': events, 't': t}
        return result


def get_labels(env, tracker):
    tracker.on_step()
    # The expert and evaluation replay initialize different DOMINO internals.
    # Keep the task's initial height explicitly rather than relying on the
    # expert-only _dynamic_initial_z field. Never use a future outcome here.
    state = getattr(env, '_research_label_state', None)
    if state is None:
        initial = getattr(env, '_dynamic_initial_z', None)
        initial = float(env.can.get_pose().p[2]) if initial is None else float(initial)
        state = {'start_z': initial, 'threshold': .03, 'ever_lifted': False}
        env._research_label_state = state
    lift = bool(float(env.can.get_pose().p[2]) - state['start_z'] > state['threshold'])
    state['ever_lifted'] |= lift
    success = bool(env.check_success()) and bool(state['ever_lifted'])
    progress = float(tracker.compute_route_completion(success)) / 100.
    contact = bool(env.check_gripper_contact_dynamic_object())
    return np.array([progress, float(contact), float(lift), float(success)], np.float32)


class StepProxy:

    def __init__(self, scene, recorder):
        self.scene = scene
        self.recorder = recorder

    def __getattr__(self, name):
        return getattr(self.scene, name)

    def step(self):
        self.recorder.before_step()
        self.scene.step()
        self.recorder.after_step()


class Recorder:

    def __init__(self, env, cfg, path, seed, variant, rig_factory=SensorRig):
        from eval_metrics import EvalMetricsTracker
        self.env = env
        self.cfg = cfg
        self.path = Path(path)
        self.seed = seed
        self.variant = variant
        self.rig = rig_factory(env, cfg)
        self.clock = 0.
        self.tick = 0
        self.started = False
        self.tracker = EvalMetricsTracker(env, {'use_dynamic': True})
        self.tracker.on_episode_start()
        env._eval_target_actor = env.can
        self.real_scene = env.scene
        self.state_rows = []
        self.command_rows = []
        self.issue_rows = []
        self.frames = []
        self.events = []
        self.pending_events = []
        self.window_start = 0.
        self.window_commands = []
        self.render_seconds = 0.
        self.originals = {}
        for method in ('set_arm_joints', 'set_gripper'):
            self.originals[method] = getattr(env.robot, method)

        def arm_command(position, velocity, arm_tag):
            pos = np.array(position, copy=True)
            vel = np.array(velocity, copy=True)
            self.originals['set_arm_joints'](pos, vel, arm_tag)
            self.issue_rows.append(
                [self.clock, 0 if arm_tag == 'left' else 1, 0, *pos.tolist(), *vel.tolist()])

        def grip_command(gripper_val, arm_tag, gripper_eps=.1):
            value = gripper_val
            self.originals['set_gripper'](value, arm_tag, gripper_eps)
            self.issue_rows.append(
                [self.clock, 0 if arm_tag == 'left' else 1, 1,
                 float(value),
                 float(gripper_eps)] + [0.] * 10)

        env.robot.set_arm_joints = arm_command
        env.robot.set_gripper = grip_command
        env.scene = StepProxy(self.real_scene, self)

    def before_step(self):
        if not self.started:
            self.started = True
            shot = self.rig.capture(0, True)
            self.frames.append(self.frame(shot, np.zeros((8, 12, 16), np.float32)))
        q = measured_state(self.env.robot)
        u = drive_state(self.env.robot)
        self.state_rows.append(
            np.concatenate((np.array([self.clock], np.float64), q.astype(np.float64))))
        self.command_rows.append(
            np.concatenate((np.array([self.clock, self.clock + self.cfg['physics_dt']],
                                     np.float64), u.astype(np.float64))))
        self.window_commands.append(u)

    def frame(self, shot, grid):
        return {
            't': self.clock,
            'rgb': shot['rgb'],
            'depth': shot['depth'].astype(np.float16),
            'valid': shot['valid'],
            'left_rgb': shot.get('left_rgb'),
            'right_rgb': shot.get('right_rgb'),
            'q': measured_state(self.env.robot),
            'grid': grid,
            'command': drive_state(self.env.robot),
            'labels': get_labels(self.env, self.tracker),
            'target_pose': self.env.can.get_pose().p.copy(),
            'action_stats': np.concatenate((self.window_commands[0], self.window_commands[-1],
                                            np.mean(self.window_commands, 0)))
            if self.window_commands else np.tile(drive_state(self.env.robot), 3)
        }

    def after_step(self):
        self.tick += 1
        self.clock = round(self.tick * self.cfg['physics_dt'], 9)
        endpoint = self.tick % round(self.cfg['event_window'] / self.cfg['physics_dt']) == 0
        start = time.perf_counter()
        shot = self.rig.capture(self.clock, endpoint)
        self.render_seconds += time.perf_counter() - start
        self.events.append(shot['events'])
        self.pending_events.append(shot['events'])
        if endpoint:
            events = np.concatenate(self.pending_events) if self.pending_events else np.empty(
                (0, 4))
            grid = event_grid(events, self.window_start, self.clock, self.cfg['width'],
                              self.cfg['height'])
            self.frames.append(self.frame(shot, grid))
            self.pending_events = [events[events[:, 2] >= self.clock]]
            self.window_start = self.clock
            self.window_commands = []
            if len(self.frames) % 200 == 0:
                print(
                    f'capture seed={self.seed} variant={self.variant} frames={len(self.frames)} t={self.clock:.3f}',
                    flush=True)

    def close(self, error=None):
        self.env.scene = self.real_scene
        for name, method in self.originals.items():
            setattr(self.env.robot, name, method)
        self.path.parent.mkdir(parents=True, exist_ok=True)
        success = bool(self.env.check_success())
        metrics = dataclasses.asdict(
            self.tracker.get_episode_metrics(success, error, seed=self.seed))
        with h5py.File(self.path, 'w') as f:
            f.attrs['schema'] = 'hierarchical_multiview_v9'
            f.attrs['label_schema'] = 'grasp_state_v11'
            f.attrs['label_initial_z'] = self.env._research_label_state['start_z']
            f.attrs['label_lift_threshold'] = self.env._research_label_state['threshold']
            f.attrs['seed'] = self.seed
            f.attrs['variant'] = self.variant
            f.attrs['split_group'] = f'init_{self.seed}'
            f.attrs['native_success'] = success
            f.attrs['termination'] = error or ('native_success' if success else
                                               'expert_script_ended_without_success')
            f.attrs['calibration'] = json.dumps(self.rig.calibration)
            f.attrs['metrics'] = json.dumps(metrics)
            f.attrs['task'] = 'move_can_pot'
            f.attrs['task_condition'] = 1. if str(self.env.arm_tag) == 'right' else -1.
            f.attrs[
                'command_units'] = 'arm position rad, velocity rad/s; grippers normalized and normalized/s'
            f.attrs[
                'time_origin'] = 'first actual execution physics step after setup; no planning dry run'
            f.attrs['render_seconds'] = self.render_seconds
            f.attrs['clock_dt'] = self.cfg['physics_dt']
            f.attrs[
                'online_rgbd_note'] = 'dense frames are target-only endpoints; online availability must use a sensor request schedule'
            for key in self.frames[0]:
                array = np.asarray([row[key] for row in self.frames])
                f.create_dataset('endpoints/' + key, data=array, compression='gzip',
                                 compression_opts=1)
            f.create_dataset('measurements/t_qpos_qvel', data=np.asarray(self.state_rows))
            f.create_dataset('commands/effective_start_end_position_velocity',
                             data=np.asarray(self.command_rows))
            f.create_dataset('commands/send_time_arm_kind_payload',
                             data=np.asarray(self.issue_rows).reshape(-1, 15))
            ev = np.concatenate(self.events) if self.events else np.empty((0, 4))
            f.create_dataset('events/xy', data=ev[:, :2].astype(np.uint16), compression='gzip',
                             compression_opts=1)
            f.create_dataset('events/t', data=ev[:, 2], compression='gzip', compression_opts=1)
            f.create_dataset('events/p', data=ev[:, 3].astype(np.int8), compression='gzip',
                             compression_opts=1)
            availability = np.ceil(
                (ev[:, 2] - 1e-10) /
                self.cfg['physics_dt']) * self.cfg['physics_dt'] + self.cfg['event_delay']
            f.create_dataset('events/arrival', data=availability, compression='gzip',
                             compression_opts=1)
        return {
            'path': str(self.path),
            'seed': self.seed,
            'variant': self.variant,
            'frames': len(self.frames),
            'events': len(ev),
            'duration': self.clock,
            'success': success,
            'metrics': metrics,
            'error': error
        }


def apply_command(env, u):
    env.robot.set_arm_joints(u[:6], u[14:20], 'left')
    env.robot.set_gripper(u[6], 'left')
    env.robot.set_arm_joints(u[7:13], u[21:27], 'right')
    env.robot.set_gripper(u[13], 'right')
    env._update_kinematic_tasks()
    env.scene.step()

"""DOMINO move_can_pot episode: recorded sensor suite, 4 ms joint control, native task checks.

Sensors match the training data: a 128x96 RGB-D camera at the head-camera pose (same fovy),
rendered every 4 ms physics step; events are log-intensity threshold crossings (C=0.2) with
linearly interpolated timestamps between renders (ESIM principle). Measured joint state uses the
articulation qpos/qvel (not drive targets), with grippers normalised to [0, 1].
Task checks follow DOMINO's evaluator: contact stops the dynamic object, leaving the bounds
fails, success requires the native check plus a 3 cm lift of the can.
"""
import copy
import os
import pickle
import sys
import numpy as np
import yaml
from . import RESEARCH

DOMINO = RESEARCH / 'external/DOMINO'
DT = .004
MACRO_STEPS = 24  # 96 ms physical policy clock for the dynamic object


class EventCamera:

    def __init__(self, positive=.2, negative=.2):
        self.c = (positive, negative)
        self.ref = self.prev = self.prev_t = None

    def push(self, rgb, t):
        log = np.log(np.maximum((rgb.astype(np.float32) @ np.array([.299, .587, .114], np.float32)) / 255., 1e-3))
        if self.ref is None:
            self.ref, self.prev, self.prev_t = log.copy(), log, t
            return np.empty((0, 4))
        rows = []
        for pol, c in ((1, self.c[0]), (-1, self.c[1])):
            n = np.floor(np.maximum(pol * (log - self.ref), 0) / c).astype(int)
            for level in range(1, int(n.max(initial=0)) + 1):
                y, x = np.nonzero(n >= level)
                cross = self.ref[y, x] + pol * c * level
                den = log[y, x] - self.prev[y, x]
                frac = np.clip((cross - self.prev[y, x]) / np.where(abs(den) > 1e-8, den, 1), 0, 1)
                rows.append(np.column_stack((x, y, self.prev_t + frac * (t - self.prev_t), np.full(len(x), pol))))
            self.ref += pol * c * n
        self.prev, self.prev_t = log, t
        if not rows:
            return np.empty((0, 4))
        ev = np.concatenate(rows)
        return ev[np.argsort(ev[:, 2], kind='stable')]


def task_args():
    args = yaml.safe_load((DOMINO / 'task_config/demo_clean_dynamic.yml').read_text())
    embodiments = yaml.safe_load((DOMINO / 'task_config/_embodiment_config.yml').read_text())
    robot = embodiments['aloha-agilex']['file_path']
    robot_args = yaml.safe_load(((DOMINO / robot) if not os.path.isabs(robot) else
                                 __import__('pathlib').Path(robot)).joinpath('config.yml').read_text())
    camera = yaml.safe_load((DOMINO / 'task_config/_camera_config.yml').read_text())['D435']
    args.update(task_name='move_can_pot', task_config='demo_clean_dynamic', left_robot_file=robot,
                right_robot_file=robot, left_embodiment_config=robot_args, right_embodiment_config=robot_args,
                dual_arm_embodied=True, embodiment_name='aloha-agilex', save_data=False, save_freq=None,
                render_freq=0, eval_video_save_dir=None, eval_mode=True, need_plan=False,
                head_camera_h=camera['h'], head_camera_w=camera['w'])
    return args


class Episode:

    def __init__(self, seed, plan_file, max_seconds=15.):
        os.chdir(DOMINO)
        for p in (str(DOMINO), str(DOMINO / 'script')):
            if p not in sys.path:
                sys.path.insert(0, p)
        from envs.move_can_pot import move_can_pot
        self.env = move_can_pot()
        self.env.setup_demo(now_ep_num=0, seed=seed, is_test=True, **copy.deepcopy(task_args()))
        with open(plan_file, 'rb') as f:
            self.env._saved_dynamic_motion_info = pickle.load(f)['dynamic_motion_info']
        if not self.env.init_dynamic_motion_for_eval():
            raise RuntimeError(f'dynamic motion initialisation failed for seed {seed}')
        head = self.env.cameras.static_camera_list[self.env.cameras.static_camera_name.index('head_camera')]
        self.camera = self.env.scene.add_camera('ewm_head', 128, 96, head.fovy, .1, 100.)
        self.camera.entity.set_pose(head.entity.get_pose())
        self.wrist_source = getattr(self.env.cameras, ('right' if self.env.arm_tag == 'right' else 'left') + '_camera')
        self.wrist_camera = self.env.scene.add_camera('ewm_wrist', 128, 96, self.wrist_source.fovy, .1, 100.)
        self.wrist_camera.entity.set_pose(self.wrist_source.entity.get_pose())
        self.events = EventCamera()
        self.t, self.max_seconds = 0., max_seconds
        self.start_z = float(self.env.can.get_pose().p[2])
        self.lifted = self.done = self.success = False
        self.reason = None
        self.g = 1. if self.env.arm_tag == 'right' else -1.
        from eval_metrics import EvalMetricsTracker
        self.tracker = EvalMetricsTracker(self.env, dict(use_dynamic=True))
        self.tracker.on_episode_start()
        self.frame = self.render()

    # ------------------------------------------------------------------ sensing
    def render(self):
        self.env._update_render()
        self.camera.take_picture()
        color = self.camera.get_picture('Color')
        rgb = (np.clip(color[..., :3], 0, 1) * 255).astype(np.uint8)
        depth = -self.camera.get_picture('Position')[..., 2]
        valid = np.isfinite(depth) & (depth > .1) & (depth < 10) & (color[..., 3] > 0)
        ev = self.events.push(rgb, self.t)
        return dict(t=self.t, rgb=rgb, depth=np.where(valid, depth, 0).astype(np.float32), valid=valid, events=ev)

    def render_wrist(self):
        """Active-arm wrist RGB-D at the current state (rendered only at RGB-D acquisitions)."""
        self.wrist_camera.entity.set_pose(self.wrist_source.entity.get_pose())
        self.env.scene.update_render()
        self.wrist_camera.take_picture()
        color = self.wrist_camera.get_picture('Color')
        rgb = (np.clip(color[..., :3], 0, 1) * 255).astype(np.uint8)
        depth = -self.wrist_camera.get_picture('Position')[..., 2]
        valid = np.isfinite(depth) & (depth > .1) & (depth < 10) & (color[..., 3] > 0)
        return dict(rgb=rgb, depth=np.where(valid, depth, 0).astype(np.float32), valid=valid)

    def measured_q(self):
        robot, pos, vel = self.env.robot, [], []
        for arm in ('left', 'right'):
            entity = getattr(robot, arm + '_entity')
            joints = entity.get_active_joints()
            qp, qv = entity.get_qpos(), entity.get_qvel()
            ids = [joints.index(j) for j in getattr(robot, arm + '_arm_joints')]
            pos.extend(qp[ids]); vel.extend(qv[ids])
            grip, scale = getattr(robot, arm + '_gripper')[0], getattr(robot, arm + '_gripper_scale')
            index, span = joints.index(grip[0]), scale[1] - scale[0]
            pos.append(float(np.clip(((qp[index] - grip[2]) / grip[1] - scale[0]) / span, 0, 1)))
            vel.append(float(qv[index] / grip[1] / span))
        return np.asarray(pos + vel, np.float32)

    def joint_limits(self):
        out = []
        for arm in ('left', 'right'):
            entity = getattr(self.env.robot, arm + '_entity')
            active, bounds = entity.get_active_joints(), entity.get_qlimits()
            out.extend(bounds[active.index(j)].tolist() for j in getattr(self.env.robot, arm + '_arm_joints'))
            out.append([0., 1.])
        return np.asarray(out, np.float32)

    # ------------------------------------------------------------------ acting
    def step(self, position, velocity):
        """Apply one 4 ms joint command (14 positions, 14 velocities), advance physics, render.

        DOMINO's evaluation moves the dynamic object a fixed displacement per policy step
        (take_action_cnt). As in the recorded data, that counter advances on a 96 ms physical
        clock, so the target keeps moving in physical time regardless of inference time.
        """
        self.n_steps = getattr(self, 'n_steps', 0)
        if self.n_steps and self.n_steps % MACRO_STEPS == 0:
            self.env.take_action_cnt += 1
        self.n_steps += 1
        robot = self.env.robot
        robot.set_arm_joints(position[:6], velocity[:6], 'left')
        robot.set_gripper(position[6], 'left')
        robot.set_arm_joints(position[7:13], velocity[7:13], 'right')
        robot.set_gripper(position[13], 'right')
        self.env._update_kinematic_tasks()
        self.env.scene.step()
        self.t = round(self.t + DT, 6)
        self.frame = self.render()
        self._checks()
        return self.frame

    def _checks(self):
        env = self.env
        if env.check_gripper_contact_dynamic_object():
            env.stop_dynamic_object_motion()
        if float(env.can.get_pose().p[2]) - self.start_z > .03:
            self.lifted = True
        if not getattr(env, '_dynamic_object_stopped', False) and not env.check_dynamic_object_boundary():
            self.done, self.reason = True, 'out_of_bounds'
        elif env.check_success():
            self.done, self.success = True, self.lifted
            self.reason = 'success' if self.lifted else 'object_not_lifted'
        elif self.t >= self.max_seconds - 1e-9:
            self.done, self.reason = True, 'time_limit'

    def labels(self):
        """[progress, contact, lift, success] exactly as recorded in the training data (per 12 ms)."""
        self.tracker.on_step()
        progress = float(self.tracker.compute_route_completion(self.success)) / 100.
        return np.array([progress, float(self.contact()), float(float(self.env.can.get_pose().p[2])
                         - self.start_z > .03), float(self.success)], np.float32)

    def drive_state(self):
        """Effective joint drive targets after the command (what the training data records)."""
        p, v = [], []
        for arm in ('left', 'right'):
            for joint in getattr(self.env.robot, arm + '_arm_joints'):
                p.append(float(joint.get_drive_target()[0]))
                v.append(float(joint.get_drive_velocity_target()[0]))
            grip, scale = getattr(self.env.robot, arm + '_gripper')[0], getattr(self.env.robot, arm + '_gripper_scale')
            span = scale[1] - scale[0]
            p.append(float(((grip[0].get_drive_target()[0] - grip[2]) / grip[1] - scale[0]) / span))
            v.append(float(grip[0].get_drive_velocity_target()[0] / grip[1] / span))
        return np.asarray(p + v, np.float32)

    def contact(self):
        return bool(self.env.check_gripper_contact_dynamic_object())

    def close(self):
        try:
            self.env.close_env(clear_cache=True)
            self.env.release_episode_resources()
        except Exception:
            pass

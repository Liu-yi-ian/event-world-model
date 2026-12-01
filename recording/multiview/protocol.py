"""Use DOMINO's actual evaluation motion and failure checks.

Success geometry is delegated to env.check_success. The official lifted-object
guard, contact stop, workspace boundary and failure termination are retained.
"""
import copy


def initialize(env, info, args):
    from eval_metrics import EvalMetricsTracker
    env._saved_dynamic_motion_info = copy.deepcopy(info)
    if not env.init_dynamic_motion_for_eval():
        raise RuntimeError('Official dynamic-motion eligibility check failed')
    config = env.get_dynamic_motion_config()
    actor = config.get('check_z_actor', config['target_actor'])
    state = {
        'actor': actor,
        'start_z': float(actor.get_pose().p[2]),
        'threshold': config.get('check_z_threshold'),
        'lifted': False,
        'stop_on_contact': config.get('stop_on_contact', True)
    }
    env._research_label_state = {
        'start_z': state['start_z'],
        'threshold': float(state['threshold'] or .03),
        'ever_lifted': False
    }
    # setup_demo's native eval state has first_grasp_succeeded=True. Do not
    # replace this with an expert-controller flag; the external lift guard
    # handles observed lifting just as eval_policy.py does.
    tracker = EvalMetricsTracker(env, args)
    tracker.on_episode_start()
    env._metrics_tracker = tracker
    return state, tracker


def after_policy_step(env, state, tracker):
    tracker.on_step()
    if state['threshold'] is not None:
        state['lifted'] |= float(
            state['actor'].get_pose().p[2]) - state['start_z'] > state['threshold']
    if env.check_success():
        if state['threshold'] is not None and not state['lifted']:
            return False, 'object_not_lifted'
        return True, 'native_success'
    if state['stop_on_contact'] and env.check_gripper_contact_dynamic_object():
        env.stop_dynamic_object_motion()
    if not getattr(env, '_dynamic_object_stopped',
                   False) and not env.check_dynamic_object_boundary():
        tracker.record_out_of_bounds()
        return False, 'out_of_bounds'
    if env.eval_fail:
        return False, 'eval_fail'
    if env.take_action_cnt >= env.step_lim:
        return False, 'step_limit'
    return False, None

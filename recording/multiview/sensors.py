"""Synchronous three-camera RGB-D; high-rate events use the head camera.

Wrist extrinsics are measured at acquisition, never copied from a later frame.
The renderer's wrist depth is an explicit simulated sensor, not a target mask.
"""
import json
import numpy as np
from world_model.domino import SensorRig as HeadRig, Recorder as BaseRecorder

VIEWS = ('head', 'left', 'right')


class SensorRig(HeadRig):

    def __init__(self, env, cfg):
        super().__init__(env, cfg)
        self.wrists = {}
        for arm in VIEWS[1:]:
            source = getattr(env.cameras, arm + '_camera')
            camera = env.scene.add_camera('world_model_' + arm, cfg['width'], cfg['height'],
                                          source.fovy, .1, 100.)
            camera.entity.set_pose(source.entity.get_pose())
            self.wrists[arm] = camera
        self.calibration.update(
            views=list(VIEWS), wrist_depth='simulated optical-Z sensor',
            extrinsics='world-to-camera CV, recorded at every RGB-D acquisition',
            event_views=['head'])

    def capture(self, t, wrists=False):
        shot = super().capture(t)
        if not wrists:
            return shot
        cameras = [self.camera]
        for arm, camera in self.wrists.items():
            camera.entity.set_pose(getattr(self.env.cameras, arm + '_camera').entity.get_pose())
            cameras.append(camera)
        self.env.scene.update_render()
        rgb, depth, valid, intrinsics, extrinsics = [], [], [], [], []
        for name, camera in zip(VIEWS, cameras):
            if name == 'head':
                im, dep, mask = shot['rgb'], shot['depth'], shot['valid']
            else:
                camera.take_picture()
                color = camera.get_picture('Color')
                im = (np.clip(color[..., :3], 0, 1) * 255).astype(np.uint8)
                dep = -camera.get_picture('Position')[..., 2]
                mask = np.isfinite(dep) & (dep > .1) & (dep < 10) & (color[..., 3] > 0)
                dep = np.where(mask, dep, 0).astype(np.float32)
                shot[name + '_rgb'] = im
            rgb.append(im)
            depth.append(dep)
            valid.append(mask)
            intrinsics.append(camera.get_intrinsic_matrix())
            extrinsics.append(camera.get_extrinsic_matrix())
        shot.update(view_rgb=np.stack(rgb), view_depth=np.stack(depth), view_valid=np.stack(valid),
                    view_intrinsics=np.stack(intrinsics), view_extrinsics=np.stack(extrinsics),
                    view_times=np.full(3, t, np.float64))
        return shot


class Recorder(BaseRecorder):

    def __init__(self, env, cfg, path, seed, variant):
        super().__init__(env, cfg, path, seed, variant, rig_factory=SensorRig)

    def frame(self, shot, grid):
        row = super().frame(shot, grid)
        for key in ('view_rgb', 'view_depth', 'view_valid', 'view_intrinsics', 'view_extrinsics',
                    'view_times'):
            row[key] = shot[key].astype(np.float16) if key == 'view_depth' else shot[key]
        return row

    def close(self, error=None):
        import h5py
        result = super().close(error)
        with h5py.File(self.path, 'a') as f:
            f.attrs['schema'] = 'hierarchical_multiview_v9'
            f.attrs['views'] = json.dumps(VIEWS)
            f.attrs['event_views'] = json.dumps(['head'])
        return result

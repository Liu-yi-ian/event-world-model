"""Derived labels preserve immutable sensor records and mask unrecoverable progress."""
import numpy as np

SCHEMA = 'grasp_state_v11'


def repair_labels(raw, positions, initial_z, threshold=.03):
    labels = np.array(raw, dtype=np.float32, copy=True)
    if labels.ndim != 2 or labels.shape[1] != 4:
        raise ValueError('Expected progress/contact/lift/success')
    if not np.isfinite(labels).all() or not np.isfinite(positions).all():
        raise ValueError('Nonfinite labels/poses')
    lift = np.asarray(positions)[:, 2] - float(initial_z) > threshold
    ever = np.maximum.accumulate(lift)
    premature = (labels[:, 3] > .5) & ~ever
    mask = np.ones_like(labels, dtype=np.float32)
    # compute_route_completion(raw_success=True) may have forced progress=1.
    # The missing non-success score cannot be recovered from xyz alone.
    mask[premature, 0] = 0
    labels[:, 2] = lift
    labels[:, 3] = (labels[:, 3] > .5) & ever
    return labels, mask, {
        'lift_changed_frames': int(np.count_nonzero(labels[:, 2] != raw[:, 2])),
        'success_corrected_frames': int(premature.sum()),
        'unknown_progress_frames': int(premature.sum()),
        'ever_lifted': bool(ever.any())
    }

"""Event-assisted hierarchical world model on LeWorldModel and DOMINO."""
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
RESEARCH = ROOT / 'research'
LEWM_WEIGHTS = RESEARCH / 'data/lewm_native_cube/model/weights.pt'
MANIFEST = RESEARCH / 'data/hierarchical_multiview_v11_full/manifest.json'
TEST_MANIFEST = RESEARCH / 'data/hierarchical_multiview_v9/manifest.json'   # held-out test scenes
CACHE = RESEARCH / 'data/ewm/expert'           # expert cache (ewm.cache)
PERTURBED = RESEARCH / 'data/ewm/perturbed'   # controlled-perturbation cache (ewm.collect, ewm.wrist_replay)

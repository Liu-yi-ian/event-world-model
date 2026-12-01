"""Maintained entry points; immutable experiment inputs keep their original paths."""
from pathlib import Path

ROOT = Path(__file__).resolve().parent
CONFIG = ROOT / 'configs/model.json'
DATASET = ROOT / 'data/hierarchical_multiview_v11_full/manifest.json'
RESULTS = ROOT / 'results/current'
CHECKS = RESULTS / 'behavior_checks.json'

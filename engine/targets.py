"""
Additional docking targets beyond the original EGFR set.

Registers COX-2 target into the docking module's TARGETS dict.
Import this module before docking to make COX-2 available.
"""

from pathlib import Path
from .docking import TargetConfig, TARGETS, TARGET_GROUPS

TARGETS_DIR = Path(__file__).parent.parent / 'data' / 'targets'

# COX-2 (cyclooxygenase-2) — anti-inflammatory drug target
# PDB: 3LN1 (celecoxib complex, chain A)
# Celecoxib binding site center from co-crystallized ligand
TARGETS['COX2'] = TargetConfig(
    name='COX-2 (celecoxib site)',
    pdb_path=str(TARGETS_DIR / '3LN1.pdb'),
    pdbqt_path=str(TARGETS_DIR / '3LN1_receptor.pdbqt'),
    center_x=31.0, center_y=-22.3, center_z=-16.5,
    size_x=22, size_y=22, size_z=22,
)

TARGET_GROUPS['COX2'] = ['COX2']

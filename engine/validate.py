"""
Publication validation pipeline.

1. Multi-seed resistance-proof RL (5 seeds, report statistics)
2. Two-stage RL: C797S-first → EGFR_all broadening
3. Cross-validation with smina docking engine
4. Aggregate results with confidence intervals
"""

import json
import os
import subprocess
import tempfile
import time
from pathlib import Path

import numpy as np
from rdkit import Chem, RDLogger
from rdkit.Chem import AllChem

RDLogger.logger().setLevel(RDLogger.ERROR)

from .properties import compute_properties, sa_score_normalized
from .docking import dock_multi, TARGETS, TARGET_GROUPS

DATA_DIR = Path(__file__).parent.parent / 'data'
SMINA_BIN = str(DATA_DIR / 'smina')
TARGETS_DIR = DATA_DIR / 'targets'


# ---------------------------------------------------------------------------
# Smina cross-validation
# ---------------------------------------------------------------------------

def dock_smina(mol, target_name: str, exhaustiveness: int = 8,
               timeout: int = 60) -> float:
    """Dock a molecule using smina (Vina fork with improved scoring).

    Returns affinity in kcal/mol, or 0.0 on failure.
    """
    if target_name not in TARGETS:
        return 0.0

    target = TARGETS[target_name]

    try:
        from meeko import MoleculePreparation, PDBQTWriterLegacy

        mol_h = Chem.AddHs(mol)
        result = AllChem.EmbedMolecule(mol_h, AllChem.ETKDGv3())
        if result == -1:
            return 0.0
        AllChem.MMFFOptimizeMolecule(mol_h, maxIters=200)

        preparator = MoleculePreparation()
        mol_setups = preparator.prepare(mol_h)
        if not mol_setups:
            return 0.0
        pdbqt_string, is_ok, error = PDBQTWriterLegacy.write_string(mol_setups[0])
        if not is_ok:
            return 0.0
    except Exception:
        return 0.0

    with tempfile.NamedTemporaryFile(suffix='.pdbqt', mode='w', delete=False) as f:
        f.write(pdbqt_string)
        ligand_path = f.name

    try:
        cmd = [
            SMINA_BIN,
            '--receptor', target.pdbqt_path,
            '--ligand', ligand_path,
            '--center_x', str(target.center_x),
            '--center_y', str(target.center_y),
            '--center_z', str(target.center_z),
            '--size_x', str(target.size_x),
            '--size_y', str(target.size_y),
            '--size_z', str(target.size_z),
            '--exhaustiveness', str(exhaustiveness),
            '--num_modes', '1',
        ]
        result = subprocess.run(cmd, capture_output=True, text=True, timeout=timeout)

        # Parse smina output: look for lines like "1       -6.1       0.000      0.000"
        in_results = False
        for line in result.stdout.split('\n'):
            if '-----+----' in line:
                in_results = True
                continue
            if in_results:
                parts = line.split()
                if len(parts) >= 2:
                    try:
                        mode = int(parts[0])
                        affinity = float(parts[1])
                        if affinity < 0:  # valid binding affinity is negative
                            return affinity
                    except (ValueError, IndexError):
                        continue
    except Exception:
        pass
    finally:
        os.unlink(ligand_path)

    return 0.0


def cross_validate_molecule(smiles: str, exhaustiveness: int = 16) -> dict:
    """Dock a molecule with both Vina and smina against all 3 EGFR variants."""
    mol = Chem.MolFromSmiles(smiles)
    if mol is None:
        return {'error': 'invalid SMILES'}

    props = compute_properties(mol)
    result = {
        'smiles': smiles,
        'qed': round(props.qed, 3),
        'sa': round(props.sa_score, 2),
        'mw': round(props.mw, 0),
        'lipinski': props.lipinski_violations,
        'vina': {},
        'smina': {},
    }

    for target in ['EGFR', 'EGFR_T790M', 'EGFR_C797S']:
        # Vina
        from .docking import dock
        vina_result = dock(mol, target, exhaustiveness=exhaustiveness, timeout=60)
        result['vina'][target] = round(vina_result.affinity_kcal, 1) if vina_result.success else None

        # Smina
        smina_aff = dock_smina(mol, target, exhaustiveness=exhaustiveness, timeout=60)
        result['smina'][target] = round(smina_aff, 1) if smina_aff != 0.0 else None

    # Worst-case for each engine
    vina_vals = [v for v in result['vina'].values() if v is not None]
    smina_vals = [v for v in result['smina'].values() if v is not None]
    result['vina_worst'] = max(vina_vals) if vina_vals else None
    result['smina_worst'] = max(smina_vals) if smina_vals else None

    return result


def cross_validate_top_molecules(molecules: list, exhaustiveness: int = 16):
    """Cross-validate a list of (smiles, description) tuples."""
    print(f"Cross-validating {len(molecules)} molecules (exhaust={exhaustiveness})")
    print(f"{'='*80}")

    results = []
    for smi, desc in molecules:
        print(f"\n{desc}: {smi}")
        r = cross_validate_molecule(smi, exhaustiveness)
        results.append(r)

        if 'error' not in r:
            print(f"  QED={r['qed']}, MW={r['mw']}, Lipinski={r['lipinski']}")
            for engine in ['vina', 'smina']:
                vals = r[engine]
                worst = r[f'{engine}_worst']
                parts = []
                for t, v in vals.items():
                    if v is not None:
                        label = t.replace('EGFR_', '').replace('EGFR', 'WT')
                        parts.append(f'{label}={v}')
                print(f"  {engine:5s}: worst={worst}  ({'  '.join(parts)})")

    return results


# ---------------------------------------------------------------------------
# Multi-seed RL runner
# ---------------------------------------------------------------------------

def run_multi_seed_resistance(n_seeds: int = 5, stage1_steps: int = 100,
                              stage2_steps: int = 150, batch_size: int = 4,
                              exhaustiveness: int = 8):
    """Run two-stage resistance-proof RL across multiple seeds.

    Each seed runs:
      Stage 1: C797S-targeted RL from prior
      Stage 2: EGFR_all broadening from Stage 1 agent
    Then cross-validates best molecule with Vina + smina.
    """
    import random, shutil, torch
    from .reinvent import finetune

    out_dir = Path('results') / 'multi_seed_resistance'
    out_dir.mkdir(parents=True, exist_ok=True)

    all_results = []

    for seed in range(n_seeds):
        print(f"\n{'='*60}")
        print(f"SEED {seed+1}/{n_seeds}")
        print(f"{'='*60}")

        random.seed(seed)
        np.random.seed(seed)
        torch.manual_seed(seed)

        t0 = time.time()

        # Stage 1: C797S-targeted
        print(f"\n  Stage 1: C797S ({stage1_steps} steps)")
        finetune(
            steps=stage1_steps, batch_size=batch_size, target='EGFR_C797S',
            lr=5e-5, sigma=60.0, exhaustiveness=exhaustiveness,
        )

        # Save Stage 1 agent for Stage 2
        stage1_path = str(out_dir / f'agent_seed{seed}_stage1.pt')
        agent_path = str(DATA_DIR / 'models' / 'reinvent_agent.pt')
        if os.path.exists(agent_path):
            shutil.copy(agent_path, stage1_path)

        # Stage 2: EGFR_all from Stage 1
        print(f"\n  Stage 2: EGFR_all ({stage2_steps} steps)")
        random.seed(seed + 1000)  # different seed for stage 2
        np.random.seed(seed + 1000)
        torch.manual_seed(seed + 1000)

        finetune(
            steps=stage2_steps, batch_size=batch_size, target='EGFR_all',
            lr=3e-5, sigma=60.0, exhaustiveness=exhaustiveness,
            checkpoint=stage1_path,
        )

        elapsed = time.time() - t0

        # Read Stage 2 results
        metrics_path = Path('results') / 'reinvent_egfr_all' / 'metrics.json'
        if metrics_path.exists():
            with open(metrics_path) as f:
                metrics = json.load(f)
            best = max(metrics, key=lambda m: m['best_reward'])
            all_results.append({
                'seed': seed,
                'best_reward': best['best_reward'],
                'best_smiles': best['best_smiles'],
                'time': round(elapsed, 0),
            })
            print(f"\n  Seed {seed} result: reward={best['best_reward']:.4f}  "
                  f"SMILES={best['best_smiles'][:50]}  [{elapsed/60:.0f}min]")
            shutil.copy(metrics_path, out_dir / f'metrics_seed{seed}.json')

    # Summary
    print(f"\n{'='*60}")
    print(f"MULTI-SEED SUMMARY ({n_seeds} seeds, two-stage)")
    print(f"{'='*60}")

    rewards = [r['best_reward'] for r in all_results]
    print(f"Best reward: {np.mean(rewards):.4f} ± {np.std(rewards):.4f}")
    print(f"Range: {min(rewards):.4f} — {max(rewards):.4f}")

    for r in all_results:
        print(f"  Seed {r['seed']}: {r['best_reward']:.4f}  {r['best_smiles'][:50]}")

    # Cross-validate best molecule from each seed
    print(f"\nCross-validating best molecule from each seed...")
    molecules = [(r['best_smiles'], f"Seed {r['seed']}") for r in all_results]
    cv_results = cross_validate_top_molecules(molecules, exhaustiveness=16)

    # Compute worst-case stats across seeds
    vina_worsts = [r.get('vina_worst') for r in cv_results if r.get('vina_worst') is not None]
    smina_worsts = [r.get('smina_worst') for r in cv_results if r.get('smina_worst') is not None]

    print(f"\nWorst-case binding (mean ± std across {len(vina_worsts)} seeds):")
    if vina_worsts:
        print(f"  Vina:  {np.mean(vina_worsts):.2f} ± {np.std(vina_worsts):.2f}")
    if smina_worsts:
        print(f"  smina: {np.mean(smina_worsts):.2f} ± {np.std(smina_worsts):.2f}")

    # Save everything
    summary = {
        'n_seeds': n_seeds, 'stage1_steps': stage1_steps,
        'stage2_steps': stage2_steps,
        'seed_results': all_results,
        'cross_validation': cv_results,
        'reward_mean': round(float(np.mean(rewards)), 4),
        'reward_std': round(float(np.std(rewards)), 4),
        'vina_worst_mean': round(float(np.mean(vina_worsts)), 2) if vina_worsts else None,
        'vina_worst_std': round(float(np.std(vina_worsts)), 2) if vina_worsts else None,
        'smina_worst_mean': round(float(np.mean(smina_worsts)), 2) if smina_worsts else None,
        'smina_worst_std': round(float(np.std(smina_worsts)), 2) if smina_worsts else None,
    }
    with open(out_dir / 'summary.json', 'w') as f:
        json.dump(summary, f, indent=2)
    print(f"\nSaved to {out_dir}")

    return summary


# ---------------------------------------------------------------------------
# Two-stage RL: C797S-first → EGFR_all
# ---------------------------------------------------------------------------

def run_two_stage_resistance(stage1_steps: int = 100, stage2_steps: int = 150,
                             batch_size: int = 8, exhaustiveness: int = 8):
    """Two-stage RL: optimize C797S first, then broaden to all targets.

    Stage 1: RL with target='EGFR_C797S' — find molecules that bind C797S well
    Stage 2: RL with target='EGFR_all' starting from Stage 1 agent — broaden
    """
    from .reinvent import finetune, load_reinvent_model
    import torch

    MODEL_DIR = DATA_DIR / 'models'
    out_dir = Path('results') / 'two_stage_resistance'
    out_dir.mkdir(parents=True, exist_ok=True)

    # Stage 1: C797S-targeted
    print(f"{'='*60}")
    print(f"STAGE 1: C797S-targeted RL ({stage1_steps} steps)")
    print(f"{'='*60}")

    finetune(
        steps=stage1_steps, batch_size=batch_size, target='EGFR_C797S',
        lr=5e-5, sigma=60.0, exhaustiveness=exhaustiveness,
    )

    # Save Stage 1 agent as checkpoint for Stage 2
    stage1_agent_path = str(MODEL_DIR / 'reinvent_agent.pt')
    stage1_save = str(out_dir / 'stage1_agent.pt')
    import shutil
    shutil.copy(stage1_agent_path, stage1_save)

    # Read Stage 1 best
    s1_metrics_path = Path('results') / 'reinvent_egfr_c797s' / 'metrics.json'
    if s1_metrics_path.exists():
        with open(s1_metrics_path) as f:
            s1_metrics = json.load(f)
        s1_best = max(s1_metrics, key=lambda m: m['best_reward'])
        print(f"\nStage 1 best: reward={s1_best['best_reward']:.4f}  {s1_best['best_smiles'][:50]}")
        shutil.copy(s1_metrics_path, out_dir / 'stage1_metrics.json')

    # Stage 2: Broaden to EGFR_all, starting from Stage 1 agent
    print(f"\n{'='*60}")
    print(f"STAGE 2: EGFR_all broadening ({stage2_steps} steps, from Stage 1)")
    print(f"{'='*60}")

    finetune(
        steps=stage2_steps, batch_size=batch_size, target='EGFR_all',
        lr=3e-5, sigma=60.0, exhaustiveness=exhaustiveness,
        checkpoint=stage1_save,
    )

    s2_metrics_path = Path('results') / 'reinvent_egfr_all' / 'metrics.json'
    if s2_metrics_path.exists():
        with open(s2_metrics_path) as f:
            s2_metrics = json.load(f)
        s2_best = max(s2_metrics, key=lambda m: m['best_reward'])
        print(f"\nStage 2 best: reward={s2_best['best_reward']:.4f}  {s2_best['best_smiles'][:50]}")
        shutil.copy(s2_metrics_path, out_dir / 'stage2_metrics.json')

    # Cross-validate the best molecules from both stages
    print(f"\n{'='*60}")
    print(f"CROSS-VALIDATION")
    print(f"{'='*60}")

    molecules = []
    if s1_metrics_path.exists():
        molecules.append((s1_best['best_smiles'], 'Stage 1 (C797S)'))
    if s2_metrics_path.exists():
        molecules.append((s2_best['best_smiles'], 'Stage 2 (EGFR_all)'))

    cv_results = cross_validate_top_molecules(molecules, exhaustiveness=16)

    summary = {
        'stage1_steps': stage1_steps, 'stage2_steps': stage2_steps,
        'stage1_best': s1_best if s1_metrics_path.exists() else None,
        'stage2_best': s2_best if s2_metrics_path.exists() else None,
        'cross_validation': cv_results,
    }
    with open(out_dir / 'summary.json', 'w') as f:
        json.dump(summary, f, indent=2)
    print(f"\nSaved to {out_dir}")

    return summary

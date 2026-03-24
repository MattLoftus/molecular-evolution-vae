"""
Compare REINVENT RL vs SELFIES GA on property optimization.

Both approaches generate the same number of molecules total.
REINVENT: batch_size × steps molecules evaluated.
SELFIES GA: population × generations molecules evaluated.
"""

import json
import subprocess
import sys
import time
from pathlib import Path

import numpy as np
from rdkit import Chem, RDLogger
RDLogger.logger().setLevel(RDLogger.ERROR)

from .properties import compute_properties, sa_score_normalized, morgan_fingerprint
from .reinvent import load_reinvent_model, compute_reward, SmilesGPT

SELFIES_PROJECT = Path(__file__).parent.parent.parent / 'molecular-evolution'


def _run_selfies_subprocess(pop_size: int, n_gens: int, seed: int) -> dict:
    """Run SELFIES GA in original project's venv, return summary."""
    script = f"""
import random, json, numpy as np
random.seed({seed}); np.random.seed({seed})
import sys; sys.path.insert(0, '{SELFIES_PROJECT}')
from engine.evolver import EvolutionConfig, run_evolution
config = EvolutionConfig(
    population_size={pop_size}, num_generations={n_gens},
    weight_qed=0.45, weight_sa=0.35, weight_novelty=0.20,
    run_name='cmp_s{seed}',
)
history = run_evolution(config)
data = [s.to_dict() for s in history]
best_fitness = max(d['best_fitness'] for d in data)
best_smi = data[-1]['best_molecule']['smiles']
final_div = data[-1]['population_diversity']
# Fitness curve at milestones
curve = {{}}
for g in [5, 10, 20, 30, 40, 50]:
    if g <= len(data):
        curve[g] = data[g-1]['best_fitness']
print(json.dumps({{
    'best_fitness': best_fitness, 'best_smiles': best_smi,
    'diversity': final_div, 'curve': curve,
    'total_evals': {pop_size} * {n_gens},
}}))
"""
    venv_python = str(SELFIES_PROJECT / 'venv' / 'bin' / 'python')
    result = subprocess.run(
        [venv_python, '-c', script],
        capture_output=True, text=True, cwd=str(SELFIES_PROJECT), timeout=600,
    )
    for line in reversed(result.stdout.strip().split('\n')):
        try:
            return json.loads(line)
        except json.JSONDecodeError:
            continue
    return {'best_fitness': 0, 'best_smiles': '', 'error': result.stderr[-200:]}


def _run_reinvent(total_evals: int, seed: int) -> dict:
    """Run REINVENT sampling (no RL, just prior) for total_evals molecules."""
    import random, torch
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)

    model, tokenizer, device = load_reinvent_model()

    best_reward = 0
    best_smiles = ''
    rewards = []
    valid_count = 0
    batch_size = 64

    with torch.no_grad():
        for i in range(0, total_evals, batch_size):
            n = min(batch_size, total_evals - i)
            tokens, _ = model.sample(n, temperature=1.0, device=device)
            for j in range(n):
                smi = tokenizer.decode(tokens[j].cpu().tolist())
                r = compute_reward(smi, 'none')
                rewards.append(r)
                if r > 0:
                    valid_count += 1
                if r > best_reward:
                    best_reward = r
                    best_smiles = smi

    return {
        'best_fitness': best_reward, 'best_smiles': best_smiles,
        'mean_reward': float(np.mean(rewards)),
        'valid_rate': valid_count / total_evals,
        'total_evals': total_evals,
    }


def compare_reinvent_vs_selfies(n_seeds: int = 3, pop_size: int = 100, n_gens: int = 50):
    """Compare REINVENT prior sampling vs SELFIES GA."""
    total_evals = pop_size * n_gens  # 5000 molecules each

    out_dir = Path('results') / 'compare_reinvent_vs_selfies'
    out_dir.mkdir(parents=True, exist_ok=True)

    selfies_results = []
    reinvent_results = []

    for seed in range(n_seeds):
        print(f"\n{'='*50}")
        print(f"Seed {seed+1}/{n_seeds} ({total_evals} evaluations each)")
        print(f"{'='*50}")

        print(f"  SELFIES GA...")
        t0 = time.time()
        sr = _run_selfies_subprocess(pop_size, n_gens, seed)
        sr['time'] = time.time() - t0
        selfies_results.append(sr)
        print(f"    Best: {sr['best_fitness']:.4f} — {sr.get('best_smiles','')[:40]}  [{sr['time']:.0f}s]")

        print(f"  REINVENT prior sampling...")
        t0 = time.time()
        rr = _run_reinvent(total_evals, seed)
        rr['time'] = time.time() - t0
        reinvent_results.append(rr)
        print(f"    Best: {rr['best_fitness']:.4f} — {rr.get('best_smiles','')[:40]}  [{rr['time']:.0f}s]")

    # Summary
    print(f"\n{'='*50}")
    print(f"RESULTS ({total_evals} evals each, {n_seeds} seeds)")
    print(f"{'='*50}")

    sf_bests = [r['best_fitness'] for r in selfies_results]
    ri_bests = [r['best_fitness'] for r in reinvent_results]
    sf_times = [r['time'] for r in selfies_results]
    ri_times = [r['time'] for r in reinvent_results]

    print(f"\nBest fitness (mean ± std):")
    print(f"  SELFIES GA: {np.mean(sf_bests):.4f} ± {np.std(sf_bests):.4f}")
    print(f"  REINVENT:   {np.mean(ri_bests):.4f} ± {np.std(ri_bests):.4f}")
    print(f"\nWall time:")
    print(f"  SELFIES GA: {np.mean(sf_times):.0f}s")
    print(f"  REINVENT:   {np.mean(ri_times):.0f}s")

    winner = "SELFIES" if np.mean(sf_bests) > np.mean(ri_bests) else "REINVENT"
    print(f"\nWinner: {winner}")

    all_results = {
        'total_evals': total_evals, 'n_seeds': n_seeds,
        'selfies': selfies_results, 'reinvent': reinvent_results,
    }
    with open(out_dir / 'results.json', 'w') as f:
        json.dump(all_results, f, indent=2)
    print(f"Saved to {out_dir / 'results.json'}")

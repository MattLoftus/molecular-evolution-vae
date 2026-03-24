"""
Head-to-head comparison: Latent GA (NN decoder) vs SELFIES GA.

Runs both approaches with matched evaluation budgets and compares
search efficiency — which finds better molecules faster?

Uses subprocess for SELFIES GA to avoid import conflicts.
"""

import json
import subprocess
import sys
import time
from pathlib import Path

import numpy as np


SELFIES_PROJECT = Path(__file__).parent.parent.parent / 'molecular-evolution'


def _run_selfies_subprocess(pop_size: int, n_gens: int, seed: int,
                            target: str, dock_top_n: int,
                            w_binding: float) -> list:
    """Run SELFIES GA in a subprocess using the original project's venv."""
    w_qed = 0.45 if w_binding == 0 else 0.25
    w_sa = 0.35 if w_binding == 0 else 0.20
    w_novelty = 0.20 if w_binding == 0 else 0.15

    script = f"""
import random, json, sys, numpy as np
random.seed({seed}); np.random.seed({seed})
sys.path.insert(0, '{SELFIES_PROJECT}')
from engine.evolver import EvolutionConfig, run_evolution
config = EvolutionConfig(
    population_size={pop_size}, num_generations={n_gens},
    crossover_prob=0.7, mutation_rate=0.3, max_tokens=30,
    tournament_size=3, elite_count=5, random_immigrants=0.10,
    fragment_seed_ratio=0.70, target_name='{target}',
    dock_top_n={dock_top_n}, weight_binding={w_binding},
    weight_qed={w_qed}, weight_sa={w_sa}, weight_novelty={w_novelty},
    run_name='selfies_s{seed}',
)
history = run_evolution(config)
print(json.dumps([s.to_dict() for s in history]))
"""
    venv_python = str(SELFIES_PROJECT / 'venv' / 'bin' / 'python')
    result = subprocess.run(
        [venv_python, '-c', script],
        capture_output=True, text=True, cwd=str(SELFIES_PROJECT),
        timeout=3600,
    )
    if result.returncode != 0:
        print(f"SELFIES GA error: {result.stderr[-500:]}")
        return []

    # Parse JSON from last line of stdout
    for line in reversed(result.stdout.strip().split('\n')):
        try:
            return json.loads(line)
        except json.JSONDecodeError:
            continue
    return []


def run_latent_ga(pop_size: int, n_gens: int, seed: int,
                  target: str = 'none', dock_top_n: int = 0,
                  w_binding: float = 0.0) -> list:
    """Run latent GA with NN decoder."""
    import random
    random.seed(seed)
    np.random.seed(seed)

    from .evolver import EvolutionConfig, run_evolution

    config = EvolutionConfig(
        population_size=pop_size,
        num_generations=n_gens,
        crossover_prob=0.7,
        noise_scale=0.3,
        mutation_prob=0.8,
        tournament_size=3,
        elite_count=5,
        random_immigrants=0.10,
        fragment_seed_ratio=0.70,
        target_name=target,
        dock_top_n=dock_top_n,
        weight_binding=w_binding,
        weight_qed=0.45 if w_binding == 0 else 0.25,
        weight_sa=0.35 if w_binding == 0 else 0.20,
        weight_novelty=0.20 if w_binding == 0 else 0.15,
        run_name=f'latent_seed{seed}',
    )

    history = run_evolution(config)
    return [s.to_dict() for s in history]


def compare(task: str = 'property', pop_size: int = 100, n_gens: int = 100,
            n_seeds: int = 3):
    """Run head-to-head comparison."""
    target = 'none' if task == 'property' else 'EGFR'
    dock_top_n = 0 if task == 'property' else 10
    w_binding = 0.0 if task == 'property' else 0.40

    out_dir = Path('results') / f'compare_{task}'
    out_dir.mkdir(parents=True, exist_ok=True)

    all_results = {'task': task, 'pop_size': pop_size, 'n_gens': n_gens,
                   'n_seeds': n_seeds, 'selfies': [], 'latent': []}

    for seed in range(n_seeds):
        print(f"\n{'='*60}")
        print(f"Seed {seed+1}/{n_seeds}")
        print(f"{'='*60}")

        # Run SELFIES GA (subprocess — uses original project's venv)
        print(f"\n--- SELFIES GA (seed={seed}) ---")
        t0 = time.time()
        selfies_history = _run_selfies_subprocess(
            pop_size, n_gens, seed, target, dock_top_n, w_binding)
        selfies_time = time.time() - t0
        if selfies_history:
            best_selfies = max(h['best_fitness'] for h in selfies_history)
            best_smi = selfies_history[-1]['best_molecule']['smiles'][:50]
            print(f"  Best fitness: {best_selfies:.4f} in {selfies_time:.0f}s")
            print(f"  Best SMILES: {best_smi}")
        else:
            print(f"  FAILED")

        # Run Latent GA
        print(f"\n--- Latent GA (seed={seed}) ---")
        t0 = time.time()
        latent_history = run_latent_ga(pop_size, n_gens, seed, target, dock_top_n, w_binding)
        latent_time = time.time() - t0
        best_latent = max(h['best_fitness'] for h in latent_history)
        best_smi_l = latent_history[-1]['best_smiles'][:50]
        print(f"  Best fitness: {best_latent:.4f} in {latent_time:.0f}s")
        print(f"  Best SMILES: {best_smi_l}")

        all_results['selfies'].append({
            'seed': seed, 'history': selfies_history, 'time': selfies_time
        })
        all_results['latent'].append({
            'seed': seed, 'history': latent_history, 'time': latent_time
        })

    # Summarize
    print(f"\n{'='*60}")
    print(f"COMPARISON SUMMARY — {task} task, {n_seeds} seeds")
    print(f"{'='*60}")

    selfies_runs = [r for r in all_results['selfies'] if r['history']]
    latent_runs = all_results['latent']

    if selfies_runs:
        selfies_bests = [max(r['history'], key=lambda h: h['best_fitness'])['best_fitness']
                         for r in selfies_runs]
        print(f"\nBest fitness (mean ± std):")
        print(f"  SELFIES GA: {np.mean(selfies_bests):.4f} ± {np.std(selfies_bests):.4f}")
    else:
        print("\n  SELFIES GA: all runs failed")

    latent_bests = [max(r['history'], key=lambda h: h['best_fitness'])['best_fitness']
                    for r in latent_runs]
    print(f"  Latent GA:  {np.mean(latent_bests):.4f} ± {np.std(latent_bests):.4f}")

    if selfies_runs:
        selfies_times = [r['time'] for r in selfies_runs]
        latent_times = [r['time'] for r in latent_runs]
        print(f"\nWall time (mean):")
        print(f"  SELFIES GA: {np.mean(selfies_times):.0f}s")
        print(f"  Latent GA:  {np.mean(latent_times):.0f}s")

    # Fitness at milestones
    milestones = [10, 25, 50, 75, 100]
    print(f"\nFitness at generation milestones (mean across seeds):")
    for m in milestones:
        if m > n_gens:
            break
        if selfies_runs:
            sf = [r['history'][min(m-1, len(r['history'])-1)]['best_fitness']
                  for r in selfies_runs]
        lt = [r['history'][min(m-1, len(r['history'])-1)]['best_fitness']
              for r in latent_runs]
        if selfies_runs:
            winner = "SELFIES" if np.mean(sf) > np.mean(lt) else "LATENT"
            print(f"  Gen {m:3d}: SELFIES={np.mean(sf):.4f}  Latent={np.mean(lt):.4f}  → {winner}")
        else:
            print(f"  Gen {m:3d}: Latent={np.mean(lt):.4f}")

    # Diversity
    if selfies_runs:
        selfies_div = [r['history'][-1]['population_diversity'] for r in selfies_runs]
        print(f"\nFinal diversity:")
        print(f"  SELFIES GA: {np.mean(selfies_div):.4f}")
    latent_div = [r['history'][-1]['population_diversity'] for r in latent_runs]
    print(f"  Latent GA:  {np.mean(latent_div):.4f}")

    # Save
    with open(out_dir / 'results.json', 'w') as f:
        json.dump(all_results, f, indent=2)
    print(f"\nResults saved to {out_dir / 'results.json'}")

    return all_results

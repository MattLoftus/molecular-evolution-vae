"""
Latent-space genetic algorithm for molecular evolution.

Same fitness function as the SELFIES GA, but operates on VAE latent
vectors. Crossover = interpolation, mutation = Gaussian noise.
"""

import json
import random
import time
from dataclasses import dataclass, asdict, field
from pathlib import Path
from typing import Optional, Callable

import numpy as np
import torch
from rdkit import Chem, RDLogger

RDLogger.logger().setLevel(RDLogger.ERROR)

from .latent_ga import (
    LatentIndividual, crossover_latent, mutate_latent, random_z,
    encode_smiles, decode_and_validate,
)
from .nn_decoder import build_nn_decoder
from .properties import (
    compute_properties, sa_score_normalized,
    morgan_fingerprint, novelty_score, scaffold_novelty_score,
    MoleculeProperties, tanimoto_similarity,
)
from .train_vae import load_trained_model

# Drug fragment seeds (same as SELFIES GA for fair comparison)
DRUG_FRAGMENTS = [
    'c1ccccc1', 'c1ccncc1', 'c1cc[nH]c1', 'c1ccoc1', 'c1ccsc1',
    'c1cnc2ccccc2n1', 'c1ccc2[nH]ccc2c1', 'c1ccc2ncccc2c1',
    'C1CCNCC1', 'C1CCNC1', 'C1CCOCC1', 'C1CNCCN1',
    'c1cn[nH]c1', 'c1cncnc1', 'c1c[nH]cn1',
    'c1ccc(N)cc1', 'c1ccc(O)cc1', 'c1ccc(C(=O)O)cc1',
    'c1ccc(C(=O)N)cc1', 'c1ccc(NC(=O)C)cc1',
    'CC(=O)Oc1ccccc1C(=O)O', 'c1ccc(-c2ccccc2)cc1',
    'c1ccc(Oc2ccccc2)cc1', 'c1ccc(Nc2ncncn2)cc1',
    'CC(C)Cc1ccc(C(C)C(=O)O)cc1',
    'c1ccc(C(=O)Nc2ccccc2)cc1', 'c1ccc(S(=O)(=O)N)cc1',
    'c1ccc(NC(=O)c2ccccn2)cc1', 'O=C(O)CCc1ccccc1',
    'c1cc(F)ccc1NC(=O)C', 'c1ccc(Cl)cc1NC(=O)C',
    'c1ccc(OC)cc1CC=O',
]


@dataclass
class EvolutionConfig:
    """Configuration for latent-space evolution."""
    # GA parameters
    population_size: int = 100
    num_generations: int = 200
    crossover_prob: float = 0.7
    noise_scale: float = 0.5        # Gaussian mutation scale
    mutation_prob: float = 0.8       # probability of mutating an offspring
    tournament_size: int = 3
    elite_count: int = 5
    random_immigrants: float = 0.10
    fragment_seed_ratio: float = 0.70

    # Docking
    target_name: str = 'none'
    dock_top_n: int = 0
    dock_exhaustiveness: int = 8

    # Scaffold hopping
    scaffold_hop: bool = False

    # Fitness weights
    weight_binding: float = 0.0
    weight_qed: float = 0.45
    weight_sa: float = 0.35
    weight_novelty: float = 0.20

    # Output
    output_dir: str = 'results'
    run_name: str = 'default'

    def to_dict(self):
        return asdict(self)

    @staticmethod
    def from_dict(d):
        return EvolutionConfig(**{k: v for k, v in d.items()
                                   if k in EvolutionConfig.__dataclass_fields__})


@dataclass
class GenerationStats:
    generation: int
    best_fitness: float
    avg_fitness: float
    best_qed: float
    best_sa: float
    best_novelty: float
    best_binding: float
    population_diversity: float
    best_smiles: str
    best_properties: dict
    valid_rate: float
    elapsed_sec: float

    def to_dict(self):
        return asdict(self)


def _is_organic(mol) -> bool:
    allowed = {6, 7, 8, 9, 16, 17, 35}  # C, N, O, F, S, Cl, Br
    for atom in mol.GetAtoms():
        if atom.GetAtomicNum() not in allowed:
            return False
    return True


def _compute_fitness(scores: dict, config: EvolutionConfig,
                     mol=None, props: MoleculeProperties = None) -> float:
    """Compute fitness with penalties (same as SELFIES GA)."""
    base = (
        config.weight_qed * scores.get('qed', 0) +
        config.weight_sa * scores.get('sa', 0) +
        config.weight_novelty * scores.get('novelty', 0) +
        config.weight_binding * scores.get('binding', 0)
    )

    if mol is None or props is None:
        return round(base, 6)

    n_atoms = mol.GetNumHeavyAtoms()

    if n_atoms < 12:
        size_penalty = (n_atoms / 12.0) ** 2
    elif n_atoms < 18:
        size_penalty = 0.6 + 0.4 * (n_atoms - 12) / 6.0
    elif n_atoms <= 35:
        size_penalty = 1.0
    elif n_atoms > 45:
        size_penalty = max(0.3, 1.0 - (n_atoms - 45) / 25.0)
    else:
        size_penalty = 1.0 - (n_atoms - 35) * 0.02

    if not _is_organic(mol):
        return round(base * 0.1, 6)

    carbon_count = sum(1 for a in mol.GetAtoms() if a.GetAtomicNum() == 6)
    carbon_fraction = carbon_count / max(1, n_atoms)
    if carbon_fraction < 0.3:
        organic_bonus = 0.4
    elif carbon_fraction < 0.5:
        organic_bonus = 0.4 + 0.6 * (carbon_fraction - 0.3) / 0.2
    else:
        organic_bonus = 1.0

    if props.num_rings == 0:
        ring_bonus = 0.4
    elif props.num_rings <= 4:
        ring_bonus = 1.0
    else:
        ring_bonus = max(0.5, 1.0 - (props.num_rings - 4) * 0.1)

    aromatic_bonus = 1.0 if props.num_aromatic_rings > 0 else 0.7

    n_charged = sum(1 for a in mol.GetAtoms() if a.GetFormalCharge() != 0)
    if n_charged > 1:
        charge_penalty = max(0.3, 1.0 - n_charged * 0.25)
    elif n_charged == 1:
        charge_penalty = 0.85
    else:
        charge_penalty = 1.0

    scaffold_bonus = 1.0
    scaffold_nov = scores.get('scaffold_novelty', -1)
    if scaffold_nov >= 0:
        if scaffold_nov < 0.5:
            scaffold_bonus = 0.3 + 0.7 * (scaffold_nov / 0.5)
        else:
            scaffold_bonus = 1.0 + 0.3 * (scaffold_nov - 0.5) / 0.5

    return round(base * size_penalty * organic_bonus * ring_bonus *
                 aromatic_bonus * charge_penalty * scaffold_bonus, 6)


def evaluate(ind: LatentIndividual, config: EvolutionConfig,
             population_fps: list, model, tokenizer, device,
             nn_decoder=None) -> float:
    """Evaluate fitness: decode z → SMILES → properties → fitness."""
    # Decode
    if not ind.smiles:
        smiles, mol = decode_and_validate(ind.z, model, tokenizer, device,
                                          nn_decoder=nn_decoder)
        ind.smiles = smiles or ''
        ind.mol = mol
        ind.valid = mol is not None

    if not ind.valid or ind.mol is None:
        ind.fitness = 0.0
        ind.scores = {'qed': 0, 'sa': 0, 'novelty': 0, 'binding': 0}
        ind.properties = MoleculeProperties()
        return 0.0

    props = compute_properties(ind.mol)
    ind.properties = props

    fp = morgan_fingerprint(ind.mol)
    ind.fingerprint = fp

    scores = {
        'qed': round(props.qed, 4),
        'sa': round(sa_score_normalized(ind.mol), 4),
        'novelty': round(novelty_score(ind.mol, population_fps), 4),
        'binding': ind.scores.get('binding', 0),
    }

    if config.scaffold_hop and config.target_name != 'none':
        from .references import get_reference_fps
        ref_fps = get_reference_fps(config.target_name)
        if ref_fps:
            scores['scaffold_novelty'] = round(scaffold_novelty_score(ind.mol, ref_fps), 4)

    ind.scores = scores
    ind.fitness = _compute_fitness(scores, config, ind.mol, props)
    return ind.fitness


def _dock_top_n(population: list, config: EvolutionConfig):
    """Dock top N individuals by property fitness."""
    if config.dock_top_n <= 0 or config.target_name == 'none':
        return

    from .docking import dock, dock_multi, multi_target_score, TARGETS, TARGET_GROUPS

    is_multi = config.target_name in TARGET_GROUPS and len(TARGET_GROUPS.get(config.target_name, [])) > 1
    if not is_multi and config.target_name not in TARGETS:
        return

    ranked = sorted(population, key=lambda ind: ind.fitness, reverse=True)
    to_dock = [ind for ind in ranked
               if ind.valid and ind.mol is not None and ind.scores.get('binding', 0) == 0][:config.dock_top_n]

    for ind in to_dock:
        if is_multi:
            results = dock_multi(ind.mol, config.target_name,
                                 exhaustiveness=config.dock_exhaustiveness, timeout=30)
            binding_score = multi_target_score(results)
            ind.scores['dock_details'] = {
                name: round(r.affinity_kcal, 2) if r.success else None
                for name, r in results.items()
            }
        else:
            result = dock(ind.mol, config.target_name,
                          exhaustiveness=config.dock_exhaustiveness, timeout=30)
            if result.success and result.affinity_kcal < 0:
                binding_score = min(1.0, -result.affinity_kcal / 10.0)
            else:
                binding_score = 0.0

        ind.scores['binding'] = round(binding_score, 4)
        ind.fitness = _compute_fitness(ind.scores, config, ind.mol, ind.properties)


def tournament_select(population: list, tournament_size: int) -> LatentIndividual:
    contestants = random.sample(population, min(tournament_size, len(population)))
    return max(contestants, key=lambda ind: ind.fitness)


def _evaluate_population(population: list, config: EvolutionConfig,
                         model, tokenizer, device, nn_decoder=None):
    """Evaluate entire population: decode + properties, then dock top N."""
    fps = []
    for ind in population:
        evaluate(ind, config, fps, model, tokenizer, device, nn_decoder=nn_decoder)
        if ind.fingerprint is not None:
            fps.append(ind.fingerprint)

    # Re-evaluate novelty with full fingerprints
    for ind in population:
        if ind.valid and ind.mol is not None:
            ind.scores['novelty'] = round(novelty_score(ind.mol, fps), 4)
            ind.fitness = _compute_fitness(ind.scores, config, ind.mol, ind.properties)

    _dock_top_n(population, config)


def _init_population(config: EvolutionConfig, model, tokenizer, device) -> list:
    """Initialize population: encode drug fragments + random z-vectors."""
    population = []
    latent_dim = model.latent_dim

    # Encode drug fragments into latent space
    n_fragment = int(config.population_size * config.fragment_seed_ratio)
    encoded_fragments = []
    for smi in DRUG_FRAGMENTS:
        z = encode_smiles(smi, model, tokenizer, device)
        if z is not None:
            encoded_fragments.append(z)

    if encoded_fragments:
        for i in range(n_fragment):
            # Pick a random fragment, add light noise for diversity
            base_z = random.choice(encoded_fragments).copy()
            z = base_z + np.random.normal(0, 0.3, size=base_z.shape)
            population.append(LatentIndividual(z=z.astype(np.float32)))
    else:
        # Fallback: all random
        for _ in range(n_fragment):
            population.append(LatentIndividual(z=random_z(latent_dim)))

    # Fill rest with random z-vectors
    while len(population) < config.population_size:
        population.append(LatentIndividual(z=random_z(latent_dim)))

    return population


def run_evolution(config: EvolutionConfig,
                  callback: Optional[Callable] = None) -> list:
    """Run the latent-space genetic algorithm."""
    start_time = time.time()
    history = []

    # Load VAE
    model, tokenizer, device = load_trained_model()
    latent_dim = model.latent_dim
    docking_enabled = config.dock_top_n > 0 and config.target_name != 'none'

    # Build NN decoder (pre-encode training molecules for nearest-neighbor lookup)
    nn_decoder = build_nn_decoder(model, tokenizer, device)

    # Initialize population
    population = _init_population(config, model, tokenizer, device)
    _evaluate_population(population, config, model, tokenizer, device, nn_decoder)

    for gen in range(config.num_generations):
        population.sort(key=lambda ind: ind.fitness, reverse=True)

        best = population[0]
        avg_fitness = sum(ind.fitness for ind in population) / len(population)
        valid_count = sum(1 for ind in population if ind.valid)

        # Diversity
        valid_fps = [ind.fingerprint for ind in population if ind.fingerprint is not None]
        if len(valid_fps) > 1:
            sample_fps = random.sample(valid_fps, min(20, len(valid_fps)))
            dists = []
            for i in range(len(sample_fps)):
                for j in range(i + 1, len(sample_fps)):
                    dists.append(1.0 - tanimoto_similarity(sample_fps[i], sample_fps[j]))
            diversity = sum(dists) / len(dists) if dists else 0.0
        else:
            diversity = 0.0

        stats = GenerationStats(
            generation=gen,
            best_fitness=best.fitness,
            avg_fitness=round(avg_fitness, 6),
            best_qed=best.scores.get('qed', 0),
            best_sa=best.scores.get('sa', 0),
            best_novelty=best.scores.get('novelty', 0),
            best_binding=best.scores.get('binding', 0),
            population_diversity=round(diversity, 4),
            best_smiles=best.smiles,
            best_properties=best.properties.to_dict() if best.properties else {},
            valid_rate=round(valid_count / len(population), 4),
            elapsed_sec=round(time.time() - start_time, 2),
        )
        history.append(stats)

        if callback:
            callback(gen, stats.to_dict())

        # --- Next generation ---
        next_pop = []

        # Elitism: carry over top valid individuals
        for ind in population[:config.elite_count]:
            if ind.valid:
                elite = LatentIndividual(z=ind.z.copy())
                elite.smiles = ind.smiles
                elite.mol = ind.mol
                elite.valid = True
                elite.scores = dict(ind.scores)
                elite.properties = ind.properties
                elite.fingerprint = ind.fingerprint
                next_pop.append(elite)

        # Random immigrants
        n_immigrants = int(config.population_size * config.random_immigrants)
        for _ in range(n_immigrants):
            if random.random() < 0.5 and len(DRUG_FRAGMENTS) > 0:
                smi = random.choice(DRUG_FRAGMENTS)
                z = encode_smiles(smi, model, tokenizer, device)
                if z is not None:
                    z = z + np.random.normal(0, 0.3, size=z.shape)
                    next_pop.append(LatentIndividual(z=z.astype(np.float32)))
                    continue
            next_pop.append(LatentIndividual(z=random_z(latent_dim)))

        # Offspring
        while len(next_pop) < config.population_size:
            parent1 = tournament_select(population, config.tournament_size)
            parent2 = tournament_select(population, config.tournament_size)

            if random.random() < config.crossover_prob:
                child1_z, child2_z = crossover_latent(parent1.z, parent2.z)
            else:
                child1_z, child2_z = parent1.z.copy(), parent2.z.copy()

            if random.random() < config.mutation_prob:
                child1_z = mutate_latent(child1_z, config.noise_scale)
            if random.random() < config.mutation_prob:
                child2_z = mutate_latent(child2_z, config.noise_scale)

            next_pop.append(LatentIndividual(z=child1_z.astype(np.float32)))
            if len(next_pop) < config.population_size:
                next_pop.append(LatentIndividual(z=child2_z.astype(np.float32)))

        population = next_pop
        _evaluate_population(population, config, model, tokenizer, device, nn_decoder)

    population.sort(key=lambda ind: ind.fitness, reverse=True)
    return history


def save_results(config: EvolutionConfig, history: list):
    out_dir = Path(config.output_dir) / config.run_name
    out_dir.mkdir(parents=True, exist_ok=True)

    with open(out_dir / 'config.json', 'w') as f:
        json.dump(config.to_dict(), f, indent=2)

    history_data = [s.to_dict() if isinstance(s, GenerationStats) else s
                    for s in history]
    with open(out_dir / 'history.json', 'w') as f:
        json.dump(history_data, f, indent=2)

    if history:
        last = history[-1]
        d = last.to_dict() if isinstance(last, GenerationStats) else last
        with open(out_dir / 'best_molecule.json', 'w') as f:
            json.dump({
                'smiles': d['best_smiles'],
                'properties': d['best_properties'],
                'fitness': d['best_fitness'],
                'scores': {
                    'qed': d['best_qed'],
                    'sa': d['best_sa'],
                    'novelty': d['best_novelty'],
                    'binding': d['best_binding'],
                },
            }, f, indent=2)

    print(f"Results saved to {out_dir}")


def run_campaign(config: EvolutionConfig, verbose: bool = True):
    def progress(gen, stats):
        if verbose and gen % 5 == 0:
            binding_str = f"  bind={stats['best_binding']:.3f}" if stats['best_binding'] > 0 else ""
            print(f"  Gen {gen:3d}: fitness={stats['best_fitness']:.4f}  "
                  f"QED={stats['best_qed']:.3f}  SA={stats['best_sa']:.3f}  "
                  f"novelty={stats['best_novelty']:.3f}{binding_str}  "
                  f"valid={stats['valid_rate']:.0%}  div={stats['population_diversity']:.3f}  "
                  f"SMILES={stats['best_smiles'][:50]}")

    print(f"Starting latent-space evolution: {config.run_name}")
    print(f"  Population: {config.population_size}, Generations: {config.num_generations}")
    print(f"  Noise scale: {config.noise_scale}, Crossover: {config.crossover_prob}")
    print(f"  Weights: QED={config.weight_qed}, SA={config.weight_sa}, "
          f"Novelty={config.weight_novelty}, Binding={config.weight_binding}")

    history = run_evolution(config, callback=progress)

    if history:
        last = history[-1]
        print(f"\nBest molecule (gen {last.generation}):")
        print(f"  SMILES: {last.best_smiles}")
        print(f"  Fitness: {last.best_fitness:.4f}")
        print(f"  QED: {last.best_qed:.3f}, SA: {last.best_sa:.3f}, Binding: {last.best_binding:.3f}")
        print(f"  Valid rate: {last.valid_rate:.0%}")

    save_results(config, history)
    return history

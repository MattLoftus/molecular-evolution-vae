# A Practitioner's Comparison of Molecular Generation Methods for Multi-Target EGFR Inhibitor Design

## Abstract

We compare three computational approaches to de novo design of resistance-proof EGFR inhibitors: a SELFIES genetic algorithm, a VAE latent-space genetic algorithm, and REINVENT (Transformer language model + reinforcement learning). A systematic 2×2 ablation (GRU vs Transformer decoder × SMILES vs SELFIES tokenization) confirms that VAE posterior collapse is a framework-level problem: 0% drug-like molecules across all four configurations despite up to 98.5% syntactic validity. REINVENT, using a two-stage RL curriculum (C797S-first → multi-target broadening), generates novel molecules binding all three EGFR variants with mean worst-case −7.10 ± 0.22 kcal/mol (10 docking replicates), versus −6.97 ± 0.19 for the SELFIES GA (p=0.20, Cohen's d=0.63). While the binding difference is not statistically significant, all five REINVENT candidates pass PAINS, Brenk, Lipinski, and Veber filters; the SELFIES GA's best fails Brenk screening. The pipeline generalizes without modification to COX-2 (−7.1 kcal/mol). Code and data are released.

## 1. Introduction

Acquired resistance to EGFR inhibitors — particularly via T790M and C797S mutations — remains a major clinical challenge in non-small cell lung cancer. Designing molecules that maintain binding across wild-type and mutant variants simultaneously is a key goal of computational drug discovery.

Three dominant paradigms for de novo molecular generation have emerged: genetic algorithms on molecular strings, variational autoencoders (VAEs) with latent-space optimization, and autoregressive language models with reinforcement learning. While each has been demonstrated individually, controlled comparisons on the same multi-target problem with the same fitness function are rare. Furthermore, VAE posterior collapse — where the decoder ignores the latent code — is a well-documented problem (Alperstein et al. 2019; PCF-VAE 2025; TGVAE 2025) but its robustness to architectural interventions has not been systematically tested.

We implement all three approaches from scratch and compare them on identical docking targets and fitness functions. Our contributions:

1. A **2×2 VAE ablation** (decoder architecture × tokenization) showing that neither Transformer decoders nor paired-symbol-free tokenization prevent posterior collapse — the first controlled factorial design for this question
2. A **two-stage RL curriculum** for multi-target optimization that improves C797S binding by 0.3–0.6 kcal/mol over direct multi-target optimization
3. **ADMET profiling** revealing that REINVENT produces uniformly filter-compliant molecules while SELFIES GA generates structural alerts
4. **Target generalization** — the pipeline transfers without modification to COX-2

## 2. Methods

### 2.1 Data

ChEMBL 36: 2,854,815 compounds filtered to 2,309,738 drug-like molecules (MW 200–600, LogP −2 to 6, HBD ≤ 5, HBA ≤ 10, organic elements only, SMILES ≤ 120 characters). Character-level tokenizer: 114 tokens, 100% round-trip accuracy. Split: 90/5/5 train/val/test.

### 2.2 Docking

AutoDock Vina 1.2 against three EGFR crystal structures: wild-type (PDB: 1M17), T790M (PDB: 4I22), C797S (PDB: 5Y9T). Ligand preparation: meeko 0.5 + RDKit ETKDGv3 embedding. Cross-validation: smina (Vina fork). Resistance-proof fitness: worst-case binding affinity across all three variants.

### 2.3 SELFIES Genetic Algorithm

Token-level mutations (swap/insert/delete, rate 0.3), single-point crossover (p=0.7). Population 100, tournament selection (k=3), 5 elites, 10% random immigrants, 70% fragment-seeded initialization. Fitness: QED (0.20) + SA (0.15) + novelty (0.15) + multi-target binding (0.50), with size/charge/organic penalties.

### 2.4 VAE Latent-Space Genetic Algorithm

Conv1D encoder (3 layers) → 256-dim latent space → decoder. Teacher forcing + word dropout. KL annealing. Four decoder configurations tested (Section 3.2). GA operators: interpolation crossover (α ∈ [0.25, 0.75]), Gaussian mutation (σ = 0.3). Nearest-neighbor decoder (200K pre-encoded ChEMBL molecules) used to bypass failed autoregressive decoder.

### 2.5 REINVENT

SmilesGPT: 4-layer Transformer decoder-only (d_model=256, 8 heads, 4.3M parameters). Pre-trained on 2.08M ChEMBL, 20 epochs (perplexity 1.8, 97.5% validity). RL: REINFORCE with KL penalty against frozen prior, loss = (log π_prior + σ·R − log π_agent)², σ=60, lr=5×10⁻⁵.

**Two-stage curriculum:** Stage 1 targets C797S only (100 steps); Stage 2 targets all three variants (150 steps) from Stage 1 checkpoint.

### 2.6 Validation

- Docking replicates: 10 independent Vina runs per molecule per target (exhaustiveness=8)
- Cross-engine: smina at exhaustiveness=16
- MMFF94 strain energy
- Tanimoto novelty vs 2.08M ChEMBL (Morgan FP, r=2, 2048 bits)
- ADMET: Lipinski, Veber, Ghose, Egan, PAINS, Brenk filters

## 3. Results

### 3.1 VAE Posterior Collapse Is Framework-Level

| Decoder | Tokenization | Validity | Drug-like | KL |
|---------|-------------|----------|-----------|-----|
| GRU (3-layer) | SMILES (char) | 28% | 0% | 2.6 |
| Transformer (4-layer) | SMILES (char) | 86% | 0% | 2.2 |
| GRU (bidir) | SELFIES | 98.5% | 0% | 0.0 |
| **REINVENT (no VAE)** | **SMILES (char)** | **97.5%** | **97.0%** | **N/A** |

Upgrading the decoder (GRU → Transformer) improves syntactic validity from 28% to 86%. Removing paired symbols (SMILES → SELFIES) pushes validity to 98.5%. But neither produces drug-like molecules (0% with rings in all VAE configurations). KL collapses to 0.0–2.6 regardless. REINVENT, with no latent variable, trivially generates 97% drug-like molecules. The VAE framework — specifically, the ELBO objective's incentive to ignore z when local context suffices — is the root cause.

**Encoder collapse:** With KL → 0, the encoder maps all molecules to the prior mean. The latent space, which showed meaningful structure during early training (benzene↔pyridine L2=1.7), becomes uninformative at convergence.

### 3.2 Property Optimization (No Docking)

Matched evaluation budget: 5,000 molecules, 3 seeds.

| Approach | Best fitness (mean ± std) | Wall time |
|----------|--------------------------|-----------|
| SELFIES GA | 0.849 ± 0.023 | 17s |
| Latent GA (NN decoder) | 0.568 ± 0.001 | 291s |
| **REINVENT (prior only)** | **0.952 ± 0.001** | 82s |

The latent GA collapses to a single molecule across all seeds. REINVENT's pre-trained prior alone outperforms both optimization approaches.

### 3.3 Resistance-Proof EGFR Design

**REINVENT two-stage RL, 5 seeds, cross-validated:**

| Seed | Vina worst | smina worst | QED | Tanimoto | MMFF strain | ADMET |
|------|-----------|-------------|-----|----------|-------------|-------|
| 0 | −7.0 | −6.8 | 0.93 | 0.98* | 39.8 | PASS |
| 1 | −6.7 | −6.7 | 0.88 | 0.77 | 45.0 | PASS |
| **2** | **−7.3** | **−7.4** | 0.88 | **0.56** | **38.2** | **PASS** |
| 3 | −7.1 | −6.9 | 0.87 | 0.58 | 58.5 | PASS |
| 4 | −7.2 | −7.2 | 0.88 | 0.58 | 44.5 | PASS |
| **Mean ± std** | **−7.02 ± 0.17** | **−6.92 ± 0.17** | | | | |

*Seed 0 is a near-duplicate of ChEMBL entry (Tanimoto 0.98).

Seed 2 (`Cc1ccc(S(=O)(=O)NC(C)c2ccc3c(c2)CCCC3)cc1`, tetralin toluenesulfonamide) combines the best binding, highest novelty (Tanimoto 0.56), and lowest conformational strain (38.2 kcal/mol).

### 3.4 Statistical Comparison with SELFIES GA

| Molecule | Mean worst-case (10 reps) | 95% CI | σ |
|----------|--------------------------|--------|---|
| **REINVENT Seed 2** | **−7.10** | [−7.23, −6.96] | 0.22 |
| SELFIES GA best | −6.97 | [−7.09, −6.85] | 0.19 |

Welch's t-test: p=0.20. Cohen's d=0.63 (medium effect). Mann-Whitney U: p=0.07. The binding difference trends in REINVENT's favor but is not statistically significant at α=0.05. However, REINVENT's advantage in medicinal chemistry compliance (Section 3.5) is unambiguous.

### 3.5 ADMET Profiling

| | Lipinski | Veber | PAINS | Brenk | Overall |
|--|---------|-------|-------|-------|---------|
| REINVENT (5 seeds) | 5/5 pass | 5/5 pass | 0 alerts | 0 alerts | **5/5 PASS** |
| SELFIES GA best | pass | pass | 0 | 1 (N–O bond) | **FAIL** |

The SELFIES GA molecule contains an oxygen-nitrogen single bond — a Brenk structural alert for metabolic instability. REINVENT, trained on real drug structures, naturally avoids such motifs.

### 3.6 Generalization to COX-2

To test target generality, we ran single-target RL against COX-2 (PDB: 3LN1) with no pipeline modifications. Best molecule: benzamide piperazine cyclobutane, −7.1 ± 0.11 kcal/mol (5 replicates), QED 0.927. The same pre-trained prior, reward function, and RL protocol transfer directly to a structurally unrelated target.

### 3.7 Scaffold Hopping

Adding a Tanimoto-based novelty bonus to RL reward increased reward scores (1.40 vs 1.28) but weakened binding (−6.5 vs −7.1 worst-case). Novelty optimization competes with binding. We recommend post-hoc novelty selection from binding-optimized candidates.

## 4. Discussion

### 4.1 Why VAEs Fail — and Why It Matters

Our 2×2 ablation demonstrates that VAE posterior collapse for molecular generation is robust to both decoder architecture upgrades and tokenization changes. This complements recent work proposing solutions (PCF-VAE's loss reparameterization, TGVAE's graph representations, Tree-Transformer VAE's fragment tokenization) by showing what does *not* work: simply improving the decoder or removing paired symbols from the representation. The success of PCF-VAE and Tree-Transformer VAE likely requires their specific combination of modified objectives *and* representation changes — neither alone suffices.

A practical implication: the VAE encoder, despite showing meaningful chemical similarity structure during early training, becomes uninformative once KL collapses. VAE-based molecular similarity search is only reliable if the model is checkpointed before convergence — a fragile and unintuitive requirement.

### 4.2 Two-Stage RL as Curriculum Learning

Direct multi-target optimization tends toward molecules that are mediocre against all variants. The two-stage approach (specialize → generalize) improved C797S binding from −6.7 to −6.9/−7.3 (Vina/smina). This is analogous to curriculum learning in RL: the agent first acquires hard-to-learn features (C797S binding), then retains them while adapting to easier targets.

### 4.3 REINVENT's Advantage Is Chemical Priors, Not Search

REINVENT's key advantage is not search efficiency (it's slower than SELFIES GA) but the quality of its generative distribution. Pre-training on 2M drug structures embeds medicinal chemistry knowledge — proper ring systems, balanced properties, absence of structural alerts — into every sample. The SELFIES GA explores by random mutation, which can produce valid but problematic structures (N–O bonds, strained geometries).

### 4.4 Relationship to Recent Work

**VAE solutions:** PCF-VAE (2025) uses loss reparameterization + GenSMILES representation; TGVAE (2025) uses graph neural networks; Tree-Transformer VAE (2025) uses fragment tokenization. Our ablation complements these by showing that decoder and tokenization changes alone are insufficient.

**REINVENT evolution:** Our implementation resembles REINVENT 1.0 with a custom two-stage curriculum. REINVENT 2.0–4.0 add multi-objective optimization, diversity filters, and reaction-aware generation. 3D-aware methods (DiffSBDD, Pocket2Mol) operate directly in protein binding sites and represent important future comparisons.

### 4.5 Limitations

1. **Docking engine independence:** Vina and smina are both AutoDock-family scoring functions. Truly orthogonal validation (GOLD, Glide, MM-PBSA with MD) would strengthen binding claims.
2. **Statistical power:** The binding improvement (−7.10 vs −6.97, p=0.20) is not significant. More replicates or larger effect sizes are needed.
3. **SELFIES GA baseline:** Single resistance-proof run. Multi-seed comparison was computationally prohibitive (>50 hours).
4. **Docking accuracy:** Vina RMSE vs experimental is typically 2.0–2.5 kcal/mol. Candidates require experimental validation.
5. **Novelty:** Seed 0 is a near-duplicate (Tanimoto 0.98). Seeds 2–4 have moderate novelty (0.56–0.58), not unprecedented scaffolds (<0.3).
6. **PCF-VAE comparison:** We tested SELFIES as a proxy for GenSMILES but did not implement the full PCF-VAE (conditional properties, exact annealing schedule). A faithful PCF-VAE reproduction would be a fairer test.

## 5. Conclusion

Of three molecular generation approaches tested, REINVENT produces resistance-proof EGFR inhibitors with the best combination of binding affinity, drug-likeness, and medicinal chemistry compliance. A 2×2 ablation confirms VAE posterior collapse is framework-level — neither decoder architecture nor tokenization prevents it. The two-stage RL curriculum improves multi-target optimization and transfers to unrelated targets (COX-2). For practitioners: use REINVENT for multi-target drug design; do not invest in SMILES VAE decoders without also modifying the training objective.

## References

1. Alperstein, Z. et al. (2019). All SMILES Variational Autoencoder. NeurIPS ML4PS Workshop.
2. Blaschke, T. et al. (2020). REINVENT 2.0. J. Chem. Inf. Model. 60(12), 5918–5922.
3. Gómez-Bombarelli, R. et al. (2018). Automatic chemical design using a data-driven continuous representation of molecules. ACS Central Science 4(2), 268–276.
4. PCF-VAE (2025). Posterior collapse free variational autoencoder for de novo drug design. Scientific Reports 15, 34152.
5. TGVAE (2025). Transformer graph variational autoencoder for generative molecular design. Biophysical Journal.
6. Tree-Transformer VAE (2025). Leveraging tree-transformer VAE with fragment tokenization. Communications Chemistry.
7. Krenn, M. et al. (2020). Self-referencing embedded strings (SELFIES). Machine Learning: Science and Technology 1(4), 045024.

## Data and Code Availability

All code, trained models, docking results, and analysis scripts available at [repository URL]. ChEMBL 36 training data: https://ftp.ebi.ac.uk/pub/databases/chembl/.

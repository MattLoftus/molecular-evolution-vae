# Latent-Space Molecular Evolution (VAE + GA)

De novo drug design via genetic algorithms in VAE latent space. Train a SMILES VAE on ChEMBL drug-like molecules, then run GA with smooth interpolation/perturbation operators instead of random SELFIES token mutations.

**Builds on:** `~/workspace/molecular-evolution` (fitness function, docking, known drugs)
**Stack:** Python 3.9 + PyTorch 2.8 (MPS) + RDKit + SELFIES + React 19 / TypeScript / Vite 7

---

## Phases

### Phase 1: Data Pipeline + Tokenizer ✅ COMPLETE
- [x] Project scaffold + directory structure
- [x] Character-level SMILES tokenizer with multi-char support (Cl, Br, @@, [nH], etc.)
- [x] ChEMBL 36 download + drug-like filtering (MW 200-600, Lipinski, organic)
- [x] Train/val/test split (90/5/5)
- [x] Vocabulary builder + round-trip validation
- [x] Run pipeline: 2,309,738 drug-like molecules from 2,854,815 (80.9% pass)
- [x] Tokenizer: vocab_size=114, 1000/1000 round-trip accuracy

### Phase 2: VAE Architecture + Training ← CURRENT
- [x] SMILES VAE model (Conv1D encoder → GRU decoder with teacher forcing)
- [x] KL annealing (linear warmup)
- [x] Training loop with checkpointing + metrics logging
- [x] VAE quality tests (random sampling validity, interpolation, reconstruction)
- [x] Word dropout (50%) to prevent posterior collapse with teacher forcing
- [x] MPS (Apple Silicon GPU) acceleration confirmed working
- [x] Trained on 200K subset, 30 epochs (200K x 30 = 6M molecule-epochs)
- [x] Results: 98.5% teacher-forced validity, 28% autoregressive validity
- [x] Encoder latent space validated: similar molecules cluster (benzene↔pyridine=1.7, phenol↔aniline=1.2, decane↔dodecane=3.0)
- [ ] Train on full 2M dataset for better decoder quality (future)
- **Key finding:** Encoder learns excellent chemical structure; autoregressive decoder is weak but GA selection pressure compensates

### Phase 3: Latent-Space GA Operators ✅ COMPLETE
- [x] LatentIndividual dataclass (z-vector instead of SELFIES)
- [x] Crossover = weighted interpolation in latent space
- [x] Mutation = Gaussian noise (tunable noise_scale)
- [x] Population seeding: encode drug fragments + random N(0,1)
- [x] Evolver adapted from molecular-evolution/engine/evolver.py
- [x] Fitness: decode z → SMILES → RDKit Mol → same fitness as SELFIES GA
- [x] CLI wired up: `python -m engine evolve --pop 50 --gens 20`
- [x] Temperature/top-k sampling in decoder (tested, didn't help — decoder fundamentally weak)
- [x] **NN Decoder**: bypass autoregressive decoder with nearest-neighbor lookup in pre-encoded ChEMBL
  - Pre-encodes 200K molecules in 6s, cached to disk
  - 100% validity (every output is a real ChEMBL molecule)
  - Enables real drug-like evolution
- [x] Docking integration: meeko 0.5 + openbabel + AutoDock Vina confirmed working
- [x] campaign1 (100 pop, 100 gens, property-only): **fitness 0.80→0.87**, QED up to 0.907
  - Best: `c1ccc(OC(C2=NCCN2)c2ccccc2)cc1` — phenoxyimidazoline, zero Lipinski violations
- [x] egfr_dock2 (100 pop, 50 gens, EGFR docking): **best binding -6.93 kcal/mol** (vs erlotinib -6.4)
  - Best: `CC(=O)Oc1ccccc1C(=O)Nc1ncc(Cl)s1` — acetylsalicylate chlorothiazole amide
- [x] 500K/50-epoch training: KL collapsed to 0 — confirms autoregressive decoder is fundamentally broken with teacher forcing + word dropout. NN decoder remains the correct approach.

### Phase 4: Comparison Framework ✅ COMPLETE
- [x] Head-to-head: latent GA (NN decoder) vs SELFIES GA (3 seeds, 100 pop, 50 gens)
- **Result: SELFIES GA wins decisively** — 0.864 ± 0.011 vs 0.568 ± 0.001
- SELFIES 17x faster (17s vs 291s), produces diverse novel molecules
- Latent GA converges on single molecule across all seeds (diversity collapse)
- NN decoder limited to 200K molecule database — not enough for competitive search

### Phase 5: REINVENT-Style RL ✅ COMPLETE
- [x] SmilesGPT: 4-layer Transformer decoder (4.3M params), character-level
- [x] Pre-trained on 200K ChEMBL, 10 epochs: **78% validity, 77.5% drug-like**
- [x] Property-only RL (100 steps): reward 0.45→0.82, validity 59%→97%
  - Best: `COc1ccc(NC(=O)c2ccc(Br)cc2)cc1` — QED 0.958, novel
- [x] **EGFR docking RL** (100 steps, batch=8): **best binding -7.8 kcal/mol**
  - Best: `CC(C)(C)c1cccc(NC(=O)c2ccc3c(c2)OCO3)c1` — QED 0.912, novel, beats erlotinib (-6.4) and SELFIES GA (-7.4)
- [x] **REINVENT vs SELFIES GA** (5000 evals, 3 seeds): REINVENT 0.952 >> SELFIES 0.849
- [x] RESEARCH.md written with all findings
- [x] Multi-target resistance-proof RL (200K prior, 150 steps): worst-case -6.7 kcal/mol
- [x] **2M ChEMBL pre-training complete**: 10 epochs, peak **98% validity**, final 96%/94% drug-like
- [x] **Multi-target resistance-proof RL (2M prior, 200 steps)**: worst-case **-6.7 kcal/mol**
  - Best: `O=C(Nc1ccccc1)c1cccc(C(=O)N2CCCCC2)c1` — QED **0.942**, novel
  - EGFR WT: **-8.0** (consistent across exhaust=8/16/32), T790M: -7.4, C797S: -6.7
  - SELFIES GA Phase 3 best: -7.2 worst-case (better on C797S, worse on WT)
  - Beats erlotinib worst-case (-6.4) with far superior drug properties (QED 0.942 vs 0.394)
- [x] **Multi-seed validation (5 seeds, two-stage, cross-validated)**:
  - Vina worst-case: **-7.02 ± 0.17** kcal/mol
  - smina worst-case: **-6.92 ± 0.17** kcal/mol
  - Best seed: **-7.2 on both Vina and smina** (matches SELFIES GA benchmark)
  - All 5 molecules novel, QED 0.85-0.94, zero Lipinski violations
- [x] smina cross-validation installed and integrated into pipeline
- [x] RESEARCH.md comprehensive report written

### Phase 6: Documentation ✅ COMPLETE
- [x] Paper draft written (`paper_draft.md`)
- [x] Self-peer-review with 3 reviewer perspectives (`peer_review.md`)
- [x] Plain-language HTML report (`somewhat_laymans_terms.html`)
- [x] RESEARCH.md comprehensive technical report
- [x] Scaffold hopping RL tested — negative result (novelty competes with binding)
- [x] 2M v2 prior trained (20 epochs, val loss 0.566, 97.5% validity)

### Reviewer Responses (done)
- [x] Formal p-values: Welch's t=−1.33, p=0.20, Cohen's d=0.63 (medium effect, not significant)
- [x] Title tempered: "A Practitioner's Comparison" not "Beats"
- [x] Transformer VAE ablation: 86% validity but still 0% drug-like — proves VAE framework is the issue
- [x] **PCF-VAE-style ablation (SELFIES tokenization):** 90.5% validity but 0% drug-like — KL collapses even with paired-symbol-free representation. 4-way ablation table now complete
- [x] REINVENT-4 and diffusion methods discussed in paper
- [x] Seed 0 near-duplicate flagged, novelty claims qualified

### Additional Experiments (done)
- [x] **COX-2 generalization:** REINVENT RL on COX-2 (PDB 3LN1) — best binding −7.1 ± 0.11 kcal/mol, QED 0.927. Pipeline is target-agnostic.
- [x] **Hybrid novelty-guided RL:** Fingerprint-based novelty reward during EGFR_all RL — best reward 1.392 but binding not stronger than standard approach. VAE encoder unusable (KL collapse maps all molecules to same point — another collapse consequence).
- [x] **PCF-VAE-style SELFIES VAE:** 98.5% validity, 0% drug-like, KL=0 — confirms collapse is framework-level

### Web Dashboard ✅ COMPLETE
- [x] React 19 + Vite 7 + Tailwind + Plotly.js
- [x] 5 tabs: Overview, VAE Ablation, Comparison, Molecules, Guide
- [x] Interactive binding profiles, docking replicates chart, candidate selector
- [x] Dark theme matching molecular-evolution dashboard
- Dev: `cd web && npm run dev` (port 5180)

### Submission Prep
- [x] Cover letter written (`submission/cover_letter.md`)
- [x] Abstract reformatted for J. Cheminformatics (338 words, Scientific Contribution section)
- [x] Submission checklist (`submission/checklist.md`)
- [ ] Convert to Springer Nature LaTeX template
- [ ] Expand references (7 → ~30)
- [ ] Publication-quality figures
- [ ] GitHub repo cleanup + Zenodo DOI
- [ ] Graphical abstract (920×300)
- Target: **J. Cheminformatics** (IF ~8, practical comparison focus)

### Future Work (Lower Priority)
- [ ] Experimental validation of top candidates (requires chemistry collaboration)
- [ ] Truly independent docking engine (GNINA on Linux, or GOLD/Glide via collaboration)

---

## Quick Reference

```bash
# Activate environment
source ~/workspace/molecular-evolution-vae/venv/bin/activate

# Phase 1: Data pipeline
python -m engine data-prep

# Phase 2: Training
python -m engine train --epochs 30 --latent-dim 256 --word-dropout 0.5
python -m engine train --epochs 10 --subset 10000 --word-dropout 0.5  # fast iteration
python -m engine test-vae --n-samples 500

# Phase 3: Evolution (coming)
python -m engine evolve --name run1 --pop 100 --gens 100
```

---

## Key Design Decisions

| Decision | Rationale |
|----------|-----------|
| SMILES VAE over JT-VAE | Simpler, proven, ~80% validity is sufficient (invalid = fitness 0) |
| Character-level tokenization | Seminal papers all use character-level SMILES; well-understood |
| Latent dim 256 | Original paper used 196; more dims help with larger datasets |
| Teacher forcing + word dropout | Without TF: decoder can't learn. Without word dropout: decoder ignores z (posterior collapse). 50% dropout forces z-dependence |
| Reuse fitness via symlinks | Same fitness function ensures fair comparison with SELFIES GA |
| Separate project (not fork) | Clean separation; existing molecular-evolution stays stable |
| numpy<2 required | rdkit-pypi 2022.09 is compiled against NumPy 1.x |

## Architecture Evolution

The project went through 4 decoder strategies before finding one that works:

| Strategy | Validity | Drug-like | Why it failed/worked |
|----------|----------|-----------|---------------------|
| No teacher forcing | 6% | 0% | GRU generates degenerate `CCC...ccc...1` patterns |
| Teacher forcing only | 100%* | 0% | Posterior collapse: decoder ignores z, copies input (*with ground truth) |
| TF + word dropout 50% | 98%* / 28% | 0% | Autoregressive still produces repetitive single-token chains |
| **NN Decoder** | **100%** | **100%** | Bypass decoder: nearest-neighbor lookup in pre-encoded ChEMBL |

The NN decoder works because the **encoder** learns excellent chemical structure (verified: similar molecules cluster in latent space). The decoder was always the weak link.

## Training Lessons

1. **Without teacher forcing**: Decoder generates degenerate repeated patterns (`CCC...ccc...1`). Token accuracy ~71%, validity 6%, reconstruction 0%.
2. **With teacher forcing but no word dropout**: Decoder achieves 100% token accuracy instantly but KL collapses to 0 — decoder ignores z entirely, uses only previous token.
3. **With teacher forcing + word dropout**: Forces decoder to reconstruct missing tokens using z. This is the correct approach for SMILES VAEs.

---

*Last updated: 2026-03-19*

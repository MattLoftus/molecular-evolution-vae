# Molecular Generation Comparison for Multi-Target EGFR Inhibitor Design

A systematic comparison of three molecular generation approaches for resistance-proof EGFR inhibitor design:

1. **SELFIES GA** — Genetic algorithm with token-level mutations
2. **VAE + Latent GA** — Variational autoencoder with nearest-neighbor decoding
3. **REINVENT** — Transformer language model fine-tuned with reinforcement learning

## Key Results

| Approach | Property fitness | EGFR worst-case | Drug-like | ADMET |
|----------|-----------------|----------------|-----------|-------|
| SELFIES GA | 0.849 ± 0.023 | −6.97 kcal/mol | ~100% | FAIL (Brenk) |
| VAE (4 configs) | — | — | **0%** | — |
| **REINVENT** | **0.952 ± 0.001** | **−7.10 kcal/mol** | **97%** | **5/5 PASS** |

**Best molecule** (C₁₉H₂₃NO₂S, tetralin toluenesulfonamide): worst-case −7.10 ± 0.22 kcal/mol across EGFR WT/T790M/C797S, QED 0.88, Tanimoto 0.56 (novel), passes all medicinal chemistry filters.

## Quick Start

```bash
# Set up environment
python3 -m venv venv && source venv/bin/activate
pip install torch numpy "rdkit-pypi" selfies requests meeko scipy pandas openbabel-wheel

# Prepare data (downloads ChEMBL 36, ~287MB)
python -m engine data-prep

# Pre-train REINVENT
python -m engine reinvent pretrain --epochs 20

# RL fine-tune against EGFR (resistance-proof, two-stage)
python -m engine reinvent finetune --target EGFR_C797S --steps 100 --batch-size 4 --exhaustiveness 8
python -m engine reinvent finetune --target EGFR_all --steps 150 --batch-size 4 --exhaustiveness 8 --checkpoint data/models/reinvent_agent.pt

# Sample molecules
python -m engine reinvent sample --n 100

# Run comparison
python -m engine compare --task property --seeds 3

# Run validation
python -m engine validate cross-validate
```

## Project Structure

```
engine/
├── data_prep.py          # ChEMBL download, filtering, tokenization
├── tokenizer.py          # Character-level SMILES tokenizer
├── vae_model.py          # SMILES VAE (Conv1D encoder + GRU decoder)
├── vae_transformer.py    # Transformer decoder VAE (ablation)
├── pcf_vae.py            # SELFIES-tokenized VAE (PCF-VAE-inspired)
├── train_vae.py          # VAE training loop
├── nn_decoder.py         # Nearest-neighbor decoder
├── latent_ga.py          # Latent-space GA operators
├── evolver.py            # Latent GA evolution loop
├── reinvent.py           # SmilesGPT + REINFORCE RL
├── compare.py            # SELFIES GA vs Latent GA comparison
├── compare_reinvent.py   # REINVENT vs SELFIES GA comparison
├── validate.py           # Multi-seed validation + cross-engine
├── admet.py              # ADMET profiling (Lipinski, PAINS, Brenk)
├── mmgbsa.py             # MMFF strain energy
├── hybrid.py             # Fingerprint-guided novelty RL
├── targets.py            # COX-2 target registration
├── docking.py → ../molecular-evolution/engine/docking.py
├── properties.py → ../molecular-evolution/engine/properties.py
├── known_drugs.py → ../molecular-evolution/engine/known_drugs.py
└── references.py → ../molecular-evolution/engine/references.py

web/                      # React dashboard (Vite + Tailwind + Plotly)
submission/               # Paper manuscript (LaTeX), cover letter, figures
data/
├── chembl/               # ChEMBL 36 filtered data + tokenizer
├── models/               # Trained model checkpoints
└── targets/              # PDB/PDBQT receptor files
results/                  # All experiment outputs (JSON)
```

## Requirements

- Python 3.9+
- PyTorch 2.0+ (MPS/CUDA/CPU)
- RDKit, SELFIES, meeko, scipy, pandas
- AutoDock Vina 1.2 (included in data/vina)
- smina (included in data/smina)
- Node 22+ (for web dashboard)

## Citation

If you use this code, please cite:

```
Loftus M. A Practitioner's Comparison of Molecular Generation Methods
for Multi-Target EGFR Inhibitor Design. 2026. [Manuscript in preparation]
```

## License

MIT License. See [LICENSE](LICENSE).

# Cover Letter

Dear Editors,

We submit for your consideration the manuscript "A Practitioner's Comparison of Molecular Generation Methods for Multi-Target EGFR Inhibitor Design" for publication as a Research Article in the Journal of Cheminformatics.

## Why this manuscript fits J. Cheminformatics

This work directly addresses a practical question facing computational drug designers: which molecular generation paradigm — genetic algorithms, variational autoencoders, or autoregressive language models — should be used for multi-target drug design? We implement all three from scratch, compare them on identical docking targets and fitness functions, and provide clear recommendations backed by statistical validation.

## Key contributions

1. **A systematic 2×2 VAE ablation** (decoder architecture × tokenization) demonstrating that posterior collapse is framework-level — the first controlled factorial design for this question. Neither Transformer decoders nor paired-symbol-free tokenization (SELFIES) prevents collapse.

2. **A two-stage RL curriculum** for multi-target optimization that improves worst-case binding by 0.3–0.6 kcal/mol and generalizes to a second target (COX-2) without modification.

3. **ADMET profiling** showing that REINVENT-generated molecules uniformly pass medicinal chemistry filters while the SELFIES GA's best candidate fails Brenk screening — a practically significant finding for drug development pipelines.

4. **Full reproducibility**: all code, trained models, and docking results are released as open source.

## Reproducibility

Consistent with J. Cheminformatics' commitment to reproducibility, all software, trained models, docking configurations, and analysis scripts are available at [repository URL]. The pipeline runs on a single consumer laptop (Apple Silicon, 24GB RAM) using only open-source tools (PyTorch, RDKit, AutoDock Vina, smina).

## Conflicts of interest

The authors declare no conflicts of interest.

We believe this practical comparison, with its honest reporting of both positive and negative results, will be valuable to the J. Cheminformatics readership.

Sincerely,
Matt Loftus

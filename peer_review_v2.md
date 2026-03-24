# Peer Review v2: "A Practitioner's Comparison of Molecular Generation Methods"

## Changes from v1

The revised paper:
- Fixed section ordering (COX-2 was misplaced after Limitations)
- Added formal statistical tests (p-values, effect sizes)
- Tempered title and claims
- Added SELFIES VAE ablation (4-way table)
- Added COX-2 generalization result
- Cited PCF-VAE, TGVAE, Tree-Transformer VAE properly
- Acknowledged Vina/smina are not truly independent
- Flagged Seed 0 near-duplicate
- Added references section

## Reviewer Assessment

### Strengths (improved from v1)

1. **The 2×2 ablation table (Section 3.1) is now the paper's strongest contribution.** Four configurations, clean factorial design, consistent result (0% drug-like across all). The REINVENT row at the bottom is a devastating comparison. This table alone justifies the paper.

2. **Statistical honesty is exemplary.** Reporting p=0.20 with Cohen's d and Mann-Whitney U, then arguing the ADMET difference is more relevant — this is how results should be presented.

3. **The narrative is cleaner.** "Practitioner's comparison" framing works. The paper now has one clear message: VAEs are broken for this task, REINVENT works, here's evidence.

4. **COX-2 generalization (Section 3.6)** adds real value with minimal space. Target-agnostic claims are much stronger with two data points.

5. **Limitations section is thorough and honest.** Especially the PCF-VAE caveat (point 6).

### Remaining Weaknesses

1. **The binding result is still not significant (p=0.20).** The paper handles this well but a skeptical reviewer could argue the entire REINVENT vs SELFIES GA comparison is inconclusive on binding. The ADMET argument is compelling but it's a secondary endpoint.

2. **PCF-VAE proxy concern (Limitation 6).** Using SELFIES as a proxy for GenSMILES is acknowledged but some reviewers will still object. The paper would be stronger if it either (a) implemented GenSMILES faithfully or (b) removed the SELFIES row and only claimed the GRU vs Transformer ablation.

3. **No truly independent docking validation.** Acknowledged in limitations. For J. Chem. Inf. Model this would likely be flagged.

4. **The scaffold hopping section (3.7) is thin.** Either develop it properly (why does novelty compete with binding? Is there a Pareto front?) or cut it. Currently it reads as an afterthought.

### Minor Issues

- Abstract is dense. Could be shortened by ~30%.
- Section numbering: "2×2 ablation" is described but never formally presented as a factorial design with main effects. Adding one sentence about the experimental design would strengthen it.
- The encoder collapse finding (end of 4.1) is buried. It deserves its own subsection or at least a callout — "VAE encoder is also broken at convergence" is a useful warning.

### Verdict

**Score: 7.5/10** — between minor and major revision at a mid-tier journal.

Suitable venues:
- **J. Cheminformatics** (IF ~8) — good fit for practical comparison papers
- **J. Chem. Inf. Model** (IF ~6) — would want stronger docking validation
- **NeurIPS ML4Drug Discovery workshop** — excellent fit, lower bar
- **Molecular Informatics** — practical focus matches

The paper's honest reporting of limitations and negative results is its most distinguishing feature. Most comparison papers oversell; this one doesn't.

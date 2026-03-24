# Peer Review: "REINVENT Beats Genetic Algorithms for Resistance-Proof EGFR Inhibitor Design"

## Reviewer 1 (Computational Chemistry)

**Recommendation:** Minor revision

**Summary:** This paper presents a systematic comparison of three molecular generation approaches for multi-target EGFR inhibitor design. The key contributions are the documentation of VAE decoder failure, the two-stage RL strategy, and the honest statistical comparison. The work is well-executed and practically useful.

**Strengths:**
1. The three-way comparison under controlled conditions is valuable — most papers only evaluate one method
2. The VAE decoder failure analysis is thorough and will save other practitioners significant time
3. Docking replicates with confidence intervals are a welcome addition; too many papers report single docking scores
4. The ADMET finding (SELFIES GA produces Brenk alerts, REINVENT doesn't) is practically significant
5. The two-stage RL strategy is a useful practical contribution for multi-target optimization

**Weaknesses:**

1. **Docking engine independence (Major):** Both Vina and smina are AutoDock-family tools with similar scoring functions. The cross-validation is useful but not truly independent. At minimum, the authors should acknowledge this explicitly. Ideally, rescore top candidates with GNINA (CNN-based) or compute MM-PBSA binding free energies.

2. **Statistical significance of binding improvement (Major):** The confidence intervals of REINVENT Seed 2 ([-7.23, -6.96]) and SELFIES GA ([-7.09, -6.85]) overlap. A Welch's t-test or Mann-Whitney U test should be reported. The claim "REINVENT is genuinely better on average" is not supported by the statistics presented — the correct statement is "REINVENT trends higher but the difference is not statistically significant at p<0.05."

3. **SELFIES GA comparison fairness (Moderate):** The SELFIES GA resistance-proof baseline is a single run, while REINVENT uses 5 seeds. The authors acknowledge this but it weakens the comparison. Even 2-3 SELFIES GA seeds would help.

4. **Novelty of Seed 0 (Minor):** The best-by-reward molecule (Seed 0) is a near-duplicate of a ChEMBL compound (Tanimoto 0.98). This should be flagged more prominently — the "5 novel molecules" claim needs qualification.

5. **Scaffold hopping section feels incomplete.** The negative result is reported but not deeply analyzed. Was the novelty weight too high? Were alternative multi-objective formulations (Pareto, scalarization schedules) tested?

**Questions for authors:**
- What is the p-value for the REINVENT vs SELFIES GA binding comparison?
- How sensitive are results to the RL hyperparameters (σ, lr, batch size)?
- Could the two-stage strategy be applied to the SELFIES GA as well?

---

## Reviewer 2 (Machine Learning for Drug Discovery)

**Recommendation:** Major revision

**Summary:** A comparison of three molecular generation methods with some useful negative results. However, the paper lacks methodological novelty and the statistical evidence for REINVENT's superiority is weak.

**Strengths:**
1. Honest reporting of VAE failure — refreshing
2. ADMET profiling adds practical value
3. Code availability

**Weaknesses:**

1. **No methodological novelty (Major):** REINVENT is a 2017 method. The two-stage RL is a minor contribution — curriculum learning has been widely applied in RL. The VAE failure is documented but not analyzed deeply enough to constitute a contribution (e.g., no ablation on decoder architecture, no comparison with Transformer decoders in the VAE framework).

2. **Incomplete comparison (Major):** The state of the art in molecular generation has moved well beyond REINVENT — REINVENT-4 (2024), DrugEx, FREED, LIMO, and diffusion-based methods (EquiDock, DiffSBDD) should at least be discussed, if not compared against. Comparing only against a SELFIES GA and a vanilla VAE makes the comparison feel dated.

3. **Small-scale experiments (Moderate):** Population of 4 for RL fine-tuning, 50 molecules for SELFIES GA — these are small. Larger-scale runs would be more convincing.

4. **Docking-only evaluation (Moderate):** No free energy perturbation, no molecular dynamics, no experimental validation. The results are preliminary computational hits, not validated candidates. The title claim "beats genetic algorithms" is too strong for docking-only evidence.

5. **The VAE section is a dead end.** It takes up significant paper real estate to document a failure. While honest, it doesn't advance understanding — the reasons GRU decoders fail on SMILES are well-known (exposure bias, lack of long-range attention). A paragraph would suffice; the current multi-page treatment feels padded.

**Questions for authors:**
- Have you tried a Transformer decoder in the VAE framework (which would isolate the decoder architecture as the variable)?
- Why not use REINVENT-4 or a more recent baseline?
- Can you provide wall-clock time comparisons per molecule generated?

---

## Reviewer 3 (Medicinal Chemistry)

**Recommendation:** Minor revision

**Summary:** From a medicinal chemistry perspective, this paper makes a valid practical point: RL-trained generative models produce more developable molecules than genetic algorithms. The ADMET analysis is the most compelling evidence.

**Strengths:**
1. The Brenk alert finding is significant — the N-O bond in the SELFIES GA molecule would be flagged immediately in any med-chem review
2. All REINVENT molecules have reasonable MW (280-345), LogP (2.4-4.5), and TPSA — they look like real drug candidates
3. The tetralin sulfonamide (Seed 2) is a plausible scaffold for further optimization

**Weaknesses:**

1. **No selectivity analysis (Moderate):** EGFR inhibitors must be selective against the broader kinase family. Docking against off-target kinases (e.g., VEGFR, PDGFR) would strengthen the candidates.

2. **Metabolic stability not assessed (Moderate):** Beyond Brenk alerts, CYP450 metabolism prediction, plasma protein binding, and hERG channel liability are standard in early drug discovery. These can be computed with free tools.

3. **Single binding mode assumed (Minor):** Vina/smina explore conformational space but the reported scores assume a single binding mode. Ensemble docking or induced-fit docking would be more realistic.

4. **Tanimoto 0.56 is not that novel (Minor):** In medicinal chemistry, Tanimoto < 0.3 is considered a truly novel scaffold. 0.56 is a related analog. The novelty claims should be tempered.

---

## Meta-Review Summary

| Aspect | Score | Consensus |
|--------|-------|-----------|
| Technical execution | 7/10 | Solid, well-documented |
| Novelty | 5/10 | Incremental — known methods, minor strategy contribution |
| Statistical rigor | 6/10 | Good for the field, but CIs overlap and no formal tests |
| Practical value | 8/10 | The comparison + ADMET finding is genuinely useful |
| Presentation | 7/10 | Clear writing, honest reporting |
| **Overall** | **6.5/10** | Between minor and major revision |

**Key revisions needed:**
1. Report formal statistical tests (p-values) for binding comparisons
2. Acknowledge Vina/smina are not truly independent engines
3. Temper the title — "REINVENT trends better" not "beats"
4. Discuss relationship to REINVENT-4 and more recent methods
5. Either deepen the VAE analysis or shorten it
6. Qualify novelty claims (Seed 0 is a near-duplicate, Tanimoto 0.56 is moderate)

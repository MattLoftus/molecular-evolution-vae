// Embedded results data — no API needed

export interface Molecule {
  smiles: string;
  name: string;
  formula: string;   // e.g. "C19H23NO2S"
  seed?: number;
  qed: number;
  mw: number;
  logp?: number;
  lipinski: number;
  tanimoto?: number;
  mmff_strain?: number;
  vina_wt?: number;
  vina_t790m?: number;
  vina_c797s?: number;
  vina_worst?: number;
  smina_wt?: number;
  smina_t790m?: number;
  smina_c797s?: number;
  smina_worst?: number;
  admet_pass: boolean;
  admet_notes?: string;
}

export interface VaeAblation {
  decoder: string;
  tokenization: string;
  validity: number;
  drug_like: number;
  kl: number | null;
}

export interface ComparisonResult {
  approach: string;
  property_fitness: number;
  property_std: number;
  egfr_binding: number;
  novel: boolean;
  validity: number;
}

// 4-way VAE ablation
export const vaeAblation: VaeAblation[] = [
  { decoder: 'GRU (3-layer)', tokenization: 'SMILES (char)', validity: 28, drug_like: 0, kl: 2.6 },
  { decoder: 'Transformer (4-layer)', tokenization: 'SMILES (char)', validity: 86, drug_like: 0, kl: 2.2 },
  { decoder: 'GRU (bidirectional)', tokenization: 'SELFIES', validity: 98.5, drug_like: 0, kl: 0.0 },
  { decoder: 'REINVENT (no VAE)', tokenization: 'SMILES (char)', validity: 97.5, drug_like: 97.0, kl: null },
];

// Three-way comparison
export const comparison: ComparisonResult[] = [
  { approach: 'SELFIES GA', property_fitness: 0.849, property_std: 0.023, egfr_binding: -6.97, novel: true, validity: 100 },
  { approach: 'Latent GA (NN)', property_fitness: 0.568, property_std: 0.001, egfr_binding: -6.9, novel: false, validity: 100 },
  { approach: 'REINVENT', property_fitness: 0.952, property_std: 0.001, egfr_binding: -7.10, novel: true, validity: 97 },
];

// Multi-seed resistance-proof candidates
export const candidates: Molecule[] = [
  {
    smiles: 'O=C(NCc1ccccc1)c1cccc(S(=O)(=O)N2CCCC2)c1',
    name: 'Benzamide pyrrolidine sulfonamide', formula: 'C18H20N2O3S', seed: 0,
    qed: 0.93, mw: 344, logp: 2.4, lipinski: 0, tanimoto: 0.98,
    mmff_strain: 39.8,
    vina_wt: -8.1, vina_t790m: -7.3, vina_c797s: -6.9, vina_worst: -6.9,
    smina_wt: -8.2, smina_t790m: -7.4, smina_c797s: -6.8, smina_worst: -6.8,
    admet_pass: true,
  },
  {
    smiles: 'O=C(Cc1ccccc1)Nc1cccc(OC(F)F)c1',
    name: 'Difluoromethoxy phenylacetamide', formula: 'C15H13F2NO2', seed: 1,
    qed: 0.88, mw: 277, logp: 3.47, lipinski: 0, tanimoto: 0.77,
    mmff_strain: 45.0,
    vina_wt: -7.0, vina_t790m: -7.1, vina_c797s: -6.7, vina_worst: -6.7,
    smina_wt: -7.0, smina_t790m: -7.1, smina_c797s: -6.7, smina_worst: -6.7,
    admet_pass: true,
  },
  {
    smiles: 'Cc1ccc(S(=O)(=O)NC(C)c2ccc3c(c2)CCCC3)cc1',
    name: 'Tetralin toluenesulfonamide', formula: 'C19H23NO2S', seed: 2,
    qed: 0.88, mw: 329, logp: 3.91, lipinski: 0, tanimoto: 0.56,
    mmff_strain: 38.2,
    vina_wt: -8.1, vina_t790m: -7.8, vina_c797s: -7.3, vina_worst: -7.3,
    smina_wt: -8.6, smina_t790m: -7.8, smina_c797s: -7.4, smina_worst: -7.4,
    admet_pass: true,
  },
  {
    smiles: 'Cc1cccc(C(=O)NCc2ccc(C(C)(C)C)cc2)c1C',
    name: 'tert-Butylbenzyl dimethylbenzamide', formula: 'C20H25NO', seed: 3,
    qed: 0.87, mw: 295, logp: 4.53, lipinski: 0, tanimoto: 0.58,
    mmff_strain: 58.5,
    vina_wt: -7.5, vina_t790m: -7.4, vina_c797s: -7.1, vina_worst: -7.1,
    smina_wt: -7.7, smina_t790m: -7.5, smina_c797s: -7.1, smina_worst: -7.1,
    admet_pass: true,
  },
  {
    smiles: 'CCNC(=O)c1ccc(C)c(NC(=O)c2ccccc2Cl)c1',
    name: 'Chlorobenzamide ethylaminobenzamide', formula: 'C17H17ClN2O2', seed: 4,
    qed: 0.88, mw: 317, logp: 3.65, lipinski: 0, tanimoto: 0.58,
    mmff_strain: 44.5,
    vina_wt: -7.6, vina_t790m: -7.6, vina_c797s: -6.9, vina_worst: -6.9,
    smina_wt: -7.6, smina_t790m: -7.6, smina_c797s: -6.8, smina_worst: -6.8,
    admet_pass: true,
  },
];

// SELFIES GA reference
export const selfiesGaBest: Molecule = {
  smiles: 'Cc1ccccc1NOC(=O)Cc1ccccc1-c1ccccc1',
  name: 'SELFIES GA best (Phase 3)', formula: 'C21H19NO2',
  qed: 0.689, mw: 317, logp: 4.77, lipinski: 0, tanimoto: 0.41,
  vina_wt: -8.1, vina_t790m: -7.2, vina_c797s: -7.2, vina_worst: -7.2,
  smina_wt: -8.1, smina_t790m: -7.2, smina_c797s: -7.1, smina_worst: -7.1,
  admet_pass: false, admet_notes: 'Brenk alert: N-O single bond',
};

// Docking replicates
export const dockingReplicates = {
  reinvent_seed2: {
    values: [-7.3, -7.2, -6.7, -7.0, -6.7, -7.3, -7.4, -7.0, -7.2, -7.1],
    mean: -7.10, std: 0.22, ci_low: -7.23, ci_high: -6.96,
  },
  selfies_ga: {
    values: [-7.1, -7.2, -6.9, -7.0, -7.0, -6.5, -7.1, -7.0, -7.0, -7.1],
    mean: -6.97, std: 0.19, ci_low: -7.09, ci_high: -6.85,
  },
};

// Statistics
export const stats = {
  p_value: 0.20,
  cohens_d: 0.63,
  mann_whitney_p: 0.07,
  vina_worst_mean: -7.02,
  vina_worst_std: 0.17,
  smina_worst_mean: -6.92,
  smina_worst_std: 0.17,
  reinvent_validity: 97.5,
  reinvent_drug_like: 97.0,
  chembl_total: 2854815,
  chembl_filtered: 2309738,
  erlotinib_binding: -6.4,
};

"""
ADMET profiling using RDKit descriptors and medicinal chemistry filters.

Computes drug-likeness rules, PAINS alerts, Brenk structural alerts,
and ADMET-relevant properties for candidate molecules.
"""

from dataclasses import dataclass, asdict
from rdkit import Chem, RDLogger
from rdkit.Chem import Descriptors, FilterCatalog, rdMolDescriptors

RDLogger.logger().setLevel(RDLogger.ERROR)

# Build PAINS filter catalog
_pains_params = FilterCatalog.FilterCatalogParams()
_pains_params.AddCatalog(FilterCatalog.FilterCatalogParams.FilterCatalogs.PAINS)
PAINS_CATALOG = FilterCatalog.FilterCatalog(_pains_params)

# Build Brenk filter catalog (unwanted structural alerts)
_brenk_params = FilterCatalog.FilterCatalogParams()
_brenk_params.AddCatalog(FilterCatalog.FilterCatalogParams.FilterCatalogs.BRENK)
BRENK_CATALOG = FilterCatalog.FilterCatalog(_brenk_params)


@dataclass
class ADMETProfile:
    smiles: str
    name: str = ''

    # Basic properties
    mw: float = 0.0
    logp: float = 0.0
    hbd: int = 0
    hba: int = 0
    tpsa: float = 0.0
    rotatable_bonds: int = 0
    num_rings: int = 0
    num_aromatic_rings: int = 0
    heavy_atoms: int = 0
    fraction_csp3: float = 0.0

    # Drug-likeness rules
    lipinski_violations: int = 0
    lipinski_pass: bool = True
    veber_pass: bool = True          # RotBonds <= 10, TPSA <= 140
    ghose_pass: bool = True          # MW 160-480, LogP -0.4-5.6, atoms 20-70, MR 40-130
    egan_pass: bool = True           # LogP <= 5.88, TPSA <= 131.6

    # Structural alerts
    pains_alerts: int = 0
    pains_descriptions: list = None
    brenk_alerts: int = 0
    brenk_descriptions: list = None

    # Lead-likeness (Rule of 3 for fragments)
    lead_like: bool = True           # MW <= 450, LogP <= 4.5, HBD <= 5, HBA <= 8

    # Overall verdict
    pass_all_filters: bool = True

    def to_dict(self):
        d = asdict(self)
        return d


def compute_admet(smiles: str, name: str = '') -> ADMETProfile:
    """Compute full ADMET profile for a molecule."""
    mol = Chem.MolFromSmiles(smiles)
    if mol is None:
        return ADMETProfile(smiles=smiles, name=name, pass_all_filters=False)

    profile = ADMETProfile(smiles=smiles, name=name)

    # Basic properties
    profile.mw = round(Descriptors.MolWt(mol), 1)
    profile.logp = round(Descriptors.MolLogP(mol), 2)
    profile.hbd = Descriptors.NumHDonors(mol)
    profile.hba = Descriptors.NumHAcceptors(mol)
    profile.tpsa = round(Descriptors.TPSA(mol), 1)
    profile.rotatable_bonds = Descriptors.NumRotatableBonds(mol)
    profile.num_rings = Descriptors.RingCount(mol)
    profile.num_aromatic_rings = Descriptors.NumAromaticRings(mol)
    profile.heavy_atoms = mol.GetNumHeavyAtoms()
    profile.fraction_csp3 = round(Descriptors.FractionCSP3(mol), 3)

    # Lipinski Rule of 5
    violations = 0
    if profile.mw > 500: violations += 1
    if profile.logp > 5: violations += 1
    if profile.hbd > 5: violations += 1
    if profile.hba > 10: violations += 1
    profile.lipinski_violations = violations
    profile.lipinski_pass = violations <= 1

    # Veber rules (oral bioavailability)
    profile.veber_pass = profile.rotatable_bonds <= 10 and profile.tpsa <= 140

    # Ghose filter
    mr = Descriptors.MolMR(mol)
    profile.ghose_pass = (160 <= profile.mw <= 480 and
                          -0.4 <= profile.logp <= 5.6 and
                          20 <= profile.heavy_atoms <= 70 and
                          40 <= mr <= 130)

    # Egan filter (absorption)
    profile.egan_pass = profile.logp <= 5.88 and profile.tpsa <= 131.6

    # Lead-likeness
    profile.lead_like = (profile.mw <= 450 and profile.logp <= 4.5 and
                         profile.hbd <= 5 and profile.hba <= 8)

    # PAINS alerts
    pains_matches = PAINS_CATALOG.GetMatches(mol)
    profile.pains_alerts = len(pains_matches)
    profile.pains_descriptions = [m.GetDescription() for m in pains_matches]

    # Brenk alerts
    brenk_matches = BRENK_CATALOG.GetMatches(mol)
    profile.brenk_alerts = len(brenk_matches)
    profile.brenk_descriptions = [m.GetDescription() for m in brenk_matches]

    # Overall
    profile.pass_all_filters = (profile.lipinski_pass and
                                 profile.veber_pass and
                                 profile.pains_alerts == 0 and
                                 profile.brenk_alerts == 0)

    return profile


def profile_molecules(molecules: list) -> list:
    """Profile a list of (smiles, name) tuples."""
    print(f"ADMET PROFILING ({len(molecules)} molecules)")
    print("=" * 80)

    profiles = []
    for smi, name in molecules:
        p = compute_admet(smi, name)
        profiles.append(p)

        alerts = []
        if not p.lipinski_pass: alerts.append('Lipinski')
        if not p.veber_pass: alerts.append('Veber')
        if p.pains_alerts > 0: alerts.append(f'PAINS({p.pains_alerts})')
        if p.brenk_alerts > 0: alerts.append(f'Brenk({p.brenk_alerts})')

        status = "PASS" if p.pass_all_filters else f"FAIL: {', '.join(alerts)}"

        print(f"\n{name}: {smi}")
        print(f"  MW={p.mw}  LogP={p.logp}  HBD={p.hbd}  HBA={p.hba}  "
              f"TPSA={p.tpsa}  RotB={p.rotatable_bonds}  Fsp3={p.fraction_csp3}")
        print(f"  Lipinski={'PASS' if p.lipinski_pass else 'FAIL'}  "
              f"Veber={'PASS' if p.veber_pass else 'FAIL'}  "
              f"Ghose={'PASS' if p.ghose_pass else 'FAIL'}  "
              f"Egan={'PASS' if p.egan_pass else 'FAIL'}  "
              f"Lead-like={'Yes' if p.lead_like else 'No'}")
        print(f"  PAINS: {p.pains_alerts} alerts  Brenk: {p.brenk_alerts} alerts")
        if p.pains_descriptions:
            print(f"    PAINS: {', '.join(p.pains_descriptions)}")
        if p.brenk_descriptions:
            print(f"    Brenk: {', '.join(p.brenk_descriptions)}")
        print(f"  Overall: {status}")

    # Summary
    n_pass = sum(1 for p in profiles if p.pass_all_filters)
    print(f"\n{'='*80}")
    print(f"SUMMARY: {n_pass}/{len(profiles)} pass all filters")

    return profiles

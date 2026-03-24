"""
ChEMBL data download, filtering, and train/val/test splitting.

Downloads ChEMBL compound SMILES, filters for drug-like molecules,
and produces tokenized splits for VAE training.
"""

import gzip
import os
import random
from pathlib import Path

from rdkit import Chem, RDLogger
from rdkit.Chem import Descriptors

from .tokenizer import SmilesTokenizer

# Suppress RDKit warnings during bulk processing
RDLogger.logger().setLevel(RDLogger.ERROR)

DATA_DIR = Path(__file__).parent.parent / 'data' / 'chembl'

# ChEMBL 35 SMILES download URL
CHEMBL_URL = 'https://ftp.ebi.ac.uk/pub/databases/chembl/ChEMBLdb/latest/chembl_36_chemreps.txt.gz'

# Allowed elements (atomic numbers) — organic drug-like only
ALLOWED_ATOMS = {6, 7, 8, 9, 15, 16, 17, 35}  # C, N, O, F, P, S, Cl, Br

# Filtering thresholds (Lipinski-inspired for drug-like space)
MW_MIN = 200
MW_MAX = 600
LOGP_MIN = -2.0
LOGP_MAX = 6.0
HBA_MAX = 10
HBD_MAX = 5
MAX_SMILES_LEN = 120  # Critical for VAE — longer sequences hurt reconstruction

# Random seed for reproducibility
SEED = 42


def download_chembl(output_path: Path = None) -> Path:
    """Download ChEMBL SMILES file if not already present."""
    if output_path is None:
        output_path = DATA_DIR / 'chembl_36_chemreps.txt.gz'

    if output_path.exists():
        print(f"ChEMBL file already exists: {output_path}")
        return output_path

    output_path.parent.mkdir(parents=True, exist_ok=True)
    print(f"Downloading ChEMBL from {CHEMBL_URL}...")
    print("(This is ~200MB and may take a few minutes)")

    import requests
    response = requests.get(CHEMBL_URL, stream=True)
    response.raise_for_status()

    total = int(response.headers.get('content-length', 0))
    downloaded = 0

    with open(output_path, 'wb') as f:
        for chunk in response.iter_content(chunk_size=8192 * 16):
            f.write(chunk)
            downloaded += len(chunk)
            if total > 0:
                pct = downloaded / total * 100
                print(f"\r  {downloaded / 1e6:.1f} / {total / 1e6:.1f} MB ({pct:.0f}%)", end='', flush=True)
    print()
    print(f"Downloaded to {output_path}")
    return output_path


def _is_drug_like(mol) -> bool:
    """Check if molecule passes drug-likeness filters."""
    if mol is None:
        return False

    # Element check
    for atom in mol.GetAtoms():
        if atom.GetAtomicNum() not in ALLOWED_ATOMS:
            return False

    # Property filters
    mw = Descriptors.MolWt(mol)
    if mw < MW_MIN or mw > MW_MAX:
        return False

    logp = Descriptors.MolLogP(mol)
    if logp < LOGP_MIN or logp > LOGP_MAX:
        return False

    if Descriptors.NumHDonors(mol) > HBD_MAX:
        return False
    if Descriptors.NumHAcceptors(mol) > HBA_MAX:
        return False

    return True


def extract_and_filter(gz_path: Path, output_path: Path = None) -> Path:
    """Extract SMILES from ChEMBL, filter for drug-like, write one per line."""
    if output_path is None:
        output_path = DATA_DIR / 'chembl_smiles.txt'

    if output_path.exists():
        line_count = sum(1 for _ in open(output_path))
        print(f"Filtered SMILES already exists: {output_path} ({line_count:,} molecules)")
        return output_path

    print(f"Extracting and filtering from {gz_path}...")
    total = 0
    kept = 0
    seen_smiles = set()

    with gzip.open(gz_path, 'rt') as fin, open(output_path, 'w') as fout:
        header = fin.readline()  # skip header
        # Find SMILES column index
        cols = header.strip().split('\t')
        try:
            smi_idx = cols.index('canonical_smiles')
        except ValueError:
            # Fallback: try common positions
            smi_idx = 1  # typically chembl_id, canonical_smiles, ...

        for line in fin:
            total += 1
            if total % 500000 == 0:
                print(f"  Processed {total:,} compounds, kept {kept:,}...")

            parts = line.strip().split('\t')
            if len(parts) <= smi_idx:
                continue

            smiles = parts[smi_idx].strip()
            if not smiles or len(smiles) > MAX_SMILES_LEN:
                continue

            # Parse and canonicalize
            mol = Chem.MolFromSmiles(smiles)
            if mol is None:
                continue

            canonical = Chem.MolToSmiles(mol)
            if canonical in seen_smiles:
                continue
            if len(canonical) > MAX_SMILES_LEN:
                continue

            if not _is_drug_like(mol):
                continue

            seen_smiles.add(canonical)
            fout.write(canonical + '\n')
            kept += 1

    print(f"Filtered: {kept:,} / {total:,} compounds kept ({kept/max(1,total)*100:.1f}%)")
    return output_path


def split_data(smiles_path: Path, train_ratio: float = 0.90,
               val_ratio: float = 0.05) -> tuple[Path, Path, Path]:
    """Split filtered SMILES into train/val/test sets."""
    train_path = DATA_DIR / 'train.txt'
    val_path = DATA_DIR / 'val.txt'
    test_path = DATA_DIR / 'test.txt'

    if train_path.exists() and val_path.exists() and test_path.exists():
        n_train = sum(1 for _ in open(train_path))
        n_val = sum(1 for _ in open(val_path))
        n_test = sum(1 for _ in open(test_path))
        print(f"Splits already exist: train={n_train:,}, val={n_val:,}, test={n_test:,}")
        return train_path, val_path, test_path

    print("Splitting data into train/val/test...")
    with open(smiles_path) as f:
        all_smiles = [line.strip() for line in f if line.strip()]

    random.seed(SEED)
    random.shuffle(all_smiles)

    n = len(all_smiles)
    n_train = int(n * train_ratio)
    n_val = int(n * val_ratio)

    train = all_smiles[:n_train]
    val = all_smiles[n_train:n_train + n_val]
    test = all_smiles[n_train + n_val:]

    for path, data in [(train_path, train), (val_path, val), (test_path, test)]:
        with open(path, 'w') as f:
            for smi in data:
                f.write(smi + '\n')

    print(f"Split: train={len(train):,}, val={len(val):,}, test={len(test):,}")
    return train_path, val_path, test_path


def build_tokenizer(train_path: Path, max_len: int = 120) -> SmilesTokenizer:
    """Build and save tokenizer from training data."""
    vocab_path = DATA_DIR / 'vocab.json'

    if vocab_path.exists():
        tok = SmilesTokenizer.load(str(vocab_path))
        print(f"Loaded existing tokenizer: vocab_size={tok.vocab_size}, max_len={tok.max_len}")
        return tok

    print("Building tokenizer vocabulary...")
    with open(train_path) as f:
        train_smiles = [line.strip() for line in f if line.strip()]

    tok = SmilesTokenizer(max_len=max_len)
    tok.build_vocab(train_smiles)

    tok.save(str(vocab_path))
    print(f"Tokenizer built: vocab_size={tok.vocab_size}, max_len={tok.max_len}")
    print(f"Saved to {vocab_path}")

    # Validation: round-trip test
    n_ok = 0
    n_test = min(1000, len(train_smiles))
    for smi in train_smiles[:n_test]:
        encoded = tok.encode(smi)
        decoded = tok.decode(encoded)
        if decoded == smi:
            n_ok += 1

    print(f"Round-trip test: {n_ok}/{n_test} exact matches ({n_ok/n_test*100:.1f}%)")
    return tok


def run_pipeline(max_len: int = 120):
    """Run the full data preparation pipeline."""
    gz_path = download_chembl()
    smiles_path = extract_and_filter(gz_path)
    train_path, val_path, test_path = split_data(smiles_path)
    tokenizer = build_tokenizer(train_path, max_len=max_len)

    print("\n=== Data Pipeline Complete ===")
    print(f"  Filtered SMILES: {smiles_path}")
    print(f"  Train: {train_path}")
    print(f"  Val: {val_path}")
    print(f"  Test: {test_path}")
    print(f"  Vocab: {DATA_DIR / 'vocab.json'}")
    print(f"  Vocab size: {tokenizer.vocab_size}")
    return tokenizer

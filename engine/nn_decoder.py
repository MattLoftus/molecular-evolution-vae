"""
Nearest-neighbor decoder: bypass the autoregressive decoder entirely.

Pre-encode a large set of real molecules into latent space, then
decode by finding the nearest neighbor. This guarantees:
- 100% validity (every output is a real molecule)
- Chemically meaningful interpolation (z-space preserves structure)
- No exposure bias or degenerate outputs

The tradeoff: we can only produce molecules in the reference set.
But with 2M+ ChEMBL molecules, this is a rich enough space for
meaningful drug design evolution.
"""

import time
from pathlib import Path

import numpy as np
import torch
from rdkit import RDLogger

RDLogger.logger().setLevel(RDLogger.ERROR)

DATA_DIR = Path(__file__).parent.parent / 'data'


class NNDecoder:
    """Nearest-neighbor decoder using pre-encoded molecule database."""

    def __init__(self, smiles: list, z_vectors: np.ndarray):
        """
        Args:
            smiles: list of SMILES strings (N,)
            z_vectors: numpy array of latent vectors (N, latent_dim)
        """
        self.smiles = smiles
        self.z_vectors = z_vectors  # (N, latent_dim), float32
        self.n = len(smiles)
        print(f"NNDecoder: {self.n:,} molecules, latent_dim={z_vectors.shape[1]}")

    def decode(self, z: np.ndarray) -> str:
        """Find nearest molecule to z-vector."""
        # L2 distance to all reference points
        dists = np.sum((self.z_vectors - z) ** 2, axis=1)
        idx = np.argmin(dists)
        return self.smiles[idx]

    def decode_batch(self, z_batch: np.ndarray) -> list:
        """Decode a batch of z-vectors."""
        # Vectorized L2 distances: (batch, N)
        # z_batch: (B, D), self.z_vectors: (N, D)
        # dists[i,j] = ||z_batch[i] - z_vectors[j]||^2
        results = []
        for z in z_batch:
            results.append(self.decode(z))
        return results

    def save(self, path: str):
        """Save pre-encoded database."""
        np.savez_compressed(path,
                            smiles=np.array(self.smiles, dtype=object),
                            z_vectors=self.z_vectors)

    @classmethod
    def load(cls, path: str) -> 'NNDecoder':
        """Load pre-encoded database."""
        data = np.load(path, allow_pickle=True)
        return cls(smiles=list(data['smiles']), z_vectors=data['z_vectors'])


def build_nn_decoder(model, tokenizer, device,
                     smiles_path: str = None,
                     max_molecules: int = 200000,
                     batch_size: int = 512) -> NNDecoder:
    """Pre-encode training molecules to build NN decoder.

    Args:
        model: trained VAE model
        tokenizer: SMILES tokenizer
        device: torch device
        smiles_path: path to SMILES file (default: training set)
        max_molecules: max number of molecules to encode
        batch_size: encoding batch size
    """
    if smiles_path is None:
        smiles_path = str(DATA_DIR / 'chembl' / 'train.txt')

    cache_path = str(DATA_DIR / 'models' / 'nn_decoder.npz')
    cache = Path(cache_path)
    if cache.exists():
        print(f"Loading cached NN decoder from {cache_path}")
        return NNDecoder.load(cache_path)

    print(f"Building NN decoder from {smiles_path}...")
    with open(smiles_path) as f:
        all_smiles = [line.strip() for line in f if line.strip()]
    if max_molecules > 0:
        all_smiles = all_smiles[:max_molecules]

    print(f"  Encoding {len(all_smiles):,} molecules...")
    model.eval()
    all_z = []
    valid_smiles = []
    t0 = time.time()

    with torch.no_grad():
        for i in range(0, len(all_smiles), batch_size):
            batch_smi = all_smiles[i:i + batch_size]
            encoded = [tokenizer.encode(s) for s in batch_smi]
            x = torch.tensor(encoded, dtype=torch.long, device=device)
            z = model.encode(x)  # (batch, latent_dim)
            all_z.append(z.cpu().numpy())
            valid_smiles.extend(batch_smi)

            if (i // batch_size) % 50 == 0 and i > 0:
                elapsed = time.time() - t0
                rate = len(valid_smiles) / elapsed
                print(f"    {len(valid_smiles):,}/{len(all_smiles):,} "
                      f"({len(valid_smiles)/len(all_smiles)*100:.0f}%) "
                      f"[{rate:.0f} mol/s]")

    z_matrix = np.concatenate(all_z, axis=0).astype(np.float32)
    elapsed = time.time() - t0
    print(f"  Done: {len(valid_smiles):,} molecules encoded in {elapsed:.1f}s")

    decoder = NNDecoder(valid_smiles, z_matrix)
    decoder.save(cache_path)
    print(f"  Cached to {cache_path}")
    return decoder

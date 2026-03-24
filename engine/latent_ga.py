"""
Latent-space genetic algorithm operators.

Crossover = interpolation between latent vectors.
Mutation = Gaussian noise in latent space.
Every operation stays in the smooth drug-like manifold
learned by the VAE.
"""

import random
from dataclasses import dataclass, field
from typing import Optional

import numpy as np
from rdkit import Chem

from .properties import MoleculeProperties


@dataclass
class LatentIndividual:
    """An individual in the latent-space GA."""
    z: np.ndarray                          # latent vector (latent_dim,)
    smiles: str = ''                       # decoded SMILES (cached)
    mol: object = None                     # RDKit Mol (cached)
    fitness: float = 0.0
    scores: dict = field(default_factory=dict)
    properties: Optional[MoleculeProperties] = None
    fingerprint: object = None
    valid: bool = False                    # whether z decoded to valid molecule


def crossover_latent(z1: np.ndarray, z2: np.ndarray) -> tuple:
    """Crossover via weighted interpolation in latent space.

    Produces two children by interpolating between parents
    at random mixing ratios. This creates smooth transitions
    between molecular structures.
    """
    alpha = random.uniform(0.25, 0.75)  # avoid extremes
    child1 = alpha * z1 + (1 - alpha) * z2
    child2 = (1 - alpha) * z1 + alpha * z2
    return child1, child2


def mutate_latent(z: np.ndarray, noise_scale: float = 0.5) -> np.ndarray:
    """Mutation via Gaussian noise in latent space.

    The VAE latent space is regularized to ~N(0,1), so noise_scale
    controls the fraction of a standard deviation we perturb by.
    """
    noise = np.random.normal(0, noise_scale, size=z.shape)
    return z + noise


def random_z(latent_dim: int) -> np.ndarray:
    """Sample a random point from the prior N(0,1)."""
    return np.random.normal(0, 1, size=(latent_dim,)).astype(np.float32)


def encode_smiles(smiles: str, model, tokenizer, device) -> Optional[np.ndarray]:
    """Encode a SMILES string to its latent vector."""
    import torch
    try:
        encoded = tokenizer.encode(smiles)
        x = torch.tensor([encoded], dtype=torch.long, device=device)
        with torch.no_grad():
            z = model.encode(x)
        return z[0].cpu().numpy()
    except Exception:
        return None


def decode_z_to_smiles(z: np.ndarray, model, tokenizer, device) -> Optional[str]:
    """Decode a latent vector to a SMILES string."""
    import torch
    try:
        z_tensor = torch.tensor(z, dtype=torch.float32, device=device).unsqueeze(0)
        with torch.no_grad():
            token_ids = model.decode_z(z_tensor)
        smiles = tokenizer.decode(token_ids[0].cpu().tolist())
        return smiles if smiles else None
    except Exception:
        return None


def decode_and_validate(z: np.ndarray, model, tokenizer, device,
                        nn_decoder=None) -> tuple:
    """Decode z to SMILES, validate with RDKit.

    If nn_decoder is provided, uses nearest-neighbor lookup (always valid).
    Otherwise falls back to autoregressive decoding.
    """
    if nn_decoder is not None:
        smiles = nn_decoder.decode(z)
    else:
        smiles = decode_z_to_smiles(z, model, tokenizer, device)

    if smiles is None:
        return None, None
    mol = Chem.MolFromSmiles(smiles)
    if mol is None or mol.GetNumHeavyAtoms() < 3:
        return None, None
    canonical = Chem.MolToSmiles(mol)
    return canonical, mol

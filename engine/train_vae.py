"""
VAE training loop with KL annealing, checkpointing, and metrics logging.
"""

import json
import time
from pathlib import Path

import numpy as np
import torch
from torch.utils.data import Dataset, DataLoader

from rdkit import RDLogger
RDLogger.logger().setLevel(RDLogger.ERROR)

from .tokenizer import SmilesTokenizer
from .vae_model import SmilesVAE

DATA_DIR = Path(__file__).parent.parent / 'data'
MODEL_DIR = DATA_DIR / 'models'


class SmilesDataset(Dataset):
    """PyTorch dataset for pre-tokenized SMILES (tensor in memory)."""

    def __init__(self, smiles_path: str, tokenizer: SmilesTokenizer, max_samples: int = 0):
        with open(smiles_path) as f:
            smiles_list = [line.strip() for line in f if line.strip()]
        if max_samples > 0:
            smiles_list = smiles_list[:max_samples]
        self.smiles = smiles_list
        # Pre-tokenize everything into a single tensor for fast access
        print(f"  Pre-tokenizing {len(smiles_list):,} molecules...", end='', flush=True)
        encoded = [tokenizer.encode(s) for s in smiles_list]
        self.data = torch.tensor(encoded, dtype=torch.long)
        print(f" done ({self.data.shape})")

    def __len__(self):
        return self.data.size(0)

    def __getitem__(self, idx):
        return self.data[idx]


def get_device():
    """Select best available device."""
    if torch.backends.mps.is_available():
        return torch.device('mps')
    elif torch.cuda.is_available():
        return torch.device('cuda')
    return torch.device('cpu')


def _kl_beta(epoch: int, warmup_epochs: int = 20) -> float:
    """Linear KL annealing: 0 → 1 over warmup_epochs."""
    if epoch >= warmup_epochs:
        return 1.0
    return epoch / warmup_epochs


def _compute_metrics(model, dataloader, device, beta, tokenizer,
                     max_batches: int = 50) -> dict:
    """Compute validation metrics on a subset of data."""
    model.eval()
    total_loss = 0
    total_recon = 0
    total_kl = 0
    total_correct = 0
    total_tokens = 0
    n_batches = 0

    with torch.no_grad():
        for batch in dataloader:
            if n_batches >= max_batches:
                break
            batch = batch.to(device)
            logits, mu, logvar = model(batch)
            loss, recon, kl = SmilesVAE.loss_fn(logits, batch, mu, logvar, beta)

            total_loss += loss.item()
            total_recon += recon.item()
            total_kl += kl.item()

            # Token-level accuracy
            preds = logits.argmax(dim=-1)
            total_correct += (preds == batch).sum().item()
            total_tokens += batch.numel()
            n_batches += 1

    n = max(1, n_batches)
    return {
        'loss': total_loss / n,
        'recon_loss': total_recon / n,
        'kl_loss': total_kl / n,
        'token_accuracy': total_correct / max(1, total_tokens),
    }


def _check_validity(model, tokenizer, device, n_samples: int = 200) -> float:
    """Sample random z-vectors, decode, check RDKit validity."""
    from rdkit import Chem
    from rdkit import RDLogger
    RDLogger.logger().setLevel(RDLogger.ERROR)

    model.eval()
    valid = 0

    with torch.no_grad():
        z = torch.randn(n_samples, model.latent_dim, device=device)
        token_ids = model.decode_z(z)

        for i in range(n_samples):
            smiles = tokenizer.decode(token_ids[i].cpu().tolist())
            mol = Chem.MolFromSmiles(smiles)
            if mol is not None and mol.GetNumAtoms() > 0:
                valid += 1

    return valid / n_samples


def _check_reconstruction(model, tokenizer, device,
                          smiles_list: list, n: int = 200) -> float:
    """Check exact SMILES reconstruction rate."""
    model.eval()
    correct = 0
    n = min(n, len(smiles_list))

    with torch.no_grad():
        for smi in smiles_list[:n]:
            encoded = torch.tensor([tokenizer.encode(smi)], dtype=torch.long, device=device)
            mu, _ = model.encoder(encoded)
            decoded_ids = model.decode_z(mu)
            decoded_smi = tokenizer.decode(decoded_ids[0].cpu().tolist())
            if decoded_smi == smi:
                correct += 1

    return correct / n


def train(epochs: int = 50, latent_dim: int = 256, batch_size: int = 256,
          lr: float = 1e-3, kl_warmup: int = 20, decoder_hidden: int = 501,
          decoder_layers: int = 3, max_len: int = 120,
          checkpoint_every: int = 5, subset: int = 0,
          word_dropout: float = 0.5):
    """Train the SMILES VAE.

    Args:
        epochs: Number of training epochs
        latent_dim: Dimensionality of latent space
        batch_size: Training batch size
        lr: Initial learning rate
        kl_warmup: Epochs for KL annealing warmup
        decoder_hidden: GRU hidden dimension
        decoder_layers: Number of GRU layers
        max_len: Max SMILES sequence length
        checkpoint_every: Save checkpoint every N epochs
        subset: If > 0, use only this many training samples (for fast iteration)
        word_dropout: Fraction of input tokens to mask during teacher forcing (0-1)
    """
    device = get_device()
    print(f"Device: {device}")

    # Load tokenizer
    vocab_path = DATA_DIR / 'chembl' / 'vocab.json'
    if not vocab_path.exists():
        raise FileNotFoundError(f"Tokenizer not found at {vocab_path}. Run 'python -m engine data-prep' first.")
    tokenizer = SmilesTokenizer.load(str(vocab_path))
    print(f"Tokenizer: vocab_size={tokenizer.vocab_size}, max_len={tokenizer.max_len}")

    # Load datasets
    train_path = DATA_DIR / 'chembl' / 'train.txt'
    val_path = DATA_DIR / 'chembl' / 'val.txt'

    val_sub = min(subset // 10, 0) if subset > 0 else 0
    train_dataset = SmilesDataset(str(train_path), tokenizer, max_samples=subset)
    val_dataset = SmilesDataset(str(val_path), tokenizer, max_samples=subset // 10 if subset > 0 else 0)
    print(f"Dataset: train={len(train_dataset):,}, val={len(val_dataset):,}")

    train_loader = DataLoader(train_dataset, batch_size=batch_size, shuffle=True,
                              num_workers=0, pin_memory=False)
    val_loader = DataLoader(val_dataset, batch_size=batch_size, shuffle=False,
                            num_workers=0, pin_memory=False)

    # Build model
    model = SmilesVAE(
        vocab_size=tokenizer.vocab_size,
        max_len=max_len,
        latent_dim=latent_dim,
        decoder_hidden=decoder_hidden,
        decoder_layers=decoder_layers,
    ).to(device)

    n_params = sum(p.numel() for p in model.parameters())
    print(f"Model: {n_params:,} parameters")

    optimizer = torch.optim.Adam(model.parameters(), lr=lr)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=epochs)

    MODEL_DIR.mkdir(parents=True, exist_ok=True)
    metrics_path = MODEL_DIR / 'training_metrics.json'
    best_val_loss = float('inf')
    all_metrics = []

    # Load val SMILES for reconstruction check
    with open(val_path) as f:
        val_smiles = [line.strip() for line in f if line.strip()]

    print(f"\nTraining for {epochs} epochs, KL warmup over {kl_warmup} epochs")
    print(f"{'='*80}")

    for epoch in range(epochs):
        model.train()
        epoch_start = time.time()
        beta = _kl_beta(epoch, kl_warmup)

        train_loss = 0
        train_recon = 0
        train_kl = 0
        n_batches = 0

        for batch in train_loader:
            batch = batch.to(device)
            optimizer.zero_grad()

            logits, mu, logvar = model(batch, word_dropout=word_dropout)
            loss, recon, kl = SmilesVAE.loss_fn(logits, batch, mu, logvar, beta)

            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            optimizer.step()

            train_loss += loss.item()
            train_recon += recon.item()
            train_kl += kl.item()
            n_batches += 1

        scheduler.step()
        elapsed = time.time() - epoch_start

        # Compute metrics
        train_metrics = {
            'loss': train_loss / n_batches,
            'recon_loss': train_recon / n_batches,
            'kl_loss': train_kl / n_batches,
        }
        val_metrics = _compute_metrics(model, val_loader, device, beta, tokenizer)

        # Check validity and reconstruction every 5 epochs
        validity = -1.0
        recon_rate = -1.0
        if epoch % 5 == 0 or epoch == epochs - 1:
            validity = _check_validity(model, tokenizer, device)
            recon_rate = _check_reconstruction(model, tokenizer, device, val_smiles)

        epoch_metrics = {
            'epoch': epoch,
            'beta': round(beta, 4),
            'lr': scheduler.get_last_lr()[0],
            'train': {k: round(v, 4) for k, v in train_metrics.items()},
            'val': {k: round(v, 4) for k, v in val_metrics.items()},
            'validity_rate': round(validity, 4) if validity >= 0 else None,
            'reconstruction_rate': round(recon_rate, 4) if recon_rate >= 0 else None,
            'elapsed_sec': round(elapsed, 1),
        }
        all_metrics.append(epoch_metrics)

        # Print progress
        validity_str = f"  valid={validity:.1%}" if validity >= 0 else ""
        recon_str = f"  recon={recon_rate:.1%}" if recon_rate >= 0 else ""
        print(f"Epoch {epoch:3d}/{epochs}  "
              f"train={train_metrics['loss']:.1f} (r={train_metrics['recon_loss']:.1f} k={train_metrics['kl_loss']:.1f})  "
              f"val={val_metrics['loss']:.1f} (r={val_metrics['recon_loss']:.1f} k={val_metrics['kl_loss']:.1f})  "
              f"tok_acc={val_metrics['token_accuracy']:.1%}  "
              f"β={beta:.2f}{validity_str}{recon_str}  "
              f"[{elapsed:.0f}s]")

        # Save best model
        if val_metrics['loss'] < best_val_loss:
            best_val_loss = val_metrics['loss']
            torch.save({
                'epoch': epoch,
                'model_state_dict': model.state_dict(),
                'optimizer_state_dict': optimizer.state_dict(),
                'val_loss': best_val_loss,
                'config': {
                    'vocab_size': tokenizer.vocab_size,
                    'max_len': max_len,
                    'latent_dim': latent_dim,
                    'decoder_hidden': decoder_hidden,
                    'decoder_layers': decoder_layers,
                },
            }, MODEL_DIR / 'vae_best.pt')
            print(f"  → Saved best model (val_loss={best_val_loss:.1f})")

        # Periodic checkpoint
        if checkpoint_every > 0 and (epoch + 1) % checkpoint_every == 0:
            torch.save({
                'epoch': epoch,
                'model_state_dict': model.state_dict(),
                'optimizer_state_dict': optimizer.state_dict(),
                'val_loss': val_metrics['loss'],
                'config': {
                    'vocab_size': tokenizer.vocab_size,
                    'max_len': max_len,
                    'latent_dim': latent_dim,
                    'decoder_hidden': decoder_hidden,
                    'decoder_layers': decoder_layers,
                },
            }, MODEL_DIR / f'vae_epoch_{epoch}.pt')

        # Save metrics
        with open(metrics_path, 'w') as f:
            json.dump(all_metrics, f, indent=2)

    print(f"\n{'='*80}")
    print(f"Training complete. Best val loss: {best_val_loss:.1f}")
    print(f"Model saved to: {MODEL_DIR / 'vae_best.pt'}")
    print(f"Metrics saved to: {metrics_path}")
    return model, tokenizer


def load_trained_model(checkpoint_path: str = None, device=None):
    """Load a trained VAE model from checkpoint."""
    if checkpoint_path is None:
        checkpoint_path = str(MODEL_DIR / 'vae_best.pt')
    if device is None:
        device = get_device()

    checkpoint = torch.load(checkpoint_path, map_location=device, weights_only=True)
    config = checkpoint['config']

    model = SmilesVAE(
        vocab_size=config['vocab_size'],
        max_len=config['max_len'],
        latent_dim=config['latent_dim'],
        decoder_hidden=config['decoder_hidden'],
        decoder_layers=config['decoder_layers'],
    ).to(device)
    model.load_state_dict(checkpoint['model_state_dict'])
    model.eval()

    tokenizer = SmilesTokenizer.load(str(DATA_DIR / 'chembl' / 'vocab.json'))
    return model, tokenizer, device

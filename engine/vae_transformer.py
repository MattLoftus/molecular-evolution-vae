"""
VAE with Transformer decoder — ablation experiment.

Same Conv1D encoder as the GRU VAE, but replaces the GRU decoder
with a Transformer decoder. This isolates the decoder architecture
as the critical variable for SMILES generation quality.

If this works: the GRU was the problem, not the VAE framework.
If this fails: VAE frameworks are fundamentally problematic for SMILES.
"""

import json
import math
import time
from pathlib import Path

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import DataLoader

from rdkit import Chem, RDLogger
RDLogger.logger().setLevel(RDLogger.ERROR)

from .vae_model import SmilesEncoder  # reuse the Conv1D encoder
from .tokenizer import SmilesTokenizer, PAD, START, END
from .train_vae import SmilesDataset, get_device

DATA_DIR = Path(__file__).parent.parent / 'data'
MODEL_DIR = DATA_DIR / 'models'


class TransformerVAEDecoder(nn.Module):
    """Transformer decoder for VAE: z + teacher-forced tokens → logits."""

    def __init__(self, vocab_size: int, max_len: int, latent_dim: int,
                 d_model: int = 256, n_heads: int = 8, n_layers: int = 4,
                 dropout: float = 0.1):
        super().__init__()
        self.vocab_size = vocab_size
        self.max_len = max_len
        self.d_model = d_model

        # Token + position embeddings
        self.token_emb = nn.Embedding(vocab_size, d_model)
        self.pos_emb = nn.Embedding(max_len, d_model)

        # Project z to sequence of memory vectors for cross-attention
        self.z_proj = nn.Linear(latent_dim, d_model)

        # Transformer decoder with cross-attention to z
        layer = nn.TransformerDecoderLayer(
            d_model=d_model, nhead=n_heads, dim_feedforward=d_model * 4,
            dropout=dropout, batch_first=True, norm_first=True,
        )
        self.transformer = nn.TransformerDecoder(layer, num_layers=n_layers)
        self.ln_f = nn.LayerNorm(d_model)
        self.head = nn.Linear(d_model, vocab_size, bias=False)

        # Causal mask
        mask = torch.triu(torch.ones(max_len, max_len), diagonal=1).bool()
        self.register_buffer('causal_mask', mask)

    def forward(self, z, target_tokens=None, temperature=1.0):
        """Decode with teacher forcing or autoregressive.

        Args:
            z: (batch, latent_dim) latent vector
            target_tokens: (batch, max_len) for teacher forcing, None for autoregressive
            temperature: sampling temperature for autoregressive mode
        """
        B = z.size(0)

        # z becomes the "memory" for cross-attention (1 token of context)
        memory = self.z_proj(z).unsqueeze(1)  # (B, 1, d_model)

        if target_tokens is not None:
            # Teacher forcing
            T = target_tokens.size(1)
            pos = torch.arange(T, device=z.device).unsqueeze(0)
            h = self.token_emb(target_tokens) + self.pos_emb(pos)
            h = self.transformer(h, memory, tgt_mask=self.causal_mask[:T, :T])
            h = self.ln_f(h)
            return self.head(h)
        else:
            # Autoregressive
            tokens = torch.ones(B, 1, dtype=torch.long, device=z.device)  # <start>
            all_tokens = []

            for t in range(self.max_len):
                pos = torch.arange(tokens.size(1), device=z.device).unsqueeze(0)
                h = self.token_emb(tokens) + self.pos_emb(pos)
                T = tokens.size(1)
                h = self.transformer(h, memory, tgt_mask=self.causal_mask[:T, :T])
                h = self.ln_f(h)
                logits = self.head(h[:, -1, :])  # last position

                scaled = logits / max(temperature, 1e-8)
                probs = F.softmax(scaled, dim=-1)
                next_token = torch.multinomial(probs, 1)
                all_tokens.append(next_token)
                tokens = torch.cat([tokens, next_token], dim=1)

            return torch.cat(all_tokens, dim=1)  # (B, max_len)


class TransformerVAE(nn.Module):
    """VAE with Conv1D encoder + Transformer decoder."""

    def __init__(self, vocab_size: int, max_len: int, latent_dim: int = 256,
                 d_model: int = 256, n_heads: int = 8, n_layers: int = 4):
        super().__init__()
        self.vocab_size = vocab_size
        self.max_len = max_len
        self.latent_dim = latent_dim

        self.encoder = SmilesEncoder(vocab_size, max_len, latent_dim)
        self.decoder = TransformerVAEDecoder(
            vocab_size, max_len, latent_dim, d_model, n_heads, n_layers)

    def reparameterize(self, mu, logvar):
        std = torch.exp(0.5 * logvar)
        eps = torch.randn_like(std)
        return mu + eps * std

    def forward(self, x, word_dropout: float = 0.0):
        mu, logvar = self.encoder(x)
        z = self.reparameterize(mu, logvar)

        if word_dropout > 0 and self.training:
            mask = torch.bernoulli(torch.full_like(x, word_dropout, dtype=torch.float))
            corrupted = x.clone()
            corrupted[mask.bool()] = 0
            logits = self.decoder(z, target_tokens=corrupted)
        else:
            logits = self.decoder(z, target_tokens=x)

        return logits, mu, logvar

    def encode(self, x):
        mu, _ = self.encoder(x)
        return mu

    def decode_z(self, z, temperature=1.0):
        return self.decoder(z, target_tokens=None, temperature=temperature)

    @staticmethod
    def loss_fn(logits, targets, mu, logvar, beta=1.0):
        recon_loss = F.cross_entropy(
            logits.reshape(-1, logits.size(-1)),
            targets.reshape(-1),
            reduction='sum'
        ) / logits.size(0)
        kl_loss = -0.5 * torch.sum(1 + logvar - mu.pow(2) - logvar.exp()) / logits.size(0)
        return recon_loss + beta * kl_loss, recon_loss, kl_loss


def train_transformer_vae(epochs: int = 20, latent_dim: int = 256,
                           batch_size: int = 256, lr: float = 3e-4,
                           kl_warmup: int = 10, word_dropout: float = 0.5,
                           subset: int = 200000):
    """Train Transformer VAE and compare to GRU VAE."""
    device = get_device()
    print(f"Device: {device}")

    vocab_path = DATA_DIR / 'chembl' / 'vocab.json'
    tokenizer = SmilesTokenizer.load(str(vocab_path))

    train_path = DATA_DIR / 'chembl' / 'train.txt'
    val_path = DATA_DIR / 'chembl' / 'val.txt'
    train_dataset = SmilesDataset(str(train_path), tokenizer, max_samples=subset)
    val_dataset = SmilesDataset(str(val_path), tokenizer, max_samples=subset // 10)
    print(f"Dataset: train={len(train_dataset):,}, val={len(val_dataset):,}")

    train_loader = DataLoader(train_dataset, batch_size=batch_size, shuffle=True)
    val_loader = DataLoader(val_dataset, batch_size=batch_size, shuffle=False)

    model = TransformerVAE(
        vocab_size=tokenizer.vocab_size, max_len=tokenizer.max_len,
        latent_dim=latent_dim,
    ).to(device)

    n_params = sum(p.numel() for p in model.parameters())
    print(f"Transformer VAE: {n_params:,} parameters")

    optimizer = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=0.01)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=epochs)

    best_val_loss = float('inf')
    metrics = []

    print(f"\nTraining for {epochs} epochs (KL warmup={kl_warmup}, word_dropout={word_dropout})")
    print("=" * 70)

    for epoch in range(epochs):
        model.train()
        t0 = time.time()
        beta = min(1.0, epoch / kl_warmup) if kl_warmup > 0 else 1.0

        total_loss = total_recon = total_kl = 0
        n_batches = 0

        for batch in train_loader:
            batch = batch.to(device)
            optimizer.zero_grad()
            logits, mu, logvar = model(batch, word_dropout=word_dropout)
            loss, recon, kl = TransformerVAE.loss_fn(logits, batch, mu, logvar, beta)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            optimizer.step()
            total_loss += loss.item()
            total_recon += recon.item()
            total_kl += kl.item()
            n_batches += 1

        scheduler.step()

        # Validation
        model.eval()
        val_loss = val_recon = val_kl = 0
        val_n = 0
        with torch.no_grad():
            for batch in val_loader:
                batch = batch.to(device)
                logits, mu, logvar = model(batch)
                loss, recon, kl = TransformerVAE.loss_fn(logits, batch, mu, logvar, beta)
                val_loss += loss.item()
                val_recon += recon.item()
                val_kl += kl.item()
                val_n += 1

        # Check validity every 5 epochs
        validity = drug_like = recon_rate = -1.0
        if epoch % 5 == 0 or epoch == epochs - 1:
            valid_count = dl_count = recon_count = 0
            n_test = 200
            with torch.no_grad():
                # Random sampling validity
                z = torch.randn(n_test, latent_dim, device=device)
                tokens = model.decode_z(z, temperature=1.0)
                for i in range(n_test):
                    smi = tokenizer.decode(tokens[i].cpu().tolist())
                    mol = Chem.MolFromSmiles(smi)
                    if mol and mol.GetNumAtoms() > 0:
                        valid_count += 1
                        from rdkit.Chem import Descriptors
                        if 5 <= mol.GetNumHeavyAtoms() <= 50 and Descriptors.RingCount(mol) > 0:
                            dl_count += 1

                # Reconstruction
                with open(val_path) as f:
                    val_smiles = [l.strip() for l in f][:200]
                for smi in val_smiles[:100]:
                    enc = torch.tensor([tokenizer.encode(smi)], dtype=torch.long, device=device)
                    mu_enc, _ = model.encoder(enc)
                    dec_tokens = model.decode_z(mu_enc, temperature=0.5)
                    dec_smi = tokenizer.decode(dec_tokens[0].cpu().tolist())
                    if dec_smi == smi:
                        recon_count += 1

            validity = valid_count / n_test
            drug_like = dl_count / n_test
            recon_rate = recon_count / 100

        elapsed = time.time() - t0
        tl = total_loss / n_batches
        vl = val_loss / max(1, val_n)
        vk = val_kl / max(1, val_n)

        epoch_data = {
            'epoch': epoch, 'train_loss': round(tl, 3),
            'val_loss': round(vl, 3), 'val_kl': round(vk, 3),
            'beta': round(beta, 3),
            'validity': round(validity, 3) if validity >= 0 else None,
            'drug_like': round(drug_like, 3) if drug_like >= 0 else None,
            'recon_rate': round(recon_rate, 3) if recon_rate >= 0 else None,
        }
        metrics.append(epoch_data)

        v_str = f"  valid={validity:.1%}  drug={drug_like:.1%}  recon={recon_rate:.1%}" if validity >= 0 else ""
        print(f"Epoch {epoch:2d}/{epochs}  "
              f"train={tl:.2f}  val={vl:.2f} (kl={vk:.1f})  "
              f"beta={beta:.2f}{v_str}  [{elapsed:.0f}s]")

        if vl < best_val_loss:
            best_val_loss = vl
            torch.save({
                'epoch': epoch,
                'model_state_dict': model.state_dict(),
                'val_loss': best_val_loss,
                'config': {
                    'vocab_size': tokenizer.vocab_size, 'max_len': tokenizer.max_len,
                    'latent_dim': latent_dim,
                },
            }, MODEL_DIR / 'transformer_vae_best.pt')
            print(f"  -> Saved best model")

    with open(MODEL_DIR / 'transformer_vae_metrics.json', 'w') as f:
        json.dump(metrics, f, indent=2)

    print(f"\n{'='*70}")
    print(f"Transformer VAE training complete. Best val loss: {best_val_loss:.3f}")

    return model, tokenizer

"""
PCF-VAE-inspired implementation.

Key insight from PCF-VAE (2025): posterior collapse is caused by
paired symbols in SMILES (parentheses, ring digits) that GRU decoders
can't generate reliably. GenSMILES removes these paired symbols.

We use SELFIES tokenization as our paired-symbol-free representation
(same principle as GenSMILES — every token is independent, no matching
required). This lets us test whether the representation change fixes
collapse while keeping everything else identical to our GRU VAE.

If this works: confirms PCF-VAE's insight that representation matters.
If REINVENT still beats it: practical comparison with fixed VAE.
"""

import json
import math
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import Dataset, DataLoader

import selfies as sf
from rdkit import Chem, RDLogger
RDLogger.logger().setLevel(RDLogger.ERROR)

from .train_vae import get_device

DATA_DIR = Path(__file__).parent.parent / 'data'
MODEL_DIR = DATA_DIR / 'models'


# ---------------------------------------------------------------------------
# SELFIES tokenizer (paired-symbol-free, like GenSMILES)
# ---------------------------------------------------------------------------

class SelfiesTokenizer:
    """SELFIES tokenizer — every token is independent, no matching required."""

    PAD = '<pad>'
    START = '<start>'
    END = '<end>'
    UNK = '<unk>'

    def __init__(self, max_len: int = 80):
        self.max_len = max_len
        self.token_to_idx = {}
        self.idx_to_token = {}
        self.vocab_size = 0

    def build_vocab(self, smiles_list: list):
        """Build SELFIES vocabulary from SMILES list."""
        token_set = set()
        for smi in smiles_list:
            try:
                sel = sf.encoder(smi)
                if sel:
                    tokens = list(sf.split_selfies(sel))
                    token_set.update(tokens)
            except Exception:
                continue

        sorted_tokens = [self.PAD, self.START, self.END, self.UNK] + sorted(token_set)
        self.token_to_idx = {t: i for i, t in enumerate(sorted_tokens)}
        self.idx_to_token = {i: t for t, i in self.token_to_idx.items()}
        self.vocab_size = len(sorted_tokens)
        return self

    def encode(self, smiles: str) -> list:
        """SMILES → SELFIES → padded integer sequence."""
        try:
            sel = sf.encoder(smiles)
            if sel is None:
                return [0] * self.max_len
            tokens = list(sf.split_selfies(sel))
        except Exception:
            return [0] * self.max_len

        unk_idx = self.token_to_idx[self.UNK]
        ids = [self.token_to_idx[self.START]]
        for t in tokens[:self.max_len - 2]:
            ids.append(self.token_to_idx.get(t, unk_idx))
        ids.append(self.token_to_idx[self.END])

        pad_idx = self.token_to_idx[self.PAD]
        while len(ids) < self.max_len:
            ids.append(pad_idx)
        return ids

    def decode(self, ids: list) -> str:
        """Integer sequence → SELFIES → SMILES."""
        tokens = []
        for idx in ids:
            token = self.idx_to_token.get(idx, self.UNK)
            if token == self.END:
                break
            if token in (self.PAD, self.START, self.UNK):
                continue
            tokens.append(token)
        selfies_str = ''.join(tokens)
        try:
            smiles = sf.decoder(selfies_str)
            return smiles if smiles else ''
        except Exception:
            return ''

    def save(self, path: str):
        with open(path, 'w') as f:
            json.dump({'max_len': self.max_len, 'token_to_idx': self.token_to_idx}, f)

    @classmethod
    def load(cls, path: str) -> 'SelfiesTokenizer':
        with open(path) as f:
            data = json.load(f)
        tok = cls(max_len=data['max_len'])
        tok.token_to_idx = data['token_to_idx']
        tok.idx_to_token = {int(i): t for t, i in tok.token_to_idx.items()}
        tok.vocab_size = len(tok.token_to_idx)
        return tok


# ---------------------------------------------------------------------------
# PCF-style VAE with GRU + SELFIES
# ---------------------------------------------------------------------------

class PCFVAE(nn.Module):
    """GRU VAE with SELFIES tokenization (PCF-VAE-inspired)."""

    def __init__(self, vocab_size: int, max_len: int, latent_dim: int = 256,
                 hidden_dim: int = 512, n_layers: int = 3):
        super().__init__()
        self.vocab_size = vocab_size
        self.max_len = max_len
        self.latent_dim = latent_dim
        self.hidden_dim = hidden_dim
        self.n_layers = n_layers

        # Encoder: bidirectional GRU
        self.encoder_emb = nn.Embedding(vocab_size, latent_dim)
        self.encoder_gru = nn.GRU(latent_dim, hidden_dim, n_layers,
                                   batch_first=True, bidirectional=True)
        self.fc_mu = nn.Linear(hidden_dim * 2, latent_dim)
        self.fc_logvar = nn.Linear(hidden_dim * 2, latent_dim)

        # Decoder: unidirectional GRU with teacher forcing
        self.decoder_emb = nn.Embedding(vocab_size, latent_dim)
        self.z_to_hidden = nn.Linear(latent_dim, hidden_dim * n_layers)
        self.decoder_gru = nn.GRU(latent_dim, hidden_dim, n_layers,
                                   batch_first=True)
        self.decoder_out = nn.Linear(hidden_dim, vocab_size)

    def encode(self, x):
        emb = self.encoder_emb(x)
        _, h = self.encoder_gru(emb)
        # Concatenate forward and backward final hidden states
        h = torch.cat([h[-2], h[-1]], dim=1)
        return self.fc_mu(h), self.fc_logvar(h)

    def reparameterize(self, mu, logvar):
        std = torch.exp(0.5 * logvar)
        return mu + std * torch.randn_like(std)

    def decode_teacher(self, z, target):
        """Decode with teacher forcing."""
        h = self.z_to_hidden(z).reshape(-1, self.n_layers, self.hidden_dim)
        h = h.permute(1, 0, 2).contiguous()
        emb = self.decoder_emb(target)
        output, _ = self.decoder_gru(emb, h)
        return self.decoder_out(output)

    def decode_autoregressive(self, z, temperature=1.0):
        """Decode autoregressively (no teacher forcing)."""
        B = z.size(0)
        h = self.z_to_hidden(z).reshape(-1, self.n_layers, self.hidden_dim)
        h = h.permute(1, 0, 2).contiguous()

        token = torch.ones(B, 1, dtype=torch.long, device=z.device)  # <start>
        tokens = []

        for _ in range(self.max_len):
            emb = self.decoder_emb(token)
            output, h = self.decoder_gru(emb, h)
            logits = self.decoder_out(output[:, -1, :])
            scaled = logits / max(temperature, 1e-8)
            probs = F.softmax(scaled, dim=-1)
            token = torch.multinomial(probs, 1)
            tokens.append(token)

        return torch.cat(tokens, dim=1)

    def forward(self, x, word_dropout=0.0):
        mu, logvar = self.encode(x)
        z = self.reparameterize(mu, logvar)

        if word_dropout > 0 and self.training:
            mask = torch.bernoulli(torch.full_like(x, word_dropout, dtype=torch.float))
            corrupted = x.clone()
            corrupted[mask.bool()] = 0
            logits = self.decode_teacher(z, corrupted)
        else:
            logits = self.decode_teacher(z, x)

        return logits, mu, logvar

    @staticmethod
    def loss_fn(logits, targets, mu, logvar, alpha=1.0):
        recon = F.cross_entropy(
            logits.reshape(-1, logits.size(-1)),
            targets.reshape(-1),
            ignore_index=0,  # ignore PAD
            reduction='sum'
        ) / logits.size(0)
        kl = -0.5 * torch.sum(1 + logvar - mu.pow(2) - logvar.exp()) / logits.size(0)
        return recon + alpha * kl, recon, kl


# ---------------------------------------------------------------------------
# Training
# ---------------------------------------------------------------------------

class SelfiesDataset(Dataset):
    def __init__(self, smiles_path: str, tokenizer: SelfiesTokenizer, max_samples: int = 0):
        with open(smiles_path) as f:
            smiles_list = [l.strip() for l in f if l.strip()]
        if max_samples > 0:
            smiles_list = smiles_list[:max_samples]
        print(f"  Pre-tokenizing {len(smiles_list):,} molecules (SELFIES)...", end='', flush=True)
        self.data = torch.tensor([tokenizer.encode(s) for s in smiles_list], dtype=torch.long)
        print(f" done ({self.data.shape})")

    def __len__(self):
        return self.data.size(0)

    def __getitem__(self, idx):
        return self.data[idx]


def train_pcf_vae(epochs: int = 30, latent_dim: int = 256, batch_size: int = 256,
                  lr: float = 1e-3, kl_warmup: int = 15, word_dropout: float = 0.3,
                  subset: int = 200000):
    """Train PCF-style VAE with SELFIES tokenization."""
    device = get_device()
    print(f"Device: {device}")

    # Build SELFIES tokenizer
    selfies_vocab_path = DATA_DIR / 'chembl' / 'selfies_vocab.json'
    train_path = DATA_DIR / 'chembl' / 'train.txt'
    val_path = DATA_DIR / 'chembl' / 'val.txt'

    if selfies_vocab_path.exists():
        tokenizer = SelfiesTokenizer.load(str(selfies_vocab_path))
        print(f"Loaded SELFIES tokenizer: vocab={tokenizer.vocab_size}")
    else:
        print("Building SELFIES vocabulary...")
        with open(train_path) as f:
            train_smiles = [l.strip() for l in f][:subset]
        tokenizer = SelfiesTokenizer(max_len=80)
        tokenizer.build_vocab(train_smiles)
        tokenizer.save(str(selfies_vocab_path))
        print(f"SELFIES vocab: {tokenizer.vocab_size} tokens")

    train_dataset = SelfiesDataset(str(train_path), tokenizer, max_samples=subset)
    val_dataset = SelfiesDataset(str(val_path), tokenizer, max_samples=subset // 10)
    print(f"Dataset: train={len(train_dataset):,}, val={len(val_dataset):,}")

    train_loader = DataLoader(train_dataset, batch_size=batch_size, shuffle=True)
    val_loader = DataLoader(val_dataset, batch_size=batch_size)

    model = PCFVAE(
        vocab_size=tokenizer.vocab_size, max_len=tokenizer.max_len,
        latent_dim=latent_dim,
    ).to(device)

    n_params = sum(p.numel() for p in model.parameters())
    print(f"PCF-VAE (SELFIES): {n_params:,} parameters")

    optimizer = torch.optim.Adam(model.parameters(), lr=lr)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=epochs)

    best_val_loss = float('inf')
    metrics = []

    print(f"\nTraining for {epochs} epochs (KL warmup={kl_warmup}, word_dropout={word_dropout})")
    print("=" * 70)

    for epoch in range(epochs):
        model.train()
        t0 = time.time()
        alpha = min(1.0, epoch / kl_warmup) if kl_warmup > 0 else 1.0

        total_loss = total_recon = total_kl = 0
        n_batches = 0

        for batch in train_loader:
            batch = batch.to(device)
            optimizer.zero_grad()
            logits, mu, logvar = model(batch, word_dropout=word_dropout)
            loss, recon, kl = PCFVAE.loss_fn(logits, batch, mu, logvar, alpha)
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
        val_loss = val_kl = 0
        val_n = 0
        with torch.no_grad():
            for batch in val_loader:
                batch = batch.to(device)
                logits, mu, logvar = model(batch)
                loss, _, kl = PCFVAE.loss_fn(logits, batch, mu, logvar, alpha)
                val_loss += loss.item()
                val_kl += kl.item()
                val_n += 1

        # Check validity every 5 epochs
        validity = drug_like = recon_rate = -1.0
        if epoch % 5 == 0 or epoch == epochs - 1:
            valid_count = dl_count = recon_count = 0
            n_test = 200
            with torch.no_grad():
                z = torch.randn(n_test, latent_dim, device=device)
                tokens = model.decode_autoregressive(z, temperature=1.0)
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
                    val_smiles = [l.strip() for l in f][:100]
                for smi in val_smiles[:100]:
                    enc = torch.tensor([tokenizer.encode(smi)], dtype=torch.long, device=device)
                    mu_enc, _ = model.encode(enc)
                    dec_tokens = model.decode_autoregressive(mu_enc, temperature=0.5)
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
            'val_loss': round(vl, 3), 'val_kl': round(vk, 1),
            'alpha': round(alpha, 3),
            'validity': round(validity, 3) if validity >= 0 else None,
            'drug_like': round(drug_like, 3) if drug_like >= 0 else None,
            'recon_rate': round(recon_rate, 3) if recon_rate >= 0 else None,
        }
        metrics.append(epoch_data)

        v_str = f"  valid={validity:.1%}  drug={drug_like:.1%}  recon={recon_rate:.1%}" if validity >= 0 else ""
        print(f"Epoch {epoch:2d}/{epochs}  train={tl:.2f}  val={vl:.2f} (kl={vk:.1f})  "
              f"α={alpha:.2f}{v_str}  [{elapsed:.0f}s]")

        if vl < best_val_loss:
            best_val_loss = vl
            torch.save({
                'epoch': epoch, 'model_state_dict': model.state_dict(),
                'val_loss': best_val_loss,
                'config': {'vocab_size': tokenizer.vocab_size, 'max_len': tokenizer.max_len,
                           'latent_dim': latent_dim},
            }, MODEL_DIR / 'pcf_vae_best.pt')
            print(f"  -> Saved best model")

    with open(MODEL_DIR / 'pcf_vae_metrics.json', 'w') as f:
        json.dump(metrics, f, indent=2)

    print(f"\n{'='*70}")
    print(f"PCF-VAE training complete. Best val loss: {best_val_loss:.3f}")
    return model, tokenizer

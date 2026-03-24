"""
REINVENT-style molecular generation.

Pre-train a character-level SMILES language model on ChEMBL, then
fine-tune with REINFORCE using docking score + drug-likeness as reward.

This generates genuinely novel molecules (not retrieved from a database),
which is the key advantage over the NN-decoder approach.

Architecture: Small GPT (Transformer decoder-only) over SMILES characters.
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

from rdkit import Chem, RDLogger
RDLogger.logger().setLevel(RDLogger.ERROR)

from .tokenizer import SmilesTokenizer, PAD, START, END
from .properties import compute_properties, sa_score_normalized, morgan_fingerprint

DATA_DIR = Path(__file__).parent.parent / 'data'
MODEL_DIR = DATA_DIR / 'models'


# ---------------------------------------------------------------------------
# Model
# ---------------------------------------------------------------------------

class SmilesGPT(nn.Module):
    """Small GPT for SMILES generation.

    Transformer decoder-only model. Generates SMILES one character at a time,
    autoregressively. Much better than GRU for long-range dependencies
    (matching parentheses, ring closures).
    """

    def __init__(self, vocab_size: int, max_len: int = 128,
                 d_model: int = 256, n_heads: int = 8, n_layers: int = 4,
                 dropout: float = 0.1):
        super().__init__()
        self.vocab_size = vocab_size
        self.max_len = max_len
        self.d_model = d_model

        self.token_emb = nn.Embedding(vocab_size, d_model)
        self.pos_emb = nn.Embedding(max_len, d_model)
        self.drop = nn.Dropout(dropout)

        layer = nn.TransformerDecoderLayer(
            d_model=d_model, nhead=n_heads, dim_feedforward=d_model * 4,
            dropout=dropout, batch_first=True, norm_first=True,
        )
        self.transformer = nn.TransformerDecoder(layer, num_layers=n_layers)
        self.ln_f = nn.LayerNorm(d_model)
        self.head = nn.Linear(d_model, vocab_size, bias=False)

        # Causal mask (registered as buffer, not parameter)
        mask = torch.triu(torch.ones(max_len, max_len), diagonal=1).bool()
        self.register_buffer('causal_mask', mask)

        self._init_weights()

    def _init_weights(self):
        for p in self.parameters():
            if p.dim() > 1:
                nn.init.xavier_uniform_(p)

    def forward(self, x):
        """Forward pass. x: (batch, seq_len) token indices → logits."""
        B, T = x.shape
        pos = torch.arange(T, device=x.device).unsqueeze(0)

        h = self.drop(self.token_emb(x) + self.pos_emb(pos))

        # Transformer decoder with causal mask (no encoder memory)
        # Use a dummy memory of zeros
        memory = torch.zeros(B, 1, self.d_model, device=x.device)
        h = self.transformer(h, memory, tgt_mask=self.causal_mask[:T, :T])
        h = self.ln_f(h)
        logits = self.head(h)  # (B, T, vocab_size)
        return logits

    @torch.no_grad()
    def sample(self, n: int, max_len: int = None, temperature: float = 1.0,
               top_k: int = 0, device=None):
        """Sample n SMILES sequences autoregressively.

        Returns:
            token_ids: (n, seq_len) tensor
            log_probs: (n,) tensor — log probability of each sequence
        """
        if max_len is None:
            max_len = self.max_len
        if device is None:
            device = next(self.parameters()).device

        self.eval()
        # Start with <start> token (idx 1)
        tokens = torch.ones(n, 1, dtype=torch.long, device=device)
        seq_log_probs = torch.zeros(n, device=device)
        finished = torch.zeros(n, dtype=torch.bool, device=device)

        for _ in range(max_len - 1):
            logits = self.forward(tokens)[:, -1, :]  # (n, vocab)
            scaled = logits / max(temperature, 1e-8)

            if top_k > 0:
                topk_vals, _ = torch.topk(scaled, top_k, dim=-1)
                scaled[scaled < topk_vals[:, -1:]] = float('-inf')

            probs = F.softmax(scaled, dim=-1)
            next_token = torch.multinomial(probs, 1)  # (n, 1)

            # Accumulate log probs (only for non-finished sequences)
            lp = torch.log(probs.gather(1, next_token).squeeze(1) + 1e-10)
            seq_log_probs += lp * (~finished).float()

            # Check for <end> token (idx 2)
            finished = finished | (next_token.squeeze(1) == 2)
            next_token[finished] = 0  # <pad>

            tokens = torch.cat([tokens, next_token], dim=1)

            if finished.all():
                break

        return tokens, seq_log_probs

    def sample_with_grad(self, n: int, max_len: int = None,
                         temperature: float = 1.0, device=None):
        """Sample with gradient tracking for REINFORCE.

        Returns:
            tokens: (n, seq_len) tensor (detached)
            log_probs: (n,) tensor (with gradients)
        """
        if max_len is None:
            max_len = self.max_len
        if device is None:
            device = next(self.parameters()).device

        self.train()
        tokens = torch.ones(n, 1, dtype=torch.long, device=device)
        seq_log_probs = torch.zeros(n, device=device)
        finished = torch.zeros(n, dtype=torch.bool, device=device)

        for _ in range(max_len - 1):
            logits = self.forward(tokens)[:, -1, :]
            scaled = logits / max(temperature, 1e-8)
            probs = F.softmax(scaled, dim=-1)

            # Sample (no grad through sampling, but grad through log_prob)
            with torch.no_grad():
                next_token = torch.multinomial(probs, 1)

            lp = torch.log(probs.gather(1, next_token).squeeze(1) + 1e-10)
            seq_log_probs = seq_log_probs + lp * (~finished).float()

            finished = finished | (next_token.squeeze(1) == 2)
            next_token_padded = next_token.clone()
            next_token_padded[finished] = 0

            tokens = torch.cat([tokens, next_token_padded], dim=1)

            if finished.all():
                break

        return tokens.detach(), seq_log_probs


# ---------------------------------------------------------------------------
# Dataset
# ---------------------------------------------------------------------------

class SmilesLMDataset(Dataset):
    """Dataset for language model training (next-token prediction)."""

    def __init__(self, smiles_path: str, tokenizer: SmilesTokenizer,
                 max_samples: int = 0):
        with open(smiles_path) as f:
            smiles_list = [line.strip() for line in f if line.strip()]
        if max_samples > 0:
            smiles_list = smiles_list[:max_samples]
        print(f"  Pre-tokenizing {len(smiles_list):,} molecules...", end='', flush=True)
        self.data = torch.tensor(
            [tokenizer.encode(s) for s in smiles_list], dtype=torch.long
        )
        print(f" done ({self.data.shape})")

    def __len__(self):
        return self.data.size(0)

    def __getitem__(self, idx):
        return self.data[idx]


# ---------------------------------------------------------------------------
# Pre-training
# ---------------------------------------------------------------------------

def pretrain(epochs: int = 10, batch_size: int = 256, subset: int = 0,
             d_model: int = 256, n_heads: int = 8, n_layers: int = 4,
             lr: float = 3e-4):
    """Pre-train SMILES language model on ChEMBL."""
    from .train_vae import get_device

    device = get_device()
    print(f"Device: {device}")

    # Load tokenizer
    vocab_path = DATA_DIR / 'chembl' / 'vocab.json'
    tokenizer = SmilesTokenizer.load(str(vocab_path))
    print(f"Tokenizer: vocab_size={tokenizer.vocab_size}")

    train_path = DATA_DIR / 'chembl' / 'train.txt'
    val_path = DATA_DIR / 'chembl' / 'val.txt'

    train_dataset = SmilesLMDataset(str(train_path), tokenizer, max_samples=subset)
    val_dataset = SmilesLMDataset(str(val_path), tokenizer,
                                  max_samples=subset // 10 if subset > 0 else 0)
    print(f"Dataset: train={len(train_dataset):,}, val={len(val_dataset):,}")

    train_loader = DataLoader(train_dataset, batch_size=batch_size, shuffle=True)
    val_loader = DataLoader(val_dataset, batch_size=batch_size, shuffle=False)

    model = SmilesGPT(
        vocab_size=tokenizer.vocab_size,
        max_len=tokenizer.max_len,
        d_model=d_model, n_heads=n_heads, n_layers=n_layers,
    ).to(device)

    n_params = sum(p.numel() for p in model.parameters())
    print(f"Model: {n_params:,} parameters")

    optimizer = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=0.01)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=epochs)
    pad_idx = tokenizer.token_to_idx[PAD]

    MODEL_DIR.mkdir(parents=True, exist_ok=True)
    best_val_loss = float('inf')
    metrics = []

    print(f"\nPre-training for {epochs} epochs")
    print(f"{'='*70}")

    for epoch in range(epochs):
        model.train()
        t0 = time.time()
        total_loss = 0
        n_batches = 0

        for batch in train_loader:
            batch = batch.to(device)
            # Input: all tokens except last; Target: all tokens except first
            inp = batch[:, :-1]
            tgt = batch[:, 1:]

            logits = model(inp)
            loss = F.cross_entropy(
                logits.reshape(-1, tokenizer.vocab_size),
                tgt.reshape(-1),
                ignore_index=pad_idx,
            )

            optimizer.zero_grad()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            optimizer.step()

            total_loss += loss.item()
            n_batches += 1

        scheduler.step()
        train_loss = total_loss / n_batches

        # Validation
        model.eval()
        val_loss = 0
        val_batches = 0
        with torch.no_grad():
            for batch in val_loader:
                batch = batch.to(device)
                inp = batch[:, :-1]
                tgt = batch[:, 1:]
                logits = model(inp)
                loss = F.cross_entropy(
                    logits.reshape(-1, tokenizer.vocab_size),
                    tgt.reshape(-1), ignore_index=pad_idx,
                )
                val_loss += loss.item()
                val_batches += 1
        val_loss = val_loss / max(1, val_batches)

        # Check validity every 2 epochs
        validity = -1.0
        if epoch % 2 == 0 or epoch == epochs - 1:
            tokens, _ = model.sample(200, temperature=1.0, device=device)
            valid = 0
            drug_like = 0
            for i in range(200):
                smi = tokenizer.decode(tokens[i].cpu().tolist())
                mol = Chem.MolFromSmiles(smi)
                if mol and mol.GetNumAtoms() > 0:
                    valid += 1
                    from rdkit.Chem import Descriptors
                    if 5 <= mol.GetNumHeavyAtoms() <= 50 and Descriptors.RingCount(mol) > 0:
                        drug_like += 1
            validity = valid / 200
            drug_like_rate = drug_like / 200

        elapsed = time.time() - t0
        epoch_data = {
            'epoch': epoch, 'train_loss': round(train_loss, 4),
            'val_loss': round(val_loss, 4),
            'validity': round(validity, 4) if validity >= 0 else None,
            'drug_like': round(drug_like_rate, 4) if validity >= 0 else None,
            'elapsed_sec': round(elapsed, 1),
        }
        metrics.append(epoch_data)

        v_str = f"  valid={validity:.1%}  drug={drug_like_rate:.1%}" if validity >= 0 else ""
        print(f"Epoch {epoch:2d}/{epochs}  "
              f"train={train_loss:.3f}  val={val_loss:.3f}  "
              f"ppl={math.exp(val_loss):.1f}{v_str}  [{elapsed:.0f}s]")

        if val_loss < best_val_loss:
            best_val_loss = val_loss
            torch.save({
                'epoch': epoch,
                'model_state_dict': model.state_dict(),
                'val_loss': best_val_loss,
                'config': {
                    'vocab_size': tokenizer.vocab_size,
                    'max_len': tokenizer.max_len,
                    'd_model': d_model, 'n_heads': n_heads, 'n_layers': n_layers,
                },
            }, MODEL_DIR / 'reinvent_prior.pt')
            print(f"  → Saved best model (val_loss={best_val_loss:.3f})")

    with open(MODEL_DIR / 'reinvent_pretrain_metrics.json', 'w') as f:
        json.dump(metrics, f, indent=2)

    print(f"\n{'='*70}")
    print(f"Pre-training complete. Best val loss: {best_val_loss:.3f} (ppl={math.exp(best_val_loss):.1f})")
    return model, tokenizer


def load_reinvent_model(checkpoint: str = None, device=None):
    """Load a pre-trained REINVENT model."""
    from .train_vae import get_device
    if device is None:
        device = get_device()
    if checkpoint is None:
        checkpoint = str(MODEL_DIR / 'reinvent_prior.pt')

    ckpt = torch.load(checkpoint, map_location=device, weights_only=True)

    if 'config' in ckpt:
        cfg = ckpt['config']
    else:
        # Fallback for agent checkpoints without config — load from prior
        prior_path = str(MODEL_DIR / 'reinvent_prior.pt')
        prior_ckpt = torch.load(prior_path, map_location=device, weights_only=True)
        cfg = prior_ckpt['config']

    model = SmilesGPT(
        vocab_size=cfg['vocab_size'], max_len=cfg['max_len'],
        d_model=cfg['d_model'], n_heads=cfg['n_heads'], n_layers=cfg['n_layers'],
    ).to(device)
    model.load_state_dict(ckpt['model_state_dict'])

    tokenizer = SmilesTokenizer.load(str(DATA_DIR / 'chembl' / 'vocab.json'))
    return model, tokenizer, device


# ---------------------------------------------------------------------------
# RL Fine-tuning (REINFORCE)
# ---------------------------------------------------------------------------

def compute_reward(smiles: str, target_name: str = 'none',
                    exhaustiveness: int = 4,
                    scaffold_hop: bool = False) -> float:
    """Compute reward for a generated SMILES.

    Reward = drug-likeness + binding affinity (if target specified).
    Invalid molecules get reward 0.

    For multi-target (e.g. 'EGFR_all'), uses worst-case binding
    across all variants — the molecule must bind ALL targets well.

    If scaffold_hop=True, penalizes similarity to known EGFR inhibitors.
    """
    mol = Chem.MolFromSmiles(smiles)
    if mol is None or mol.GetNumHeavyAtoms() < 3:
        return 0.0

    props = compute_properties(mol)
    sa = sa_score_normalized(mol)

    # Base reward: QED + SA
    reward = 0.5 * props.qed + 0.3 * sa

    # Size bonus (prefer 15-35 heavy atoms)
    n = mol.GetNumHeavyAtoms()
    if 15 <= n <= 35:
        reward += 0.1
    elif n < 10 or n > 50:
        reward *= 0.5

    # Ring bonus
    if props.num_aromatic_rings > 0:
        reward += 0.1

    # Scaffold hopping: penalize similarity to known EGFR inhibitors
    if scaffold_hop and target_name != 'none':
        try:
            from .references import get_reference_fps
            from .properties import scaffold_novelty_score
            # Get target family (strip _all, _resistant suffixes)
            ref_target = target_name.split('_')[0]
            ref_fps = get_reference_fps(ref_target)
            if ref_fps:
                novelty = scaffold_novelty_score(mol, ref_fps)
                # Penalize molecules too similar to known drugs (Tanimoto > 0.5)
                if novelty < 0.5:
                    reward *= (0.3 + 0.7 * novelty / 0.5)
                else:
                    reward *= (1.0 + 0.2 * (novelty - 0.5) / 0.5)  # up to 1.2x bonus
        except Exception:
            pass

    # Docking bonus
    if target_name != 'none':
        try:
            from .docking import (dock, dock_multi, multi_target_score,
                                  TARGETS, TARGET_GROUPS)

            if target_name in TARGET_GROUPS and len(TARGET_GROUPS[target_name]) > 1:
                # Multi-target: worst-case binding across all variants
                results = dock_multi(mol, target_name,
                                     exhaustiveness=exhaustiveness, timeout=60)
                binding = multi_target_score(results)
                reward += 0.5 * binding  # higher weight for multi-target
            elif target_name in TARGETS:
                result = dock(mol, target_name,
                              exhaustiveness=exhaustiveness, timeout=30)
                if result.success and result.affinity_kcal < 0:
                    binding = min(1.0, -result.affinity_kcal / 10.0)
                    reward += 0.4 * binding
        except Exception:
            pass

    return reward


def finetune(steps: int = 500, batch_size: int = 64, target: str = 'EGFR',
             lr: float = 1e-4, sigma: float = 60.0, exhaustiveness: int = 4,
             checkpoint: str = None, scaffold_hop: bool = False):
    """RL fine-tune with REINFORCE.

    Args:
        steps: number of RL steps
        batch_size: molecules sampled per step
        target: docking target ('none', 'EGFR', 'EGFR_all' for multi-target)
        lr: learning rate for RL
        sigma: reward scaling (higher = sharper selection)
        exhaustiveness: Vina docking exhaustiveness (4=fast, 8=default, 32=thorough)
        checkpoint: path to prior checkpoint (default: reinvent_prior.pt)
        scaffold_hop: if True, penalize similarity to known EGFR inhibitors
    """
    agent, tokenizer, device = load_reinvent_model(checkpoint)
    # Load prior (frozen copy for KL penalty)
    prior, _, _ = load_reinvent_model(checkpoint)
    prior.eval()
    for p in prior.parameters():
        p.requires_grad = False

    optimizer = torch.optim.Adam(agent.parameters(), lr=lr)

    out_dir = Path('results') / f'reinvent_{target.lower()}'
    out_dir.mkdir(parents=True, exist_ok=True)

    best_reward = 0
    best_smiles = ''
    metrics = []

    print(f"REINVENT RL fine-tuning: target={target}, steps={steps}, batch={batch_size}")
    print(f"{'='*70}")

    for step in range(steps):
        # Sample from agent
        tokens, agent_log_probs = agent.sample_with_grad(
            batch_size, temperature=1.0, device=device
        )

        # Compute prior log probs (for KL penalty)
        with torch.no_grad():
            prior_logits = prior(tokens[:, :-1])
            prior_log_probs_per_token = F.log_softmax(prior_logits, dim=-1)
            prior_lp = torch.zeros(batch_size, device=device)
            for t in range(tokens.size(1) - 1):
                prior_lp += prior_log_probs_per_token[:, t, :].gather(
                    1, tokens[:, t+1:t+2]
                ).squeeze(1) * (tokens[:, t+1] != 0).float()

        # Decode and compute rewards
        rewards = torch.zeros(batch_size, device=device)
        valid_count = 0
        step_smiles = []
        for i in range(batch_size):
            smi = tokenizer.decode(tokens[i].cpu().tolist())
            r = compute_reward(smi, target, exhaustiveness=exhaustiveness,
                               scaffold_hop=scaffold_hop)
            rewards[i] = r
            if r > 0:
                valid_count += 1
                step_smiles.append((smi, r))

        # REINVENT loss: maximize reward while staying close to prior
        # augmented_likelihood = prior_lp + sigma * reward
        # loss = -(augmented_likelihood - agent_log_probs)^2
        # This pushes agent_log_probs toward (prior_lp + sigma * reward)
        augmented_likelihood = prior_lp + sigma * rewards
        loss = torch.pow(augmented_likelihood - agent_log_probs, 2).mean()

        optimizer.zero_grad()
        loss.backward()
        torch.nn.utils.clip_grad_norm_(agent.parameters(), 1.0)
        optimizer.step()

        mean_reward = rewards.mean().item()
        max_reward = rewards.max().item()

        if step_smiles:
            step_smiles.sort(key=lambda x: x[1], reverse=True)
            if step_smiles[0][1] > best_reward:
                best_reward = step_smiles[0][1]
                best_smiles = step_smiles[0][0]

        step_data = {
            'step': step, 'mean_reward': round(mean_reward, 4),
            'max_reward': round(max_reward, 4),
            'valid_rate': round(valid_count / batch_size, 4),
            'best_smiles': best_smiles, 'best_reward': round(best_reward, 4),
        }
        metrics.append(step_data)

        if step % 10 == 0:
            top_smi = step_smiles[0][0][:50] if step_smiles else '(none)'
            print(f"Step {step:4d}: reward={mean_reward:.3f} (max={max_reward:.3f})  "
                  f"valid={valid_count}/{batch_size}  best={best_reward:.3f}  {top_smi}")

        # Checkpoint every 100 steps
        if (step + 1) % 100 == 0:
            torch.save({
                'step': step,
                'model_state_dict': agent.state_dict(),
                'best_reward': best_reward,
                'config': {
                    'vocab_size': tokenizer.vocab_size,
                    'max_len': tokenizer.max_len,
                    'd_model': agent.d_model, 'n_heads': agent.transformer.layers[0].self_attn.num_heads,
                    'n_layers': len(agent.transformer.layers),
                },
            }, MODEL_DIR / f'reinvent_agent_step{step+1}.pt')

    # Save final
    torch.save({
        'step': steps,
        'model_state_dict': agent.state_dict(),
        'best_reward': best_reward,
        'config': {
            'vocab_size': tokenizer.vocab_size,
            'max_len': tokenizer.max_len,
            'd_model': agent.d_model, 'n_heads': agent.transformer.layers[0].self_attn.num_heads,
            'n_layers': len(agent.transformer.layers),
        },
    }, MODEL_DIR / 'reinvent_agent.pt')

    with open(out_dir / 'metrics.json', 'w') as f:
        json.dump(metrics, f, indent=2)

    print(f"\n{'='*70}")
    print(f"RL fine-tuning complete.")
    print(f"Best molecule: {best_smiles}")
    print(f"Best reward: {best_reward:.4f}")
    print(f"Results saved to {out_dir}")

    return agent, tokenizer


# ---------------------------------------------------------------------------
# Sampling
# ---------------------------------------------------------------------------

def sample_molecules(n: int = 100, temperature: float = 1.0,
                     checkpoint: str = None):
    """Sample molecules from a trained model."""
    if checkpoint is None:
        # Try agent first, fall back to prior
        agent_path = MODEL_DIR / 'reinvent_agent.pt'
        prior_path = MODEL_DIR / 'reinvent_prior.pt'
        checkpoint = str(agent_path if agent_path.exists() else prior_path)

    model, tokenizer, device = load_reinvent_model(checkpoint)

    print(f"Sampling {n} molecules (T={temperature})...")
    tokens, log_probs = model.sample(n, temperature=temperature, device=device)

    valid = 0
    drug_like = 0
    for i in range(n):
        smi = tokenizer.decode(tokens[i].cpu().tolist())
        mol = Chem.MolFromSmiles(smi)
        if mol and mol.GetNumAtoms() > 0:
            valid += 1
            from rdkit.Chem import Descriptors
            na = mol.GetNumHeavyAtoms()
            nr = Descriptors.RingCount(mol)
            if 5 <= na <= 50 and nr > 0:
                drug_like += 1
                if drug_like <= 20:
                    qed = round(compute_properties(mol).qed, 3)
                    print(f"  {smi:60s}  QED={qed}  atoms={na}  rings={nr}")

    print(f"\nValidity: {valid}/{n} ({valid/n:.1%})")
    print(f"Drug-like: {drug_like}/{n} ({drug_like/n:.1%})")

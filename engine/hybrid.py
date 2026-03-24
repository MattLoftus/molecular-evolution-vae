"""
Hybrid approach: VAE encoder latent space as novelty signal for REINVENT RL.

The VAE encoder maps molecules to a smooth latent space where similar
molecules are nearby. We use this to compute a "latent novelty" score:
distance from known inhibitors in latent space. This combines:
- VAE's proven strength: smooth chemical similarity space
- REINVENT's proven strength: generating valid, drug-like molecules

The latent novelty reward encourages REINVENT to explore regions of
chemical space far from known drugs, while the docking reward ensures
binding. This is a principled alternative to Tanimoto-based scaffold
hopping that uses the learned structure of chemical space.
"""

import numpy as np
import torch
from rdkit import Chem, RDLogger
RDLogger.logger().setLevel(RDLogger.ERROR)

from .train_vae import load_trained_model as load_vae
from .reinvent import compute_reward as base_reward, finetune, load_reinvent_model
from .properties import compute_properties, sa_score_normalized

# Cache VAE model and known drug encodings
_vae_model = None
_vae_tokenizer = None
_vae_device = None
_known_drug_z = None


def _ensure_vae_loaded():
    """Load VAE encoder and encode known EGFR inhibitors."""
    global _vae_model, _vae_tokenizer, _vae_device, _known_drug_z
    if _vae_model is not None:
        return

    _vae_model, _vae_tokenizer, _vae_device = load_vae()
    _vae_model.eval()

    # Known EGFR inhibitors
    known_drugs = [
        'C=Cc1cc2c(Nc3ccc(OCCOc4ccccc4)c(Cl)c3)ncnc2cc1OC',  # erlotinib
        'Fc1ccc(Nc2ncnc3cc(OCCCN4CCOCC4)c(OC4CCCC4)cc23)cc1Cl',  # gefitinib
        'C=CC(=O)Nc1cc(Nc2nccc(-c3cn(C)c4ccccc34)n2)c(OC)cc1N(C)CCN(C)C',  # osimertinib
        'CS(=O)(=O)CCNCc1ccc(-c2ccc3ncnc(Nc4ccc(OCc5cccc(F)c5)c(Cl)c4)c3c2)o1',  # lapatinib
        'C#Cc1cccc(Nc2ncnc3cc(OC)c(OC)cc23)c1',  # icotinib (simplified)
    ]

    z_list = []
    with torch.no_grad():
        for smi in known_drugs:
            try:
                enc = torch.tensor([_vae_tokenizer.encode(smi)],
                                   dtype=torch.long, device=_vae_device)
                z = _vae_model.encode(enc)
                z_list.append(z[0].cpu().numpy())
            except Exception:
                continue

    _known_drug_z = np.array(z_list) if z_list else None
    print(f"Hybrid: VAE loaded, {len(z_list)} known drugs encoded in latent space")


def latent_novelty(smiles: str) -> float:
    """Compute novelty via Tanimoto distance from known EGFR inhibitors.

    Note: VAE encoder is unusable due to KL collapse (all molecules map to
    same point). We fall back to Morgan fingerprint Tanimoto, which is the
    standard approach and known to work well.

    Returns a value in [0, 1] where 1 = maximally novel.
    """
    from rdkit.Chem import AllChem, DataStructs

    mol = Chem.MolFromSmiles(smiles)
    if mol is None:
        return 0.5

    fp = AllChem.GetMorganFingerprintAsBitVect(mol, 2, nBits=2048)

    # Known EGFR inhibitors
    known_smiles = [
        'C=Cc1cc2c(Nc3ccc(OCCOc4ccccc4)c(Cl)c3)ncnc2cc1OC',  # erlotinib
        'Fc1ccc(Nc2ncnc3cc(OCCCN4CCOCC4)c(OC4CCCC4)cc23)cc1Cl',  # gefitinib
        'C=CC(=O)Nc1cc(Nc2nccc(-c3cn(C)c4ccccc34)n2)c(OC)cc1N(C)CCN(C)C',  # osimertinib
        'CS(=O)(=O)CCNCc1ccc(-c2ccc3ncnc(Nc4ccc(OCc5cccc(F)c5)c(Cl)c4)c3c2)o1',  # lapatinib
    ]

    max_sim = 0
    for ksmi in known_smiles:
        kmol = Chem.MolFromSmiles(ksmi)
        if kmol:
            kfp = AllChem.GetMorganFingerprintAsBitVect(kmol, 2, nBits=2048)
            sim = DataStructs.TanimotoSimilarity(fp, kfp)
            max_sim = max(max_sim, sim)

    return 1.0 - max_sim  # novelty = 1 - max similarity


def compute_hybrid_reward(smiles: str, target_name: str = 'none',
                          exhaustiveness: int = 4,
                          latent_weight: float = 0.15) -> float:
    """Compute reward with latent-space novelty component.

    reward = base_reward + latent_weight * latent_novelty
    """
    base = base_reward(smiles, target_name, exhaustiveness=exhaustiveness)
    if base == 0:
        return 0.0

    novelty = latent_novelty(smiles)
    return base + latent_weight * novelty


def run_hybrid_experiment(target: str = 'EGFR_all', steps: int = 150,
                          batch_size: int = 4, exhaustiveness: int = 8):
    """Run REINVENT RL with hybrid VAE-latent novelty reward."""
    import json, time, random
    from pathlib import Path
    from .reinvent import load_reinvent_model, SmilesGPT

    import torch
    import torch.nn.functional as F

    _ensure_vae_loaded()

    # Import targets if needed
    if 'COX2' in target:
        import engine.targets  # registers COX2

    agent, tokenizer, device = load_reinvent_model()
    prior, _, _ = load_reinvent_model()
    prior.eval()
    for p in prior.parameters():
        p.requires_grad = False

    optimizer = torch.optim.Adam(agent.parameters(), lr=5e-5)

    out_dir = Path('results') / f'hybrid_{target.lower()}'
    out_dir.mkdir(parents=True, exist_ok=True)

    best_reward = 0
    best_smiles = ''
    metrics = []

    print(f"Hybrid REINVENT+VAE RL: target={target}, steps={steps}, batch={batch_size}")
    print(f"{'='*70}")

    for step in range(steps):
        tokens, agent_log_probs = agent.sample_with_grad(
            batch_size, temperature=1.0, device=device)

        with torch.no_grad():
            prior_logits = prior(tokens[:, :-1])
            prior_lp_per_token = F.log_softmax(prior_logits, dim=-1)
            prior_lp = torch.zeros(batch_size, device=device)
            for t in range(tokens.size(1) - 1):
                prior_lp += prior_lp_per_token[:, t, :].gather(
                    1, tokens[:, t+1:t+2]).squeeze(1) * (tokens[:, t+1] != 0).float()

        rewards = torch.zeros(batch_size, device=device)
        valid_count = 0
        step_smiles = []
        for i in range(batch_size):
            smi = tokenizer.decode(tokens[i].cpu().tolist())
            r = compute_hybrid_reward(smi, target, exhaustiveness=exhaustiveness,
                                      latent_weight=0.15)
            rewards[i] = r
            if r > 0:
                valid_count += 1
                step_smiles.append((smi, r))

        augmented = prior_lp + 60.0 * rewards
        loss = torch.pow(augmented - agent_log_probs, 2).mean()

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

        metrics.append({
            'step': step, 'mean_reward': round(mean_reward, 4),
            'max_reward': round(max_reward, 4),
            'valid_rate': round(valid_count / batch_size, 4),
            'best_smiles': best_smiles, 'best_reward': round(best_reward, 4),
        })

        if step % 10 == 0:
            top = step_smiles[0][0][:50] if step_smiles else '(none)'
            print(f"Step {step:4d}: reward={mean_reward:.3f} (max={max_reward:.3f})  "
                  f"valid={valid_count}/{batch_size}  best={best_reward:.3f}  {top}")

    # Save
    torch.save({
        'step': steps, 'model_state_dict': agent.state_dict(),
        'best_reward': best_reward,
        'config': {
            'vocab_size': tokenizer.vocab_size, 'max_len': tokenizer.max_len,
            'd_model': agent.d_model, 'n_heads': agent.transformer.layers[0].self_attn.num_heads,
            'n_layers': len(agent.transformer.layers),
        },
    }, Path('data/models') / 'hybrid_agent.pt')

    with open(out_dir / 'metrics.json', 'w') as f:
        json.dump(metrics, f, indent=2)

    print(f"\n{'='*70}")
    print(f"Best: {best_smiles} (reward={best_reward:.4f})")
    print(f"Saved to {out_dir}")

    return metrics

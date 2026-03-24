"""
SMILES Variational Autoencoder.

Architecture follows Gomez-Bombarelli et al. 2018:
  Encoder: Conv1D layers → Dense → mu, log_var
  Decoder: GRU with teacher forcing (training) / autoregressive (inference)

The latent space is regularized to N(0,1) via KL divergence,
enabling smooth interpolation between molecules.
"""

import torch
import torch.nn as nn
import torch.nn.functional as F


class SmilesEncoder(nn.Module):
    """Convolutional encoder: one-hot SMILES → (mu, log_var)."""

    def __init__(self, vocab_size: int, max_len: int, latent_dim: int):
        super().__init__()
        self.vocab_size = vocab_size
        self.max_len = max_len
        self.latent_dim = latent_dim

        # Conv1D layers (input channels = vocab_size)
        self.conv1 = nn.Conv1d(vocab_size, 9, kernel_size=9, padding=4)
        self.conv2 = nn.Conv1d(9, 9, kernel_size=9, padding=4)
        self.conv3 = nn.Conv1d(9, 10, kernel_size=11, padding=5)

        self.bn1 = nn.BatchNorm1d(9)
        self.bn2 = nn.BatchNorm1d(9)
        self.bn3 = nn.BatchNorm1d(10)

        # Flatten → Dense → mu, log_var
        flat_dim = 10 * max_len
        self.fc_mu = nn.Linear(flat_dim, latent_dim)
        self.fc_logvar = nn.Linear(flat_dim, latent_dim)

    def forward(self, x):
        """x: (batch, max_len) integer token indices."""
        # One-hot encode
        x_onehot = F.one_hot(x, self.vocab_size).float()  # (batch, max_len, vocab)
        x_onehot = x_onehot.permute(0, 2, 1)  # (batch, vocab, max_len) for Conv1D

        h = F.relu(self.bn1(self.conv1(x_onehot)))
        h = F.relu(self.bn2(self.conv2(h)))
        h = F.relu(self.bn3(self.conv3(h)))

        h = h.reshape(h.size(0), -1)  # flatten
        mu = self.fc_mu(h)
        logvar = self.fc_logvar(h)
        return mu, logvar


class SmilesDecoder(nn.Module):
    """GRU decoder with teacher forcing support.

    During training: receives z + teacher-forced input tokens
    During inference: autoregressive generation from z alone
    """

    def __init__(self, vocab_size: int, max_len: int, latent_dim: int,
                 hidden_dim: int = 501, num_layers: int = 3):
        super().__init__()
        self.vocab_size = vocab_size
        self.max_len = max_len
        self.latent_dim = latent_dim
        self.hidden_dim = hidden_dim
        self.num_layers = num_layers

        # Token embedding
        self.embedding = nn.Embedding(vocab_size, latent_dim)

        # Latent → GRU initial hidden state
        self.z_to_hidden = nn.Linear(latent_dim, hidden_dim * num_layers)

        # GRU input = embedded token + z (concatenated)
        self.gru = nn.GRU(latent_dim * 2, hidden_dim, num_layers=num_layers,
                          batch_first=True)
        self.fc_out = nn.Linear(hidden_dim, vocab_size)

    def _init_hidden(self, z):
        """Convert z to GRU initial hidden state."""
        # z: (batch, latent_dim) → hidden: (num_layers, batch, hidden_dim)
        h = self.z_to_hidden(z)  # (batch, hidden_dim * num_layers)
        h = h.reshape(-1, self.num_layers, self.hidden_dim)
        h = h.permute(1, 0, 2).contiguous()  # (num_layers, batch, hidden_dim)
        return h

    def forward(self, z, target_tokens=None, temperature=1.0, top_k=0):
        """Decode with teacher forcing or autoregressive sampling.

        Args:
            z: (batch, latent_dim) latent vector
            target_tokens: (batch, max_len) ground-truth tokens for teacher forcing.
                          If None, uses autoregressive decoding.
            temperature: Sampling temperature for autoregressive mode (>1 = more random)
            top_k: If >0, sample only from top-k tokens

        Returns: logits (batch, max_len, vocab_size)
        """
        batch_size = z.size(0)
        hidden = self._init_hidden(z)
        z_repeated = z.unsqueeze(1).expand(-1, self.max_len, -1)  # (batch, max_len, latent_dim)

        if target_tokens is not None:
            # Teacher forcing: embed ground-truth tokens, concat with z
            embedded = self.embedding(target_tokens)  # (batch, max_len, latent_dim)
            gru_input = torch.cat([embedded, z_repeated], dim=-1)  # (batch, max_len, latent_dim*2)
            output, _ = self.gru(gru_input, hidden)
            logits = self.fc_out(output)
            return logits
        else:
            # Autoregressive with temperature sampling
            pad_idx = 0
            end_idx = 2  # <end> token
            current_token = torch.ones(batch_size, 1, dtype=torch.long,
                                       device=z.device)  # <start> = idx 1
            all_logits = []
            finished = torch.zeros(batch_size, dtype=torch.bool, device=z.device)

            all_tokens = []

            for t in range(self.max_len):
                embedded = self.embedding(current_token)
                z_step = z_repeated[:, t:t+1, :]
                gru_input = torch.cat([embedded, z_step], dim=-1)
                output, hidden = self.gru(gru_input, hidden)
                logits_t = self.fc_out(output)  # (batch, 1, vocab_size)
                all_logits.append(logits_t)

                # Sample next token with temperature
                scaled_logits = logits_t.squeeze(1) / max(temperature, 1e-8)

                if top_k > 0:
                    topk_vals, _ = torch.topk(scaled_logits, top_k, dim=-1)
                    threshold = topk_vals[:, -1].unsqueeze(-1)
                    scaled_logits[scaled_logits < threshold] = float('-inf')

                probs = F.softmax(scaled_logits, dim=-1)
                current_token = torch.multinomial(probs, 1)  # (batch, 1)
                all_tokens.append(current_token)

                # Mark sequences that hit <end> as finished
                finished = finished | (current_token.squeeze(-1) == end_idx)
                current_token[finished] = pad_idx

            logits = torch.cat(all_logits, dim=1)
            tokens = torch.cat(all_tokens, dim=1)  # (batch, max_len)
            return logits, tokens


class SmilesVAE(nn.Module):
    """Full SMILES VAE: encoder + decoder + reparameterization."""

    def __init__(self, vocab_size: int, max_len: int, latent_dim: int = 256,
                 decoder_hidden: int = 501, decoder_layers: int = 3):
        super().__init__()
        self.vocab_size = vocab_size
        self.max_len = max_len
        self.latent_dim = latent_dim

        self.encoder = SmilesEncoder(vocab_size, max_len, latent_dim)
        self.decoder = SmilesDecoder(vocab_size, max_len, latent_dim,
                                     decoder_hidden, decoder_layers)

    def reparameterize(self, mu, logvar):
        """Sample z ~ N(mu, sigma) using reparameterization trick."""
        std = torch.exp(0.5 * logvar)
        eps = torch.randn_like(std)
        return mu + eps * std

    def forward(self, x, word_dropout: float = 0.0):
        """Full forward pass with teacher forcing + word dropout.

        Args:
            x: (batch, max_len) input token indices
            word_dropout: probability of replacing each input token with <pad> (idx 0)
                         during teacher forcing. Forces decoder to rely on z.
        """
        mu, logvar = self.encoder(x)
        z = self.reparameterize(mu, logvar)

        # Apply word dropout to teacher-forced input
        if word_dropout > 0 and self.training:
            mask = torch.bernoulli(torch.full_like(x, word_dropout, dtype=torch.float))
            corrupted = x.clone()
            corrupted[mask.bool()] = 0  # replace with <pad> token
            logits = self.decoder(z, target_tokens=corrupted)
        else:
            logits = self.decoder(z, target_tokens=x)

        return logits, mu, logvar

    def encode(self, x):
        """Encode input to latent mean (deterministic)."""
        mu, _ = self.encoder(x)
        return mu

    def decode_z(self, z, temperature=1.0, top_k=0):
        """Decode latent vector autoregressively with sampling.

        Returns token indices (batch, max_len).
        """
        result = self.decoder(z, target_tokens=None, temperature=temperature, top_k=top_k)
        if isinstance(result, tuple):
            logits, tokens = result
            return tokens
        # Fallback for teacher-forced mode (shouldn't happen here)
        return result.argmax(dim=-1)

    @staticmethod
    def loss_fn(logits, targets, mu, logvar, beta=1.0):
        """VAE loss = reconstruction + beta * KL divergence."""
        # Reconstruction: cross-entropy per position, summed over sequence
        recon_loss = F.cross_entropy(
            logits.reshape(-1, logits.size(-1)),
            targets.reshape(-1),
            reduction='sum'
        ) / logits.size(0)  # average over batch

        # KL divergence: -0.5 * sum(1 + log_var - mu^2 - exp(log_var))
        kl_loss = -0.5 * torch.sum(1 + logvar - mu.pow(2) - logvar.exp()) / logits.size(0)

        total = recon_loss + beta * kl_loss
        return total, recon_loss, kl_loss

"""
Character-level SMILES tokenizer for VAE training.

Handles multi-character tokens (Cl, Br, @@, [nH], etc.) and
provides encode/decode with padding for fixed-length sequences.
"""

import json
import re
from pathlib import Path


# Regex for SMILES tokenization — handles multi-char tokens correctly
_SMILES_TOKEN_RE = re.compile(
    r'(\[[^\]]+\]'     # bracket atoms: [nH], [O-], [C@@H], etc.
    r'|Br|Cl'          # two-letter elements
    r'|@@|@'           # chirality
    r'|%\d{2}'         # ring closure >= 10
    r'|.)'             # everything else (single char)
)

# Special tokens
PAD = '<pad>'
START = '<start>'
END = '<end>'
UNK = '<unk>'
SPECIAL_TOKENS = [PAD, START, END, UNK]


class SmilesTokenizer:
    """Character-level SMILES tokenizer with vocabulary management."""

    def __init__(self, max_len: int = 120):
        self.max_len = max_len  # max sequence length INCLUDING start/end tokens
        self.token_to_idx = {}
        self.idx_to_token = {}
        self.vocab_size = 0

    def build_vocab(self, smiles_list: list[str]):
        """Build vocabulary from a list of SMILES strings."""
        token_set = set()
        for smi in smiles_list:
            tokens = self.tokenize(smi)
            token_set.update(tokens)

        # Sort for reproducibility
        sorted_tokens = SPECIAL_TOKENS + sorted(token_set)
        self.token_to_idx = {t: i for i, t in enumerate(sorted_tokens)}
        self.idx_to_token = {i: t for t, i in self.token_to_idx.items()}
        self.vocab_size = len(sorted_tokens)
        return self

    @staticmethod
    def tokenize(smiles: str) -> list[str]:
        """Split SMILES into tokens."""
        return _SMILES_TOKEN_RE.findall(smiles)

    def encode(self, smiles: str) -> list[int]:
        """Encode SMILES to padded integer sequence.

        Returns list of length max_len: [START, token1, ..., tokenN, END, PAD, ...]
        """
        tokens = self.tokenize(smiles)
        unk_idx = self.token_to_idx[UNK]

        ids = [self.token_to_idx[START]]
        for t in tokens[:self.max_len - 2]:  # leave room for START and END
            ids.append(self.token_to_idx.get(t, unk_idx))
        ids.append(self.token_to_idx[END])

        # Pad to max_len
        pad_idx = self.token_to_idx[PAD]
        while len(ids) < self.max_len:
            ids.append(pad_idx)

        return ids

    def decode(self, ids: list[int], strip_special: bool = True) -> str:
        """Decode integer sequence back to SMILES string."""
        tokens = []
        for idx in ids:
            token = self.idx_to_token.get(idx, UNK)
            if strip_special:
                if token == END:
                    break
                if token in (PAD, START, UNK):
                    continue
            tokens.append(token)
        return ''.join(tokens)

    def save(self, path: str):
        """Save vocabulary to JSON."""
        data = {
            'max_len': self.max_len,
            'token_to_idx': self.token_to_idx,
        }
        with open(path, 'w') as f:
            json.dump(data, f, indent=2)

    @classmethod
    def load(cls, path: str) -> 'SmilesTokenizer':
        """Load vocabulary from JSON."""
        with open(path) as f:
            data = json.load(f)
        tok = cls(max_len=data['max_len'])
        tok.token_to_idx = data['token_to_idx']
        tok.idx_to_token = {int(i): t for t, i in tok.token_to_idx.items()}
        tok.vocab_size = len(tok.token_to_idx)
        return tok

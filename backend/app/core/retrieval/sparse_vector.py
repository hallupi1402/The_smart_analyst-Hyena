import hashlib
import re
from collections import Counter

from qdrant_client.models import SparseVector


TOKEN_PATTERN = re.compile(r"[\wÀ-ỹ]+(?:[.,][\wÀ-ỹ]+)*%?", re.UNICODE)


def encode_sparse(text: str) -> SparseVector | None:
    tokens = Counter(TOKEN_PATTERN.findall(str(text or "").lower()))
    if not tokens:
        return None

    # shortcut: 32-bit token IDs are checked within each text; use a persisted vocabulary if collisions appear across a corpus.
    token_ids = {
        token: int.from_bytes(
            hashlib.blake2s(token.encode("utf-8"), digest_size=4).digest(), "little"
        )
        for token in tokens
    }
    if len(set(token_ids.values())) != len(token_ids):
        raise ValueError("Sparse token hash collision in text")

    ordered_tokens = sorted(tokens, key=token_ids.__getitem__)
    return SparseVector(
        indices=[token_ids[token] for token in ordered_tokens],
        values=[float(tokens[token]) for token in ordered_tokens],
    )

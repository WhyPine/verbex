import random

import numpy as np
import torch

from verbex_train.hashing import ngram_ids, ngram_ids_np
from verbex_train.model import Config, VerbexModel
from verbex_train.patching import patch_index_of_bytes, patch_starts
from verbex_train.pretrain import MASK_BYTE, Chunks, collate, corrupt


def test_vectorized_hashing_is_bit_identical():
    rng = random.Random(0)
    for n in [0, 1, 2, 3, 7, 200]:
        b = bytes(rng.randrange(256) for _ in range(n))
        assert ngram_ids_np(b, 3, 5, 8191).tolist() == ngram_ids(b, 3, 5, 8191)


def test_corruption_rate_and_marker():
    rng = random.Random(1)
    data = ("The quick brown fox jumps over the lazy dog. " * 40).encode()
    noisy, m = corrupt(data, rng)
    assert 0.14 <= m.mean() <= 0.25
    arr = np.frombuffer(noisy, dtype=np.uint8)
    assert (arr[m] == MASK_BYTE).all()
    assert (arr[~m] == np.frombuffer(data, dtype=np.uint8)[~m]).all()


def test_batched_encoder_matches_single_document():
    torch.manual_seed(0)
    c = Config.tiny()
    m = VerbexModel(c).eval()
    ds = Chunks([], c, 64, 0)
    rng = random.Random(2)
    texts = [b"Invoice 42 from ACME Corp, total $12.50.", b"short text", b"Lives in Lyon. Status: paid. Owes $9."]
    items = [ds.prepare(t, rng) for t in texts]
    b = collate(items)
    with torch.no_grad():
        batched, _ = m.encode_docs(b["ids"], b["ngrams"], b["mask"], b["patch_idx"], b["n_patches"])
        for i, it in enumerate(items):
            single, _ = m.encode_doc(it["ids"], it["ngrams"], it["patch_idx"], it["n_patches"])
            n = len(it["ids"])
            assert torch.allclose(batched[i, :n], single, atol=1e-5), i

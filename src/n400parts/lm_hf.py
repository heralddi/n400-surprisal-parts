"""Hugging Face adapter: a causal language model behind the token interface of wordprob.

This is the only module that imports torch and transformers. It does three
things: tokenise text with character offsets, run batches of id sequences
through the model and return next-token log-probabilities, and describe the
loaded model for the manifest. Everything else (locating targets, the
beginning-of-word sums, the correction, mixtures) is in wordprob.py and is
tested with the toy models.

Computation: CPU, float32, inference mode. Sequences in a batch are padded on
the right and masked, so the positions of real tokens are unaffected; the
caller (wordprob.score_requests) sorts sequences by length so that batches
contain similar lengths. The softmax runs over all logits of the model, and
the beginning-of-word set is built from the tokenizer's vocabulary, exactly as
in the wordsprobability package.
"""

from __future__ import annotations

import hashlib
import json
import time
from collections.abc import Sequence

import numpy as np

from . import design, wordprob

try:
    import torch
    import transformers
    from transformers import AutoModelForCausalLM, AutoTokenizer
except ImportError as err:  # pragma: no cover - exercised only without the laptop extras
    raise ImportError("lm_hf needs torch and transformers: pip install -e '.[laptop]'") from err


def set_threads(n: int) -> None:
    torch.set_num_threads(int(n))


class HFModel:
    """A causal LM from the Hub or a local folder, exposed through the wordprob.TokenLM interface."""

    def __init__(self, name: str, revision: str | None = None, device: str = "cpu"):
        self.name = name
        self.requested_revision = revision
        self.tokenizer = AutoTokenizer.from_pretrained(name, revision=revision)
        if not getattr(self.tokenizer, "is_fast", False):
            raise ValueError(f"{name}: a fast tokenizer is needed for character offsets")
        self.model = AutoModelForCausalLM.from_pretrained(name, revision=revision, dtype=torch.float32)
        self.model.eval()
        self.model.to(device)
        self.device = device
        self.eos_id = int(self.tokenizer.eos_token_id)
        bos = self.tokenizer.bos_token_id
        self.bos_id = int(bos if bos is not None else self.eos_id)
        self.n_logits = int(self.model.get_output_embeddings().weight.shape[0])
        self.vocab = self.tokenizer.get_vocab()
        self.bow_mask = wordprob.bow_mask_from_vocab(self.vocab, self.n_logits, self.eos_id)

    # --- the TokenLM interface -------------------------------------------------------

    def encode(self, text: str) -> tuple[list[int], list[tuple[int, int]]]:
        enc = self.tokenizer(text, add_special_tokens=False, return_offsets_mapping=True)
        return [int(i) for i in enc["input_ids"]], [(int(a), int(b)) for a, b in enc["offset_mapping"]]

    def logprobs(self, batch: Sequence[Sequence[int]]) -> list[np.ndarray]:
        lengths = [len(ids) for ids in batch]
        width = max(lengths)
        input_ids = torch.full((len(batch), width), self.eos_id, dtype=torch.long)
        attention = torch.zeros((len(batch), width), dtype=torch.long)
        for i, ids in enumerate(batch):
            input_ids[i, : len(ids)] = torch.tensor(list(ids), dtype=torch.long)
            attention[i, : len(ids)] = 1
        with torch.inference_mode():
            logits = self.model(input_ids=input_ids.to(self.device), attention_mask=attention.to(self.device)).logits
            lp = torch.log_softmax(logits.float(), dim=-1).cpu()
        return [lp[i, :n].numpy().astype(np.float64) for i, n in enumerate(lengths)]

    # --- description -----------------------------------------------------------------

    def tokenizer_hash(self) -> str:
        body = json.dumps(sorted(self.vocab.items()), ensure_ascii=False).encode("utf-8")
        return hashlib.sha256(body).hexdigest()

    def info(self) -> dict:
        return {
            "revision_requested": self.requested_revision,
            "revision": getattr(self.model.config, "_commit_hash", None),
            "model_type": getattr(self.model.config, "model_type", None),
            "tokenizer_sha256": self.tokenizer_hash(),
            "n_logits": self.n_logits,
            "vocab_size": len(self.vocab),
            "n_bow_ids": int(self.bow_mask.sum()),
            "bos_id": self.bos_id,
            "eos_id": self.eos_id,
            "torch": torch.__version__,
            "transformers": transformers.__version__,
            "threads": torch.get_num_threads(),
        }

    def token_strings(self, ids: Sequence[int]) -> list[str]:
        return list(self.tokenizer.convert_ids_to_tokens(list(ids)))


# ---------------------------------------------------------------------------
# Self-test and benchmark
# ---------------------------------------------------------------------------

def sample_requests(lm, corpus, bag, ctrl=None, n: int = 50, seed: int = 0) -> list[wordprob.Request]:
    """n requests drawn at random from the bag sequences (identity orders excluded) and, if given, the control ones."""
    from . import score

    rng = np.random.default_rng(seed)
    items = tuple(int(i) for i in corpus.targets["item"])
    tables = [("bag", design.distinct(bag, "perm"))]
    if ctrl is not None:
        tables.append(("ctrl", design.distinct(ctrl, "refs")))
    pool = []
    for cond, distinct in tables:
        rows = distinct if cond == "ctrl" else distinct[distinct["is_identity"] == 0]
        chosen = rows.iloc[np.sort(rng.choice(len(rows), size=min(n, len(rows)), replace=False))]
        pool += score.context_requests(lm, corpus, cond, chosen, items)
    if len(pool) < n:  # very small runs: add whole sentences
        pool += score.sentence_requests(lm, corpus, "full")
    chosen = rng.choice(len(pool), size=min(n, len(pool)), replace=False)
    return [pool[i] for i in sorted(chosen)]


def selftest(lm: HFModel, corpus, bag, batch_size: int = 16, n: int = 50, tolerance: float = 1e-4) -> dict:
    """Batched and unbatched results must agree; a space plus a word must tokenise to a marked token.

    Raises RuntimeError when a check fails. Returns a report for printing.
    """
    requests = sample_requests(lm, corpus, bag, None, n)
    batched = wordprob.score_requests(lm, requests, batch_size=batch_size)
    single = wordprob.score_requests(lm, requests, batch_size=1)
    gaps = [max(abs(b.lp_tok - s.lp_tok), abs(b.lp_bow_before - s.lp_bow_before), abs(b.lp_bow_after - s.lp_bow_after))
            for b, s in ((batched[k], single[k]) for k in batched)]
    worst = max(gaps) if gaps else 0.0
    ids, _ = lm.encode(" the")
    first = lm.token_strings(ids[:1])[0]
    report = {
        "sequences": len(requests),
        "max_batched_vs_single_nats": f"{worst:.2e}",
        "first_token_of_space_the": first,
        "revision": lm.info().get("revision"),
    }
    if worst > tolerance:
        raise RuntimeError(f"selftest failed: batched and unbatched results differ by {worst:.2e} nats (> {tolerance})")
    if not first.startswith(wordprob.BOW_MARKER):
        raise RuntimeError(f"selftest failed: ' the' tokenises to {first!r}, which lacks the space marker")
    if not lm.bow_mask[ids[0]]:
        raise RuntimeError("selftest failed: the first token of ' the' is not in the beginning-of-word set")
    return report


def benchmark(lm: HFModel, corpus, bag, ctrl, batch_size: int = 16, n: int = 500, total: int | None = None) -> dict:
    """Time n random sequences; report seconds per 1,000 sequences and the projected total."""
    requests = sample_requests(lm, corpus, bag, ctrl, n, seed=1)
    wordprob.score_requests(lm, requests[: min(batch_size, len(requests))], batch_size=batch_size)  # warm-up
    t0 = time.time()
    wordprob.score_requests(lm, requests, batch_size=batch_size)
    seconds = time.time() - t0
    per_1k = 1000.0 * seconds / max(len(requests), 1)
    report = {"sequences": len(requests), "seconds": f"{seconds:.1f}", "seconds_per_1k": f"{per_1k:.1f}",
              "threads": torch.get_num_threads(), "batch_size": batch_size}
    if total:
        report["projected_total_minutes"] = f"{per_1k * total / 1000 / 60:.1f}"
    return report

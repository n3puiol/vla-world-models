"""
Frozen task embeddings for the LIBERO latent value head.

Two interchangeable embedders share one small interface (`dim`, `embed`,
`embed_batch`, `spec`):

- SentenceEmbedder: a frozen sentence encoder (default
  sentence-transformers/all-MiniLM-L6-v2, 384-d) with a per-instruction cache.
  The model is loaded lazily on the first call, so importing this module never
  needs `sentence-transformers` or a download.
- TaskIdEmbedder: a one-hot vector over a fixed task list, for the ablation
  that replaces the text embedding with the task identity. Paraphrases only map
  to a task when listed in `aliases`.

`make_text_embedder(spec)` rebuilds either one from the dict that `spec()`
returns; value-head checkpoints store that dict.

See review/REWARD_IMPL_PLAN.md (Phase 5).
"""

from __future__ import annotations

import logging
from collections.abc import Callable, Sequence
from typing import Any

import torch

log = logging.getLogger(__name__)

DEFAULT_TEXT_MODEL = "sentence-transformers/all-MiniLM-L6-v2"


class SentenceEmbedder:
    """Frozen sentence encoder with a per-instruction cache.

    Args:
        model_name: Hugging Face id of a sentence-transformers model.
        device: device the encoder runs on; cached embeddings are kept on CPU
            and moved by the caller.
        normalize: L2-normalize the embeddings.
        encode_fn: optional callable list[str] -> [B, E] tensor or array that
            replaces the sentence-transformers model (tests use it to avoid
            downloads).
        dim: embedding size; required with `encode_fn`, read from the model
            otherwise.
    """

    kind = "sentence"

    def __init__(
        self,
        model_name: str = DEFAULT_TEXT_MODEL,
        device: str | torch.device = "cpu",
        normalize: bool = True,
        encode_fn: Callable[[list[str]], Any] | None = None,
        dim: int | None = None,
    ):
        self.model_name = model_name
        self.device = str(device)
        self.normalize = normalize
        self._encode_fn = encode_fn
        self._dim = dim
        self._model = None
        self._cache: dict[str, torch.Tensor] = {}

    def _load(self):
        if self._model is None and self._encode_fn is None:
            try:
                from sentence_transformers import SentenceTransformer
            except ImportError as e:  # pragma: no cover - depends on the env
                raise ImportError(
                    "SentenceEmbedder needs `sentence-transformers` (added with the lerobot upgrade)"
                ) from e
            self._model = SentenceTransformer(self.model_name, device=self.device)
            self._model.eval()
            self._dim = int(self._model.get_sentence_embedding_dimension())
        return self._model

    @property
    def dim(self) -> int:
        if self._dim is None:
            self._load()
        return int(self._dim)

    @torch.no_grad()
    def _encode(self, texts: list[str]) -> torch.Tensor:
        if self._encode_fn is not None:
            out = torch.as_tensor(self._encode_fn(texts), dtype=torch.float32)
        else:
            out = self._load().encode(
                texts, convert_to_tensor=True, normalize_embeddings=False, show_progress_bar=False
            ).float()
        out = out.detach().cpu().reshape(len(texts), -1)
        if self._dim is None:
            self._dim = out.shape[-1]
        if self.normalize:
            out = torch.nn.functional.normalize(out, dim=-1)
        return out

    def embed_batch(self, texts: Sequence[str]) -> torch.Tensor:
        """[B, E] embeddings (float32, CPU); unseen instructions are encoded once."""
        texts = [str(t) for t in texts]
        missing = sorted({t for t in texts if t not in self._cache})
        if missing:
            for t, e in zip(missing, self._encode(missing), strict=True):
                self._cache[t] = e
        return torch.stack([self._cache[t] for t in texts]) if texts else torch.zeros(0, self.dim)

    def embed(self, text: str) -> torch.Tensor:
        """[E] embedding of one instruction (cached)."""
        return self.embed_batch([text])[0]

    @property
    def cache_size(self) -> int:
        return len(self._cache)

    def spec(self) -> dict[str, Any]:
        return {"kind": self.kind, "model_name": self.model_name, "normalize": self.normalize,
                "dim": self.dim}


class TaskIdEmbedder:
    """One-hot task identity (the task-ID ablation of the text embedding).

    Args:
        tasks: the task instructions, in a fixed order (index = task id).
        aliases: optional map from other strings (e.g. paraphrases) to one of
            `tasks`.
        unknown: what an unlisted string gives: "zero" (an all-zero vector,
            with a warning once per string) or "error".
    """

    kind = "task_id"

    def __init__(self, tasks: Sequence[str], aliases: dict[str, str] | None = None, unknown: str = "zero"):
        if unknown not in ("zero", "error"):
            raise ValueError(f"unknown must be 'zero' or 'error', got {unknown!r}")
        self.tasks = [str(t) for t in tasks]
        if len(set(self.tasks)) != len(self.tasks):
            raise ValueError("duplicate task strings")
        self.index = {t: i for i, t in enumerate(self.tasks)}
        self.aliases = dict(aliases or {})
        for a, t in self.aliases.items():
            if t not in self.index:
                raise ValueError(f"alias {a!r} points to an unknown task {t!r}")
        self.unknown = unknown
        self._warned: set[str] = set()

    @property
    def dim(self) -> int:
        return len(self.tasks)

    def task_id(self, text: str) -> int | None:
        text = self.aliases.get(text, text)
        return self.index.get(text)

    def embed_batch(self, texts: Sequence[str]) -> torch.Tensor:
        out = torch.zeros(len(texts), self.dim)
        for i, t in enumerate(texts):
            k = self.task_id(str(t))
            if k is None:
                if self.unknown == "error":
                    raise KeyError(f"task {t!r} is not in the task list")
                if t not in self._warned:
                    log.warning("[task_id] unknown task %r embedded as zeros", t)
                    self._warned.add(t)
                continue
            out[i, k] = 1.0
        return out

    def embed(self, text: str) -> torch.Tensor:
        return self.embed_batch([text])[0]

    def spec(self) -> dict[str, Any]:
        return {"kind": self.kind, "tasks": list(self.tasks), "aliases": dict(self.aliases),
                "unknown": self.unknown}


TextEmbedder = SentenceEmbedder | TaskIdEmbedder


def make_text_embedder(spec: dict[str, Any] | None, device: str | torch.device = "cpu", **kwargs):
    """Embedder from a spec dict ({"kind": "sentence" | "task_id", ...}); None for no task input.

    Extra keyword arguments go to the constructor (e.g. `encode_fn` for tests).
    """
    if spec is None or spec.get("kind") in (None, "none"):
        return None
    spec = dict(spec)
    kind = spec.pop("kind")
    if kind == "sentence":
        dim = spec.pop("dim", None)
        return SentenceEmbedder(
            model_name=spec.get("model_name", DEFAULT_TEXT_MODEL),
            device=device,
            normalize=spec.get("normalize", True),
            dim=kwargs.pop("dim", dim),
            **kwargs,
        )
    if kind == "task_id":
        return TaskIdEmbedder(spec["tasks"], aliases=spec.get("aliases"), unknown=spec.get("unknown", "zero"))
    raise ValueError(f"unknown text embedder kind {kind!r}")

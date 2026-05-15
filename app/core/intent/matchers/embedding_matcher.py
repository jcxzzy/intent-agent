from __future__ import annotations

import logging
from typing import List, Optional, Tuple

import numpy as np
from numpy.typing import NDArray

from ..models import IntentResult
from ..registry import IntentRegistry

logger = logging.getLogger(__name__)


def cosine_similarity(a: NDArray, b: NDArray) -> float:
    norm_a = np.linalg.norm(a)
    norm_b = np.linalg.norm(b)
    if norm_a == 0 or norm_b == 0:
        return 0.0
    return float(np.dot(a, b) / (norm_a * norm_b))


class EmbeddingMatcher:
    def __init__(self, registry: IntentRegistry, embedding_client):
        self._registry = registry
        self._embedding_client = embedding_client
        self._thresholds = registry.get_thresholds()
        self._example_embeddings = registry.get_example_embeddings()

    async def match(
        self, message: str
    ) -> Tuple[Optional[IntentResult], List[Tuple[str, float]]]:
        query_vec = await self._embedding_client.embed(message)

        scores: List[Tuple[str, float]] = []
        for intent_id, example_vecs in self._example_embeddings.items():
            best_sim = max(cosine_similarity(query_vec, v) for v in example_vecs)
            scores.append((intent_id, best_sim))

        if not scores:
            return (None, [])

        scores.sort(key=lambda x: x[1], reverse=True)
        top_k = scores[: self._registry.llm_candidate_top_k]

        best_intent, best_sim = scores[0]
        if best_sim >= self._thresholds.embedding:
            intent_def = self._registry.get_intent(best_intent)
            return (
                IntentResult(
                    intent=best_intent,
                    confidence=best_sim,
                    layer="embedding",
                    route_to=intent_def.route_to if intent_def else None,
                ),
                top_k,
            )
        return (None, top_k)

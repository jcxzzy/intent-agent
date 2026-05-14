import numpy as np
import pytest

from app.core.intent.matchers.embedding_matcher import EmbeddingMatcher
from app.core.intent.registry import IntentRegistry


class FakeEmbeddingClient:
    """Deterministic vectors for controlled similarity testing"""

    def __init__(self):
        self._vectors = {}

    def _make_vec(self, text: str) -> np.ndarray:
        # Simple deterministic vector based on text hash
        h = abs(hash(text))
        vec = np.array([((h >> i) & 1) * 2 - 1 for i in range(64)], dtype=np.float32)
        norm = np.linalg.norm(vec)
        return vec / norm if norm > 0 else vec

    async def embed(self, text: str) -> np.ndarray:
        if text not in self._vectors:
            self._vectors[text] = self._make_vec(text)
        return self._vectors[text]

    async def embed_batch(self, texts: list) -> list:
        return [await self.embed(t) for t in texts]


class TestEmbeddingMatcher:
    @pytest.mark.asyncio
    async def test_returns_none_when_below_threshold(self):
        fake = FakeEmbeddingClient()
        reg = IntentRegistry(
            "tests/core/intent/intent_config_test.yaml",
            embedding_client=fake,
        )
        await reg.load()

        matcher = EmbeddingMatcher(reg, fake)
        result, top_k = await matcher.match("完全无关的查询内容啊啊啊啊啊啊啊啊啊啊啊")
        assert result is None
        assert len(top_k) > 0

    @pytest.mark.asyncio
    async def test_returns_result_when_identical_text(self):
        fake = FakeEmbeddingClient()
        reg = IntentRegistry(
            "tests/core/intent/intent_config_test.yaml",
            embedding_client=fake,
        )
        await reg.load()

        # Use exact example text -> identical embedding -> cosine = 1.0
        example_text = "帮我分析一下刚才的面试"
        matcher = EmbeddingMatcher(reg, fake)
        result, top_k = await matcher.match(example_text)
        assert result is not None
        assert result.intent == "interview_analysis"
        assert result.confidence >= 0.78
        assert result.layer == "embedding"

    @pytest.mark.asyncio
    async def test_top_k_candidates_returned(self):
        fake = FakeEmbeddingClient()
        reg = IntentRegistry(
            "tests/core/intent/intent_config_test.yaml",
            embedding_client=fake,
        )
        await reg.load()

        matcher = EmbeddingMatcher(reg, fake)
        _, top_k = await matcher.match("随便看看")
        assert len(top_k) <= reg.llm_candidate_top_k
        for intent_id, score in top_k:
            assert isinstance(score, float)

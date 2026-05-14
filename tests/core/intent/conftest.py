from __future__ import annotations

import os
from typing import List

import hashlib
import struct

import numpy as np
import pytest

from app.core.intent.models import IntentDef, IntentResult, RuleDef, Thresholds

FIXTURES_DIR = os.path.dirname(__file__)


@pytest.fixture
def config_path() -> str:
    return os.path.join(FIXTURES_DIR, "intent_config_test.yaml")


@pytest.fixture
def thresholds() -> Thresholds:
    return Thresholds(rule=0.85, embedding=0.78, llm=0.60)


@pytest.fixture
def interview_intent() -> IntentDef:
    return IntentDef(
        id="interview_analysis",
        display_name="面试分析",
        description="分析面试内容、评估表现",
        route_to="interview_agent",
        rules=[
            RuleDef(patterns=[r"分析.*面试"], confidence=0.92),
            RuleDef(keywords=["面试分析", "复盘"], confidence=0.85),
        ],
        examples=["帮我分析一下刚才的面试", "这次面试表现怎么样"],
    )


@pytest.fixture
def general_intent() -> IntentDef:
    return IntentDef(
        id="general_qa",
        display_name="通用问答",
        description="一般性问答和闲聊",
        route_to="general_agent",
        is_default=True,
        rules=[],
        examples=["你好", "你能做什么"],
    )


@pytest.fixture
def all_intents(interview_intent, general_intent) -> List[IntentDef]:
    return [interview_intent, general_intent]


class MockEmbeddingClient:
    @staticmethod
    def _deterministic_vector(text: str, dim: int = 128) -> np.ndarray:
        """Generate a deterministic unit vector from text without using numpy.random."""
        raw = hashlib.sha256(text.encode("utf-8")).digest()
        seed = struct.unpack("<Q", raw[:8])[0]
        # Use simple LCG to generate values instead of numpy.random
        values = []
        state = seed
        for _ in range(dim):
            state = (state * 6364136223846793005 + 1442695040888963407) & 0x7FFFFFFFFFFFFFFF
            values.append((state / 0x7FFFFFFFFFFFFFFF) * 2.0 - 1.0)
        vec = np.array(values, dtype=np.float32)
        norm = np.linalg.norm(vec)
        if norm > 0:
            vec = vec / norm
        return vec

    async def embed(self, text: str) -> np.ndarray:
        return self._deterministic_vector(text)

    async def embed_batch(self, texts: List[str]) -> List[np.ndarray]:
        return [await self.embed(t) for t in texts]


class MockLLMClient:
    def __init__(self, response: str = '{"reasoning": "test", "intent": "general_qa", "confidence": 0.7}'):
        self._response = response

    def invoke(self, prompt: str, *, response_format: str | None = None) -> str:
        return self._response

    def set_response(self, response: str):
        self._response = response


@pytest.fixture
def mock_embedding_client():
    return MockEmbeddingClient()


@pytest.fixture
def mock_llm_client():
    return MockLLMClient()

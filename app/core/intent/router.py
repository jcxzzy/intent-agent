from __future__ import annotations

import logging
from typing import Dict, Optional

from .matchers.clarification import ClarificationGenerator
from .matchers.embedding_matcher import EmbeddingMatcher
from .matchers.llm_classifier import LLMClassifier
from .matchers.rule_matcher import RuleMatcher
from .models import IntentDef, IntentResult
from .registry import IntentRegistry

logger = logging.getLogger(__name__)


class IntentRouter:
    def __init__(self, config_path: str, embedding_client=None, llm_client=None):
        self._registry = IntentRegistry(config_path, embedding_client=embedding_client)
        self._rule_matcher: Optional[RuleMatcher] = None
        self._embedding_matcher: Optional[EmbeddingMatcher] = None
        self._llm_classifier: Optional[LLMClassifier] = None
        self._clarification: Optional[ClarificationGenerator] = None
        self._embedding_client = embedding_client
        self._llm_client = llm_client

    async def initialize(self) -> None:
        await self._registry.load()
        self._rule_matcher = RuleMatcher(self._registry)
        self._embedding_matcher = EmbeddingMatcher(self._registry, self._embedding_client)
        self._llm_classifier = LLMClassifier(self._llm_client, self._registry)
        self._clarification = ClarificationGenerator(self._llm_client, self._registry)

    async def classify(
        self, message: str, context: Optional[Dict] = None
    ) -> IntentResult:
        candidates: list[IntentResult] = []

        # Layer 0: RuleMatcher
        try:
            result = self._rule_matcher.match(message)
            if result:
                return result
        except Exception as e:
            logger.warning("RuleMatcher error: %s", e)

        # Layer 1: EmbeddingMatcher
        top_k: list[tuple[str, float]] = []
        try:
            emb_result, top_k = await self._embedding_matcher.match(message)
            candidates = [
                IntentResult(intent=cid, confidence=csim, layer="embedding")
                for cid, csim in top_k
            ]
            if emb_result:
                return emb_result
        except Exception as e:
            logger.warning("EmbeddingMatcher error: %s", e)

        # Layer 2: LLMClassifier
        try:
            result = await self._llm_classifier.classify(message, top_k, context)
            if result.intent != "clarification_needed":
                return result
            candidates.append(result)
        except Exception as e:
            logger.warning("LLMClassifier error: %s", e)

        # All failed -> clarification or default
        if not candidates:
            return self._default_result()

        try:
            return await self._clarification.generate(message, candidates)
        except Exception as e:
            logger.warning("ClarificationGenerator error: %s", e)
            return self._default_result()

    async def add_intent(self, intent_def: IntentDef) -> None:
        raise NotImplementedError("dynamic intent registration not yet supported")

    async def remove_intent(self, intent_id: str) -> None:
        raise NotImplementedError("dynamic intent removal not yet supported")

    async def reload(self) -> None:
        await self._registry.reload()
        self._rule_matcher = RuleMatcher(self._registry)
        self._embedding_matcher = EmbeddingMatcher(self._registry, self._embedding_client)
        self._llm_classifier = LLMClassifier(self._llm_client, self._registry)
        self._clarification = ClarificationGenerator(self._llm_client, self._registry)

    def _default_result(self) -> IntentResult:
        default = self._registry.get_default_intent()
        return IntentResult(
            intent=default.id, confidence=0.0, layer="default", route_to=default.route_to,
        )

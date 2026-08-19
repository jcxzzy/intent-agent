from __future__ import annotations

import logging
from typing import Dict, Optional

from .matchers.clarification import ClarificationGenerator
from .matchers.embedding_matcher import EmbeddingMatcher
from .matchers.llm_classifier import LLMClassifier
from .matchers.rule_matcher import RuleMatcher
from .matchers.slot_extractor import SlotExtractor
from .models import IntentDef, IntentMetrics, IntentResult
from .registry import IntentRegistry

logger = logging.getLogger(__name__)


class IntentRouter:
    def __init__(self, config_path: str, embedding_client=None, llm_client=None):
        self._registry = IntentRegistry(config_path, embedding_client=embedding_client)
        self._rule_matcher: Optional[RuleMatcher] = None
        self._embedding_matcher: Optional[EmbeddingMatcher] = None
        self._llm_classifier: Optional[LLMClassifier] = None
        self._clarification: Optional[ClarificationGenerator] = None
        self._slot_extractor: Optional[SlotExtractor] = None
        self._embedding_client = embedding_client
        self._llm_client = llm_client
        self.metrics = IntentMetrics()

    async def initialize(self) -> None:
        await self._registry.load()
        self._rule_matcher = RuleMatcher(self._registry)
        self._embedding_matcher = EmbeddingMatcher(self._registry, self._embedding_client)
        self._llm_classifier = LLMClassifier(self._llm_client, self._registry)
        self._clarification = ClarificationGenerator(self._llm_client, self._registry)
        self._slot_extractor = SlotExtractor(self._llm_client, self._registry)

    async def classify(
        self, message: str, context: Optional[Dict] = None
    ) -> IntentResult:
        candidates: list[IntentResult] = []

        # Layer 0: RuleMatcher
        try:
            result = self._rule_matcher.match(message)
            if result:
                return await self._finalize(result, message, context)
        except Exception as e:
            logger.warning("RuleMatcher error: %s", e)
            self.metrics.record_error()

        # Layer 1: EmbeddingMatcher
        top_k: list[tuple[str, float]] = []
        try:
            emb_result, top_k = await self._embedding_matcher.match(message)
            candidates = [
                IntentResult(intent=cid, confidence=csim, layer="embedding")
                for cid, csim in top_k
            ]
            if emb_result:
                # 小模型层：候选意图透传给联合预测
                return await self._finalize(
                    emb_result, message, context,
                    candidates=[cid for cid, _ in top_k],
                )
        except Exception as e:
            logger.warning("EmbeddingMatcher error: %s", e)
            self.metrics.record_error()

        # Layer 2: LLMClassifier（大模型联合预测：意图+槽位一次输出）
        try:
            result = await self._llm_classifier.classify(message, top_k, context)
            if result.intent != "clarification_needed":
                return await self._finalize(result, message, context, llm_joint_used=True)
            candidates.append(result)
        except Exception as e:
            logger.warning("LLMClassifier error: %s", e)
            self.metrics.record_error()

        # All failed -> clarification or default
        if not candidates:
            result = self._default_result()
            self.metrics.record(result)
            return result

        try:
            result = await self._clarification.generate(message, candidates)
            self.metrics.record(result)
            return result
        except Exception as e:
            logger.warning("ClarificationGenerator error: %s", e)
            self.metrics.record_error()
            result = self._default_result()
            self.metrics.record(result)
            return result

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
        self._slot_extractor = SlotExtractor(self._llm_client, self._registry)
        self.metrics = IntentMetrics()

    async def _finalize(
        self,
        result: IntentResult,
        message: str,
        context: Optional[Dict] = None,
        candidates: Optional[list[str]] = None,
        llm_joint_used: bool = False,
    ) -> IntentResult:
        """命中意图后的统一出口：槽位抽取 + 指标记录。

        仅对已确定意图的结果抽槽；clarification/default 不抽。
        candidates 为小模型层（embedding）给出的候选意图，供联合预测修正意图；
        llm_joint_used 表示大模型层已完成意图+槽位联合预测，无需再次调用。
        """
        if self._slot_extractor is not None and result.layer in ("rule", "embedding", "llm"):
            try:
                result = await self._slot_extractor.extract(
                    message, result, context,
                    candidates=candidates, llm_joint_used=llm_joint_used,
                )
            except Exception as e:
                logger.warning("SlotExtractor error: %s", e)
                self.metrics.record_error()
        self.metrics.record(result)
        return result

    def _default_result(self) -> IntentResult:
        default = self._registry.get_default_intent()
        return IntentResult(
            intent=default.id, confidence=0.0, layer="default", route_to=default.route_to,
        )

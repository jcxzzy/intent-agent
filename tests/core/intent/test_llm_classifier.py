import json

import pytest

from app.core.intent.matchers.llm_classifier import LLMClassifier
from app.core.intent.registry import IntentRegistry


class TestLLMClassifier:
    @pytest.mark.asyncio
    async def test_classify_returns_result(self, config_path, mock_embedding_client):
        reg = IntentRegistry(config_path, embedding_client=mock_embedding_client)
        await reg.load()

        mock_llm = type("LLM", (), {
            "invoke": lambda self_, prompt, **kw: json.dumps({
                "reasoning": "用户想分析面试",
                "intent": "interview_analysis",
                "confidence": 0.85,
            }),
        })()
        classifier = LLMClassifier(mock_llm, reg)

        result = await classifier.classify(
            "帮我看看这次面试怎么样",
            candidates=[("interview_analysis", 0.5), ("general_qa", 0.3)],
        )
        assert result.intent == "interview_analysis"
        assert result.confidence == 0.85
        assert result.layer == "llm"
        assert result.reasoning == "用户想分析面试"

    @pytest.mark.asyncio
    async def test_low_confidence_triggers_clarification(self, config_path, mock_embedding_client):
        reg = IntentRegistry(config_path, embedding_client=mock_embedding_client)
        await reg.load()

        mock_llm = type("LLM", (), {
            "invoke": lambda self_, prompt, **kw: json.dumps({
                "reasoning": "不确定",
                "intent": "interview_analysis",
                "confidence": 0.4,
            }),
        })()
        classifier = LLMClassifier(mock_llm, reg)

        result = await classifier.classify("嗯", candidates=[])
        assert result.intent == "clarification_needed"
        assert result.layer == "clarification"

    @pytest.mark.asyncio
    async def test_empty_candidates_uses_all_intents(self, config_path, mock_embedding_client):
        reg = IntentRegistry(config_path, embedding_client=mock_embedding_client)
        await reg.load()

        mock_llm = type("LLM", (), {
            "invoke": lambda self_, prompt, **kw: json.dumps({
                "reasoning": "通用",
                "intent": "general_qa",
                "confidence": 0.9,
            }),
        })()
        classifier = LLMClassifier(mock_llm, reg)

        result = await classifier.classify("你好", candidates=[])
        assert result.intent == "general_qa"
        assert result.confidence == 0.9

    @pytest.mark.asyncio
    async def test_invalid_json_returns_clarification(self, config_path, mock_embedding_client):
        reg = IntentRegistry(config_path, embedding_client=mock_embedding_client)
        await reg.load()

        mock_llm = type("LLM", (), {
            "invoke": lambda self_, prompt, **kw: "not valid json",
        })()
        classifier = LLMClassifier(mock_llm, reg)

        result = await classifier.classify("你好", candidates=[])
        assert result.intent == "clarification_needed"

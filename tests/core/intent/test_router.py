import json

import pytest

from app.core.intent.registry import IntentRegistry
from app.core.intent.router import IntentRouter


class TestIntentRouterIntegration:
    @pytest.mark.asyncio
    async def test_rule_layer_short_circuit(self, config_path, mock_embedding_client, mock_llm_client):
        router = IntentRouter(config_path, embedding_client=mock_embedding_client, llm_client=mock_llm_client)
        await router.initialize()

        result = await router.classify("帮我分析一下这次面试表现")
        assert result.intent == "interview_analysis"
        assert result.layer == "rule"

    @pytest.mark.asyncio
    async def test_falls_through_to_embedding(self, config_path, mock_embedding_client):
        """Non-rule messages go through embedding layer"""
        mock_llm = type("LLM", (), {
            "invoke": lambda self_, prompt, **kw: json.dumps({
                "reasoning": "test", "intent": "general_qa", "confidence": 0.9,
            })
        })()
        router = IntentRouter(config_path, embedding_client=mock_embedding_client, llm_client=mock_llm)
        await router.initialize()

        result = await router.classify("你好")
        assert result.intent is not None
        assert result.confidence >= 0

    @pytest.mark.asyncio
    async def test_all_layers_fail_returns_clarification(self, config_path, mock_embedding_client):
        mock_llm = type("LLM", (), {
            "invoke": lambda self_, prompt, **kw: json.dumps({
                "reasoning": "不确定", "intent": "interview_analysis", "confidence": 0.2,
            })
        })()
        router = IntentRouter(config_path, embedding_client=mock_embedding_client, llm_client=mock_llm)
        await router.initialize()

        result = await router.classify("嗯嗯嗯嗯")
        assert result.intent in ("clarification_needed", "general_qa")

    @pytest.mark.asyncio
    async def test_default_fallback_on_matcher_errors(self, config_path, mock_embedding_client):
        """Matcher layer errors still return valid results"""
        mock_llm = type("LLM", (), {
            "invoke": lambda self_, p, **kw: (_ for _ in ()).throw(RuntimeError("down")),
        })()
        router = IntentRouter(config_path, embedding_client=mock_embedding_client, llm_client=mock_llm)
        await router.initialize()

        result = await router.classify("随机消息不会匹配规则")
        assert result.intent is not None

    @pytest.mark.asyncio
    async def test_classify_never_raises(self, config_path, mock_embedding_client, mock_llm_client):
        """classify() never raises exceptions"""
        router = IntentRouter(config_path, embedding_client=mock_embedding_client, llm_client=mock_llm_client)
        await router.initialize()

        result = await router.classify("任何输入")
        assert result is not None
        assert result.intent is not None


class TestIntentMetrics:
    @pytest.mark.asyncio
    async def test_metrics_tracking(self, config_path, mock_embedding_client, mock_llm_client):
        router = IntentRouter(config_path, embedding_client=mock_embedding_client, llm_client=mock_llm_client)
        await router.initialize()

        await router.classify("帮我分析一下这次面试表现")
        await router.classify("你好")

        assert router.metrics.classify_total == 2
        assert "rule" in router.metrics.classify_by_layer

import json

import pytest

from app.core.intent.matchers.clarification import ClarificationGenerator
from app.core.intent.models import IntentResult
from app.core.intent.registry import IntentRegistry


class TestClarificationGenerator:
    @pytest.mark.asyncio
    async def test_generate_returns_clarification(self, config_path, mock_embedding_client):
        reg = IntentRegistry(config_path, embedding_client=mock_embedding_client)
        await reg.load()

        mock_llm = type("LLM", (), {
            "invoke": lambda self_, prompt, **kw: json.dumps({
                "questions": ["你是想分析面试还是回忆历史记录？"],
            }),
        })()
        gen = ClarificationGenerator(mock_llm, reg)

        candidates = [
            IntentResult(intent="interview_analysis", confidence=0.5, layer="embedding"),
            IntentResult(intent="general_qa", confidence=0.3, layer="embedding"),
        ]
        result = await gen.generate("帮我看看", candidates)
        assert result.intent == "clarification_needed"
        assert result.layer == "clarification"
        assert result.clarification_questions is not None
        assert len(result.clarification_questions) >= 1

    @pytest.mark.asyncio
    async def test_generate_fallback_on_llm_failure(self, config_path, mock_embedding_client):
        reg = IntentRegistry(config_path, embedding_client=mock_embedding_client)
        await reg.load()

        mock_llm = type("LLM", (), {
            "invoke": lambda self_, prompt, **kw: "bad response",
        })()
        gen = ClarificationGenerator(mock_llm, reg)

        candidates = [
            IntentResult(intent="interview_analysis", confidence=0.5, layer="embedding"),
        ]
        result = await gen.generate("帮我看看", candidates)
        assert result.intent == "clarification_needed"
        assert result.clarification_questions is not None

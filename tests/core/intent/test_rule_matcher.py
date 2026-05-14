import pytest

from app.core.intent.matchers.rule_matcher import RuleMatcher
from app.core.intent.registry import IntentRegistry


class TestRuleMatcher:
    @pytest.mark.asyncio
    async def test_regex_match_high_confidence(self, config_path, mock_embedding_client):
        reg = IntentRegistry(config_path, embedding_client=mock_embedding_client)
        await reg.load()
        matcher = RuleMatcher(reg)

        result = matcher.match("帮我分析一下这次面试表现")
        assert result is not None
        assert result.intent == "interview_analysis"
        assert result.confidence >= 0.85
        assert result.layer == "rule"
        assert result.route_to == "interview_agent"

    @pytest.mark.asyncio
    async def test_keyword_match(self, config_path, mock_embedding_client):
        reg = IntentRegistry(config_path, embedding_client=mock_embedding_client)
        await reg.load()
        matcher = RuleMatcher(reg)

        result = matcher.match("我想做一个复盘")
        assert result is not None
        assert result.intent == "interview_analysis"
        assert result.confidence == 0.85
        assert result.layer == "rule"

    @pytest.mark.asyncio
    async def test_no_match_returns_none(self, config_path, mock_embedding_client):
        reg = IntentRegistry(config_path, embedding_client=mock_embedding_client)
        await reg.load()
        matcher = RuleMatcher(reg)

        result = matcher.match("今天天气真好")
        assert result is None

    @pytest.mark.asyncio
    async def test_highest_confidence_wins(self, tmp_path, mock_embedding_client):
        cfg = tmp_path / "overlap.yaml"
        cfg.write_text("""
thresholds:
  rule: 0.80
  embedding: 0.78
  llm: 0.60
llm:
  model: "test"
  temperature: 0.0
  max_tokens: 200
  use_cot: true
  candidate_top_k: 3
intents:
  - id: high
    display_name: "高优先"
    description: "高"
    route_to: "agent_high"
    rules:
      - patterns: ["测试"]
        confidence: 0.95
  - id: low
    display_name: "低优先"
    description: "低"
    route_to: "agent_low"
    rules:
      - keywords: ["测试"]
        confidence: 0.80
  - id: fallback
    display_name: "兜底"
    description: "兜底"
    route_to: "agent_fb"
    is_default: true
""")
        reg = IntentRegistry(str(cfg), embedding_client=mock_embedding_client)
        await reg.load()
        matcher = RuleMatcher(reg)

        result = matcher.match("这是一个测试")
        assert result is not None
        assert result.intent == "high"
        assert result.confidence == 0.95

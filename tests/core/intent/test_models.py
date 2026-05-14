import pytest
from app.core.intent.models import (
    RuleDef, IntentDef, IntentResult, Thresholds,
)


class TestRuleDef:
    def test_defaults(self):
        r = RuleDef()
        assert r.patterns == []
        assert r.keywords == []
        assert r.confidence == 0.85

    def test_with_values(self):
        r = RuleDef(patterns=[r"分析.*面试"], keywords=["复盘"], confidence=0.92)
        assert len(r.patterns) == 1
        assert r.confidence == 0.92


class TestIntentDef:
    def test_minimal(self):
        d = IntentDef(id="test", display_name="测试", description="测试意图", route_to="agent")
        assert d.id == "test"
        assert d.rules == []
        assert d.examples == []
        assert d.requires_context is False
        assert d.is_default is False
        assert d.is_special is False

    def test_full(self):
        d = IntentDef(
            id="full", display_name="完整", description="完整意图",
            route_to="agent", rules=[RuleDef()],
            examples=["示例"], requires_context=True,
            is_default=True, is_special=False,
        )
        assert d.is_default is True
        assert len(d.examples) == 1


class TestThresholds:
    def test_defaults(self):
        t = Thresholds()
        assert t.rule == 0.85
        assert t.embedding == 0.78
        assert t.llm == 0.60

    def test_from_config_full(self):
        cfg = {"rule": 0.9, "embedding": 0.8, "llm": 0.65}
        t = Thresholds.from_config(cfg)
        assert t.rule == 0.9
        assert t.embedding == 0.8
        assert t.llm == 0.65

    def test_from_config_partial(self):
        cfg = {"rule": 0.9}
        t = Thresholds.from_config(cfg)
        assert t.rule == 0.9
        assert t.embedding == 0.78  # default


class TestIntentResult:
    def test_minimal(self):
        r = IntentResult(intent="test", confidence=0.9, layer="rule")
        assert r.intent == "test"
        assert r.route_to is None
        assert r.reasoning is None
        assert r.clarification_questions is None
        assert r.metadata is None

    def test_full(self):
        r = IntentResult(
            intent="test", confidence=0.9, layer="rule",
            route_to="agent", reasoning="正则匹配",
            clarification_questions=["你是要A还是B?"],
            metadata={"candidates": []},
        )
        assert r.route_to == "agent"
        assert len(r.clarification_questions) == 1

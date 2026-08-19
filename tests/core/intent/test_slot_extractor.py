import json
import os

import pytest

from app.core.intent.matchers.llm_classifier import LLMClassifier
from app.core.intent.matchers.slot_extractor import SlotExtractor
from app.core.intent.models import IntentResult, SlotValue
from app.core.intent.registry import IntentRegistry
from app.core.intent.router import IntentRouter

SLOTS_CONFIG = os.path.join(os.path.dirname(__file__), "intent_config_slots_test.yaml")


class SpyLLMClient:
    """记录调用的 LLM 桩，返回可配置的固定响应。"""

    def __init__(self, response: str = "{}"):
        self.calls = []
        self._response = response

    def invoke(self, prompt: str, *, response_format=None):
        self.calls.append(prompt)
        return self._response


def slot_json(name, value, evidence, confidence=0.9):
    return json.dumps({"slots": {name: {"value": value, "evidence": evidence, "confidence": confidence}}})


async def make_extractor(config_path=SLOTS_CONFIG, llm=None):
    registry = IntentRegistry(config_path, embedding_client=None)
    await registry.load()
    return SlotExtractor(llm, registry), registry


def make_rule_result(intent_id="report_generation"):
    return IntentResult(intent=intent_id, confidence=0.93, layer="rule", route_to="report_agent")


class TestRegexStage:
    @pytest.mark.asyncio
    async def test_mapping_pattern_canonicalizes_value(self):
        extractor, _ = await make_extractor()
        result = make_rule_result()
        result = await extractor.extract("帮我生成最近一次的报告", result)
        assert result.slots["time_range"].value == "上次"
        assert result.slots["time_range"].source == "rule"
        assert result.missing_required_slots == []

    @pytest.mark.asyncio
    async def test_string_pattern_captures_group(self):
        extractor, _ = await make_extractor()
        result = await extractor.extract("备注：要突出技术深度", make_rule_result())
        assert result.slots["note"].value == "要突出技术深度"

    @pytest.mark.asyncio
    async def test_optional_missing_does_not_trigger_llm(self):
        llm = SpyLLMClient()
        extractor, _ = await make_extractor(llm=llm)
        # time_range 正则命中、report_type/note 未命中，但无必填缺失 → 不应调 LLM
        result = await extractor.extract("帮我生成最近一次的报告", make_rule_result())
        assert llm.calls == []
        assert result.missing_required_slots == []
        assert result.clarification_questions is None


class TestLLMStage:
    @pytest.mark.asyncio
    async def test_llm_fills_missing_required_with_valid_evidence(self):
        # "本月" 不在正则覆盖内，只能由 LLM 补齐，且 evidence 在输入中可定位
        llm = SpyLLMClient(slot_json("time_range", "本月", "本月"))
        extractor, _ = await make_extractor(llm=llm)
        result = await extractor.extract("帮我生成本月的报告", make_rule_result())
        assert len(llm.calls) == 1
        assert result.slots["time_range"].value == "本月"
        assert result.slots["time_range"].source == "llm"
        assert result.missing_required_slots == []

    @pytest.mark.asyncio
    async def test_prompt_contains_examples_and_prohibition(self):
        llm = SpyLLMClient(slot_json("time_range", "本月", "本月"))
        extractor, _ = await make_extractor(llm=llm)
        await extractor.extract("帮我生成本月的报告", make_rule_result())
        prompt = llm.calls[0]
        # 样例进入提示词，且带有防照抄的显式禁令
        assert "帮我生成上次面试的报告" in prompt
        assert "绝对禁止" in prompt
        assert "帮我生成本月的报告" in prompt

    @pytest.mark.asyncio
    async def test_example_contamination_is_rejected(self):
        # 核心防污染用例：LLM 照抄样例值与样例证据，但用户输入中无此文本 → 拒绝
        llm = SpyLLMClient(slot_json("time_range", "上次", "上次"))
        extractor, _ = await make_extractor(llm=llm)
        result = await extractor.extract("帮我生成报告", make_rule_result())
        assert "time_range" not in result.slots
        assert result.missing_required_slots == ["time_range"]
        assert result.clarification_questions == ["您想导出哪次面试的报告？"]

    @pytest.mark.asyncio
    async def test_example_evidence_from_example_input_is_rejected(self):
        # 变体：LLM 用样例输入里的其他片段作证据（样例输入不含于真实输入）→ 拒绝
        llm = SpyLLMClient(slot_json("time_range", "上次", "上次面试的报告"))
        extractor, _ = await make_extractor(llm=llm)
        result = await extractor.extract("帮我生成报告", make_rule_result())
        assert "time_range" not in result.slots

    @pytest.mark.asyncio
    async def test_evidence_in_context_turn_is_accepted(self):
        # 合法的上下文抽取：evidence 定位在对话历史中即可接受
        llm = SpyLLMClient(slot_json("time_range", "上次", "最近一次"))
        extractor, _ = await make_extractor(llm=llm)
        context = {"recent_turns": ["用户：我最近一次面试是昨天"]}
        result = await extractor.extract("帮我生成报告", make_rule_result(), context)
        assert result.slots["time_range"].value == "上次"
        assert result.slots["time_range"].source == "llm"

    @pytest.mark.asyncio
    async def test_llm_value_outside_enum_is_rejected(self):
        llm = SpyLLMClient(slot_json("time_range", "上周", "上周"))
        extractor, _ = await make_extractor(llm=llm)
        result = await extractor.extract("帮我生成上周的报告", make_rule_result())
        assert "time_range" not in result.slots

    @pytest.mark.asyncio
    async def test_invalid_json_is_graceful(self):
        llm = SpyLLMClient("not valid json")
        extractor, _ = await make_extractor(llm=llm)
        result = await extractor.extract("帮我生成报告", make_rule_result())
        assert result.missing_required_slots == ["time_range"]

    @pytest.mark.asyncio
    async def test_no_llm_client_falls_back_to_regex_only(self):
        extractor, _ = await make_extractor(llm=None)
        result = await extractor.extract("帮我生成报告", make_rule_result())
        assert result.missing_required_slots == ["time_range"]
        assert result.clarification_questions == ["您想导出哪次面试的报告？"]

    @pytest.mark.asyncio
    async def test_llm_fallback_disabled_skips_llm(self, tmp_path):
        raw = open(SLOTS_CONFIG, encoding="utf-8").read().replace("llm_fallback: true", "llm_fallback: false")
        cfg = tmp_path / "no_fallback.yaml"
        cfg.write_text(raw, encoding="utf-8")
        llm = SpyLLMClient(slot_json("time_range", "本月", "本月"))
        extractor, registry = await make_extractor(str(cfg), llm=llm)
        assert registry.slot_llm_fallback is False
        result = await extractor.extract("帮我生成本月的报告", make_rule_result())
        assert llm.calls == []
        assert result.missing_required_slots == ["time_range"]


class TestRegistrySlots:
    @pytest.mark.asyncio
    async def test_slots_parsed_and_compiled(self):
        registry = IntentRegistry(SLOTS_CONFIG)
        await registry.load()
        slots = registry.get_intent_slots("report_generation")
        assert [s.name for s in slots] == ["time_range", "report_type", "note"]
        assert slots[0].required is True
        assert registry.slot_extraction_enabled is True
        compiled = registry.get_compiled_slots("report_generation")
        assert len(compiled) == 3

    @pytest.mark.asyncio
    async def test_intent_without_slots(self):
        registry = IntentRegistry(SLOTS_CONFIG)
        await registry.load()
        assert registry.get_intent_slots("general_qa") == []
        assert registry.get_compiled_slots("general_qa") == []


def joint_json(intent, slots=None, confidence=0.9):
    return json.dumps({"intent": intent, "confidence": confidence, "slots": slots or {}})


class TestLLMClassifierJoint:
    """大模型层联合预测：一次调用同时返回意图与槽位。"""

    @pytest.mark.asyncio
    async def test_joint_output_fills_intent_and_slots(self):
        registry = IntentRegistry(SLOTS_CONFIG)
        await registry.load()
        llm = SpyLLMClient(json.dumps({
            "reasoning": "用户要生成报告",
            "intent": "report_generation",
            "confidence": 0.9,
            "slots": {"time_range": {"value": "本月", "evidence": "本月", "confidence": 0.95}},
        }))
        classifier = LLMClassifier(llm, registry)

        result = await classifier.classify(
            "帮我生成本月的报告", candidates=[("report_generation", 0.5)]
        )
        assert result.intent == "report_generation"
        assert result.layer == "llm"
        assert result.slots["time_range"].value == "本月"
        assert result.slots["time_range"].source == "llm"
        assert len(llm.calls) == 1

    @pytest.mark.asyncio
    async def test_joint_prompt_contains_slot_defs_and_examples(self):
        registry = IntentRegistry(SLOTS_CONFIG)
        await registry.load()
        llm = SpyLLMClient(json.dumps({
            "reasoning": "", "intent": "report_generation", "confidence": 0.9, "slots": {},
        }))
        classifier = LLMClassifier(llm, registry)
        await classifier.classify("帮我生成报告", candidates=[("report_generation", 0.5)])
        prompt = llm.calls[0]
        assert "联合预测" in prompt
        assert "time_range" in prompt
        assert "帮我生成上次面试的报告" in prompt      # 槽位样例进入提示词
        assert "绝对禁止" in prompt

    @pytest.mark.asyncio
    async def test_contaminated_slot_rejected_intent_kept(self):
        registry = IntentRegistry(SLOTS_CONFIG)
        await registry.load()
        llm = SpyLLMClient(json.dumps({
            "reasoning": "", "intent": "report_generation", "confidence": 0.88,
            "slots": {"time_range": {"value": "上次", "evidence": "上次"}},   # 照抄样例
        }))
        classifier = LLMClassifier(llm, registry)

        result = await classifier.classify("帮我生成报告", candidates=[("report_generation", 0.5)])
        assert result.intent == "report_generation"
        assert result.slots == {}

    @pytest.mark.asyncio
    async def test_no_slots_key_returns_intent_only(self):
        registry = IntentRegistry(SLOTS_CONFIG)
        await registry.load()
        llm = SpyLLMClient(json.dumps({
            "reasoning": "test", "intent": "general_qa", "confidence": 0.7,
        }))
        classifier = LLMClassifier(llm, registry)
        result = await classifier.classify("你好", candidates=[])
        assert result.intent == "general_qa"
        assert result.slots == {}


class TestJointIntentSwitch:
    """小模型层联合预测：LLM 可在候选意图内修正意图并填槽。"""

    @pytest.mark.asyncio
    async def test_joint_call_switches_intent_within_candidates(self):
        llm = SpyLLMClient(joint_json("general_qa", confidence=0.85))
        extractor, _ = await make_extractor(llm=llm)
        result = await extractor.extract(
            "帮我生成报告", make_rule_result(),
            candidates=["general_qa", "report_generation"],
        )
        assert result.intent == "general_qa"
        assert result.route_to == "general_agent"
        assert result.layer == "llm"                 # 意图由联合预测改判
        assert result.confidence == 0.85
        assert result.slots == {}                    # 新意图无槽位

    @pytest.mark.asyncio
    async def test_joint_call_ignores_intent_outside_candidates(self):
        llm = SpyLLMClient(joint_json("general_qa"))
        extractor, _ = await make_extractor(llm=llm)
        # candidates 缺省 = 仅匹配意图本身，general_qa 越界 → 忽略改判
        result = await extractor.extract("帮我生成报告", make_rule_result())
        assert result.intent == "report_generation"
        assert result.layer == "rule"
        assert result.missing_required_slots == ["time_range"]

    @pytest.mark.asyncio
    async def test_joint_call_fills_slots_for_matched_intent(self):
        # "本月" 不在测试配置的正则覆盖内，由联合预测补齐；意图保持不变
        llm = SpyLLMClient(joint_json("report_generation", {
            "time_range": {"value": "本月", "evidence": "本月", "confidence": 0.9},
        }))
        extractor, _ = await make_extractor(llm=llm)
        result = await extractor.extract("帮我生成本月的报告", make_rule_result())
        assert result.intent == "report_generation"
        assert result.layer == "rule"
        assert result.slots["time_range"].value == "本月"
        assert result.slots["time_range"].source == "llm"

    @pytest.mark.asyncio
    async def test_prompt_without_candidates_lists_only_matched_intent(self):
        llm = SpyLLMClient(joint_json("report_generation"))
        extractor, _ = await make_extractor(llm=llm)
        await extractor.extract("帮我生成报告", make_rule_result())
        prompt = llm.calls[0]
        assert "report_generation" in prompt
        assert "general_qa" not in prompt


class TestLLMLayerNoSecondCall:
    """大模型层已联合预测过（llm_joint_used），不再重复调用。"""

    @pytest.mark.asyncio
    async def test_llm_joint_used_skips_extractor_llm(self):
        llm = SpyLLMClient()
        extractor, _ = await make_extractor(llm=llm)
        result = IntentResult(
            intent="report_generation", confidence=0.9, layer="llm", route_to="report_agent",
            slots={"time_range": SlotValue(value="本月", source="llm", confidence=0.95)},
        )
        result = await extractor.extract("帮我生成本月的报告", result, llm_joint_used=True)
        assert llm.calls == []
        assert result.slots["time_range"].value == "本月"
        assert result.missing_required_slots == []


class TestRouterJointIntegration:
    @pytest.mark.asyncio
    async def test_full_joint_llm_layer_single_call(self):
        # 规则/向量层均未命中 → 大模型层一次联合调用同时给出意图+槽位
        llm = SpyLLMClient(json.dumps({
            "reasoning": "要报告", "intent": "report_generation", "confidence": 0.9,
            "slots": {"time_range": {"value": "本月", "evidence": "本月", "confidence": 0.95}},
        }))
        router = IntentRouter(SLOTS_CONFIG, embedding_client=None, llm_client=llm)
        await router.initialize()

        result = await router.classify("来一份本月的报告")
        assert result.intent == "report_generation"
        assert result.layer == "llm"
        assert result.slots["time_range"].value == "本月"
        assert len(llm.calls) == 1                    # 无第二次抽槽调用

    @pytest.mark.asyncio
    async def test_router_result_standard_json(self):
        llm = SpyLLMClient(slot_json("time_range", "本月", "本月"))
        router = IntentRouter(SLOTS_CONFIG, embedding_client=None, llm_client=llm)
        await router.initialize()

        result = await router.classify("帮我生成本月的报告")
        payload = json.loads(result.to_json())
        assert payload["intent"] == "report_generation"
        assert payload["route_to"] == "report_agent"
        assert payload["slots"]["time_range"]["value"] == "本月"
        assert payload["slots"]["time_range"]["source"] == "llm"
        assert payload["missing_required_slots"] == []


class TestStandardJsonOutput:
    def test_to_dict_shape(self):
        result = IntentResult(
            intent="report_generation", confidence=0.93, layer="rule", route_to="report_agent",
            slots={"time_range": SlotValue(value="上次", source="rule", confidence=1.0)},
            missing_required_slots=["report_type"],
            clarification_questions=["要什么类型？"],
        )
        d = result.to_dict()
        assert set(d.keys()) == {
            "intent", "confidence", "layer", "route_to", "reasoning",
            "slots", "missing_required_slots", "clarification_questions",
        }
        assert d["slots"]["time_range"] == {"value": "上次", "source": "rule", "confidence": 1.0}
        assert json.loads(result.to_json())["intent"] == "report_generation"


class TestRouterSlotIntegration:
    @pytest.mark.asyncio
    async def test_rule_hit_regex_fills_all_slots(self):
        llm = SpyLLMClient()
        router = IntentRouter(SLOTS_CONFIG, embedding_client=None, llm_client=llm)
        await router.initialize()
        result = await router.classify("帮我生成最近一次的面试分析报告")
        assert result.layer == "rule"
        assert result.slots["time_range"].value == "上次"
        assert result.slots["report_type"].value == "面试分析"
        assert result.missing_required_slots == []
        assert llm.calls == []

    @pytest.mark.asyncio
    async def test_router_llm_fills_missing_required(self):
        llm = SpyLLMClient(slot_json("time_range", "本月", "本月"))
        router = IntentRouter(SLOTS_CONFIG, embedding_client=None, llm_client=llm)
        await router.initialize()
        result = await router.classify("帮我生成本月的报告")
        assert result.intent == "report_generation"
        assert result.slots["time_range"].value == "本月"
        assert result.slots["time_range"].source == "llm"

    @pytest.mark.asyncio
    async def test_router_contaminated_llm_returns_question(self):
        llm = SpyLLMClient(slot_json("time_range", "上次", "上次"))
        router = IntentRouter(SLOTS_CONFIG, embedding_client=None, llm_client=llm)
        await router.initialize()
        result = await router.classify("帮我生成报告")
        assert result.intent == "report_generation"
        assert result.layer == "rule"
        assert result.missing_required_slots == ["time_range"]
        assert result.clarification_questions == ["您想导出哪次面试的报告？"]

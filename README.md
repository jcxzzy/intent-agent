# intent-agent

通用意图识别路由器 — 配置驱动的三层短路分类，内置意图（intent）与槽位参数（slots）联合预测，在任何 LangGraph / Agent 框架执行前对用户输入进行意图分类、槽位填充并路由到目标指令 API。

## 核心特性

- **三层短路分类**：规则 → 向量 → 大模型逐层升级，绝大多数流量在廉价层终止，成本与延迟最优
- **意图 + 槽位联合预测**：小模型层和大模型层均可在一次模型输出中同时完成指令 API 判定与槽位参数填充
- **两种槽位抽取方式**：正则抽取（含枚举归一化）与「样例 + 提示词」的 LLM 抽取，正则优先、LLM 兜底
- **防样例污染**：LLM 返回的每个槽位必须携带可在用户输入中定位的 `evidence`，照抄 few-shot 样例值会被结构性拦截
- **标准 JSON 输出**：`IntentResult.to_dict() / to_json()` 一次性返回路由目标与全部槽位参数
- **配置驱动**：意图、规则、槽位、阈值全部由 YAML 定义，支持热重载
- **零强依赖接入**：embedding / LLM 客户端均为可选注入，接口极简（同步/异步自动兼容）
- **可观测性**：内置 `IntentMetrics` 按层级、意图、错误统计分类情况

## 架构

```
用户输入
    │
    ▼
┌─ Layer 0: RuleMatcher ──────────── 正则/关键词（<5ms，零成本）
│      confidence ≥ 0.85 → 命中，进入槽位抽取
│
├─ Layer 1: EmbeddingMatcher ─────── 向量语义相似度（~30ms，小模型）
│      similarity ≥ 0.78 → 命中，携带 top-k 候选意图进入槽位抽取
│
├─ Layer 2: LLMClassifier ────────── 大模型联合预测（~300ms）
│      一次调用输出 {intent, confidence, slots}
│      confidence ≥ 0.60 → 槽位已随联合预测填充，直接返回
│
└─ 兜底: ClarificationGenerator 生成澄清问题，或返回 default 意图（不抽槽）

槽位抽取 SlotExtractor（意图命中后运行）
    Stage 1  正则抽取：零成本，映射式 pattern 可将 "这个月" 归一化为枚举值 "本月"
    Stage 2  小模型层联合预测：必填槽位缺失时发起一次 LLM 调用，
            在候选意图范围内同时修正意图并填充槽位（Layer 2 已联合预测过则跳过）
```

## 安装

要求 Python ≥ 3.10。

```bash
pip install pyyaml numpy        # 运行依赖
pip install pytest pytest-asyncio  # 测试依赖（可选）
```

## 快速开始

### 运行内置示例

```bash
python3 examples/basic_usage.py     # 面试场景（5 个内置意图，含槽位演示）
python3 examples/custom_intents.py  # 自定义配置（客服场景）
```

### 5 分钟集成到你的项目

```python
import asyncio
from app.core.intent import IntentRouter

class MyEmbeddingClient:
    async def embed(self, text: str) -> list[float]:
        ...  # 调用你的 embedding API
    async def embed_batch(self, texts: list[str]) -> list[list[float]]:
        return [await self.embed(t) for t in texts]

class MyLLMClient:
    async def invoke(self, prompt: str, *, response_format: str | None = None) -> str:
        ...  # 调用你的 LLM API，返回 JSON 字符串（同步 invoke 亦可）

async def main():
    router = IntentRouter(
        config_path="app/core/intent/config/intent_config.yaml",
        embedding_client=MyEmbeddingClient(),
        llm_client=MyLLMClient(),
    )
    await router.initialize()

    result = await router.classify("帮我生成本月的报告")

    print(result.intent)        # report_generation
    print(result.route_to)      # report_agent（指令 API 路由目标）
    print(result.slots)         # {'time_range': SlotValue(value='本月', ...)}
    print(result.to_json())     # 标准 JSON，见下文

asyncio.run(main())
```

两个客户端均可省略：无 embedding 客户端时自动跳过 Layer 1；无 LLM 客户端时槽位抽取退化为纯正则模式，未命中意图走 default 兜底。

## 联合预测与标准 JSON 输出

小模型层（embedding 锁定候选）和大模型层（LLM 直判）都通过**一次模型调用**同时输出意图与槽位，最终结果以标准 JSON 一次性返回：

```json
{
  "intent": "report_generation",
  "confidence": 0.91,
  "layer": "llm",
  "route_to": "report_agent",
  "reasoning": "用户要生成本月报告",
  "slots": {
    "time_range": { "value": "本月", "source": "llm", "confidence": 0.95 }
  },
  "missing_required_slots": [],
  "clarification_questions": []
}
```

`slots.*.source` 标记填充来源（`rule` / `llm`）；`missing_required_slots` 非空时，`clarification_questions` 携带配置中预设的追问话术（如 *"您想导出哪次面试的报告？"*），可直接用于向用户反问。

## 槽位抽取

### 两种抽取方式

| 方式 | 触发条件 | 成本 | 说明 |
|:---|:---|:---|:---|
| 正则抽取 | 意图命中后立即执行 | 零 | 字符串式捕获组取值；映射式 `{regex, value}` 将变体归一化为枚举值 |
| LLM 样例+提示词 | 必填槽位正则未命中时 | 一次 LLM 调用 | 槽位定义与 few-shot 样例注入提示词，联合预测填充；小模型路径可在候选内修正意图 |

### 防样例污染（三重保障）

few-shot 样例中的值被 LLM 照抄成抽取结果，是对话系统接入 LLM 的经典风险。本项目从结构上拦截：

1. **提示词禁令**：样例区块显式标注「示例中的输入和值绝对禁止作为抽取结果」
2. **证据定位校验（硬保证）**：LLM 返回的每个槽位必须携带 `evidence`（用户输入中的原文片段），归一化后必须能在用户输入或 `context.recent_turns` 中定位，否则一律丢弃
3. **值域白名单**：enum 槽位强制 `value ∈ enum_values`，number 槽位强制可解析

### 多轮上下文

```python
result = await router.classify(
    "帮我生成报告",
    context={"recent_turns": ["用户：我最近一次面试是昨天"]},
)
# LLM 可依据对话历史中的 "最近一次" 抽取 time_range=上次，evidence 允许定位在历史轮次
```

## 配置文件格式

完整示例见 [`app/core/intent/config/intent_config.yaml`](app/core/intent/config/intent_config.yaml)。

```yaml
thresholds:
  rule: 0.85        # Layer 0 置信度阈值
  embedding: 0.78   # Layer 1 相似度阈值
  llm: 0.60         # Layer 2 置信度阈值

llm:
  model: "gpt-4o-mini"
  temperature: 0.0
  max_tokens: 200
  use_cot: true
  candidate_top_k: 3   # Layer 2 只从小模型 top-k 候选中选择

slot_extraction:
  enabled: true
  llm_fallback: true   # false 时槽位抽取退化为纯正则模式

intents:
  - id: report_generation
    display_name: "报告生成"
    description: "生成面试报告、导出总结"   # 用于 LLM 提示词
    route_to: "report_agent"              # 指令 API 路由目标
    rules:                                # Layer 0 规则（re.search）
      - patterns: ["生成.*报告", "导出.*总结"]
        confidence: 0.93
    examples:                             # Layer 1 示例（预计算 embedding）
      - "帮我生成面试分析报告"
    slots:
      - name: time_range
        type: enum                        # string / number / enum
        required: true
        description: "报告的时间范围"
        enum_values: ["上次", "本周", "本月"]
        patterns:
          - regex: "上次|最近一次"         # 映射式：命中归一化为固定枚举值
            value: "上次"
          - regex: "本月|这个月"
            value: "本月"
        prompt_when_missing: "您想导出哪次面试的报告？"
        examples:                          # few-shot 样例，仅供 LLM 提示词
          - input: "帮我生成上次面试的报告"
            value: "上次"
            evidence: "上次"

  - id: general_qa
    display_name: "通用问答"
    description: "一般性问答和闲聊"
    route_to: "general_agent"
    is_default: true                       # 有且仅有一个意图设为 true
    rules: []
    examples: ["你好", "你能做什么"]
```

## IntentResult 字段说明

| 字段 | 类型 | 说明 |
|------|------|------|
| `intent` | `str` | 意图 ID（小模型层联合预测修正意图后如实更新） |
| `confidence` | `float` | 置信度 0.0–1.0 |
| `layer` | `str` | 命中层级：`rule` / `embedding` / `llm` / `clarification` / `default` |
| `route_to` | `str \| None` | 路由目标（指令 API） |
| `reasoning` | `str \| None` | LLM 推理过程（仅大模型层） |
| `slots` | `dict[str, SlotValue]` | 已填充槽位，`SlotValue(value, source, confidence)` |
| `missing_required_slots` | `list[str]` | 仍缺失的必填槽位 |
| `clarification_questions` | `list[str] \| None` | 澄清/追问话术 |
| `to_dict() / to_json()` | — | 标准 JSON 输出 |

## 可观测性与热重载

```python
# 分类统计：总量 / 按层级 / 按意图 / 错误数
router.metrics.classify_total
router.metrics.classify_by_layer    # {'rule': 42, 'llm': 7, ...}
router.metrics.classify_by_intent
router.metrics.classify_errors

# 修改 YAML 后无需重建实例
await router.reload()
```

## 项目结构

```
app/core/intent/
├── models.py              # IntentDef / SlotDef / SlotValue / IntentResult / IntentMetrics
├── registry.py            # 配置解析、正则预编译、embedding 预计算
├── router.py              # IntentRouter：三层短路 + 统一出口（槽位抽取/指标）
├── config/
│   └── intent_config.yaml # 默认配置（5 个意图 + 槽位示例）
└── matchers/
    ├── rule_matcher.py        # Layer 0 正则/关键词
    ├── embedding_matcher.py   # Layer 1 向量相似度
    ├── llm_classifier.py      # Layer 2 大模型联合预测（intent+slots）
    ├── slot_extractor.py      # 槽位抽取：正则 + 小模型层联合预测
    ├── clarification.py       # 兜底澄清问题生成
    └── _slot_utils.py         # 共享校验：证据定位 / 枚举白名单 / 提示词拼装

examples/                  # 可运行示例（见 examples/README.md）
tests/core/intent/         # 68 个单元测试（含防样例污染、联合预测用例）
```

## 运行测试

```bash
python3 -m pytest tests/ -q
```

## 设计约束

- **无状态**：库不持有会话状态；多轮上下文由调用方经 `context` 传入
- **意图切换受限**：小模型层联合预测只允许在 embedding 候选内修正意图，不允许越权覆盖
- **正则优先**：正则与 LLM 结果冲突时以正则的归一化值为准；已填充槽位不触发额外 LLM 调用
- 动态增删意图（`add_intent` / `remove_intent`）暂未实现，可通过 `reload()` 加载新配置替代

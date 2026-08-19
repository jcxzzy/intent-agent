# Intent Router 快速开始

通用意图识别路由器 — 配置驱动的三层短路分类，在任何 LangGraph / Agent 框架执行前对用户输入进行意图分类并路由。

## 快速开始

### 1. 安装依赖

```bash
pip install pyyaml numpy
```

### 2. 运行示例

```bash
# 基础用法 — 面试场景（5 个内置意图）
python3 examples/basic_usage.py

# 自定义配置 — 客服场景（退款/投诉/咨询）
python3 examples/custom_intents.py
```

### 3. 5 分钟集成到你的项目

```python
import asyncio
from app.core.intent import IntentRouter

# 实现 embedding 客户端接口
class MyEmbeddingClient:
    async def embed(self, text: str) -> list[float]:
        ...  # 调用你的 embedding API

    async def embed_batch(self, texts: list[str]) -> list[list[float]]:
        return [await self.embed(t) for t in texts]

# 实现 LLM 客户端接口
class MyLLMClient:
    async def invoke(self, prompt: str, *, response_format: str | None = None) -> str:
        ...  # 调用你的 LLM API，返回 JSON 字符串

async def main():
    router = IntentRouter(
        config_path="path/to/your/intent_config.yaml",
        embedding_client=MyEmbeddingClient(),
        llm_client=MyLLMClient(),
    )
    await router.initialize()

    result = await router.classify("用户输入的消息")
    print(result.intent)       # 意图 ID
    print(result.confidence)   # 置信度 0.0-1.0
    print(result.layer)        # 命中层级: rule / embedding / llm / clarification / default
    print(result.route_to)     # 路由目标 agent

asyncio.run(main())
```

**LLM 客户端**也可以是同步的（`invoke` 返回字符串），框架会自动兼容。

## 客户端接口说明

### Embedding 客户端

```python
class EmbeddingClient:
    async def embed(self, text: str) -> np.ndarray | list[float]
    async def embed_batch(self, texts: list[str]) -> list[np.ndarray | list[float]]
```

### LLM 客户端

```python
class LLMClient:
    # 同步或异步均可
    def invoke(self, prompt: str, *, response_format: str | None = None) -> str
    # 或
    async def invoke(self, prompt: str, *, response_format: str | None = None) -> str
```

返回值必须是 JSON 字符串（大模型层联合预测，一次输出意图与槽位）：
`{"reasoning": "...", "intent": "意图ID", "confidence": 0.0-1.0, "slots": {"槽位名": {"value": ..., "evidence": "原文依据"}}}`

## 配置文件格式

```yaml
# 各层阈值（全部可调）
thresholds:
  rule: 0.85        # Layer 0 正则/关键词置信度阈值
  embedding: 0.78   # Layer 1 向量相似度阈值
  llm: 0.60         # Layer 2 LLM 置信度阈值

# Layer 2 LLM 参数
llm:
  model: "gpt-4o-mini"
  temperature: 0.0
  max_tokens: 200
  use_cot: true
  candidate_top_k: 3  # LLM 只从 Layer 1 的 top-k 候选中选择

# 意图定义（可定义任意多个）
intents:
  - id: my_intent              # 唯一标识
    display_name: "显示名称"
    description: "意图描述"      # 用于 LLM prompt
    route_to: "target_agent"    # 路由目标
    rules:                      # Layer 0 规则
      - patterns: ["正则1", "正则2"]  # Python re.search
        confidence: 0.92
      - keywords: ["关键词1", "关键词2"]
        confidence: 0.85
    examples:                   # Layer 1 示例（会被预计算 embedding）
      - "示例用户输入1"
      - "示例用户输入2"
    requires_context: false     # 可选：是否需要多轮上下文
    is_default: false           # 有且仅有一个意图设为 true

  - id: fallback
    display_name: "兜底"
    description: "兜底意图"
    route_to: "general_agent"
    is_default: true            # 必须有一个 default
    rules: []
    examples: ["你好", "随便聊聊"]
```

## 架构概览

```
用户输入
    │
    ▼
IntentRouter.classify(message)
    │
    ├─ Layer 0: RuleMatcher（正则/关键词，<5ms）
    │    confidence ≥ 0.85 → 返回
    │    未命中 ↓
    │
    ├─ Layer 1: EmbeddingMatcher（向量相似度，~30ms）
    │    similarity ≥ 0.78 → 返回
    │    低于阈值 ↓
    │
    ├─ Layer 2: LLMClassifier（few-shot + CoT，~300ms）
    │    confidence ≥ 0.60 → 返回
    │    低于阈值 ↓
    │
    └─ ClarificationGenerator → 返回 clarification_needed
```

## IntentResult 字段说明

| 字段 | 类型 | 说明 |
|------|------|------|
| `intent` | `str` | 匹配到的意图 ID |
| `confidence` | `float` | 置信度 0.0-1.0 |
| `layer` | `str` | 命中层级: `rule` / `embedding` / `llm` / `clarification` / `default` |
| `route_to` | `str \| None` | 路由目标 agent |
| `reasoning` | `str \| None` | LLM 推理过程（仅 Layer 2） |
| `slots` | `dict` | 已填充槽位 `{name: SlotValue(value, source, confidence)}` |
| `missing_required_slots` | `list[str]` | 仍缺失的必填槽位 |
| `clarification_questions` | `list[str] \| None` | 澄清/缺槽追问话术 |

完整字段与槽位配置说明见[项目根 README](../README.md)。

## 运行测试

```bash
pip install pytest pytest-asyncio
python3 -m pytest tests/core/intent/ -v
```

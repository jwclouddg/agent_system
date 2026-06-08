# Agent 工作流与状态机设计（工业级标准）

> **本章定位**：深入 Agent 的核心工程实现——生产级 ReAct Agent、中间件模式、LangGraph 状态机、Checkpointer 持久化、流式架构与异步并发。推理范式理论请参见[第3章](03-Agent认知架构与推理范式.md)，框架选型请参见[第4章](04-Agent工程框架与选型.md)。

---

## 1. 生产级 ReAct Agent 增强实现

### 1.1 传统 ReAct 的问题

```python
# 传统 ReAct - 在生产环境容易出错的三大问题
thought = llm("What should I do?")  # 1. 无超时控制
action = parse_action(thought)       # 2. 解析可能失败且无容错
result = execute(action)             # 3. 无状态追踪和错误恢复
```

### 1.2 生产级增强实现

```python
from enum import Enum
from typing import Optional, List
import asyncio
import re
import time
import logging

logger = logging.getLogger(__name__)

class AgentState(Enum):
    THINKING = "thinking"
    ACTING = "acting"
    OBSERVING = "observing"
    FINISHED = "finished"
    FAILED = "failed"

class EnhancedReActAgent:
    """生产级 ReAct Agent - 含超时、重试、统计、状态管理
    
    生产环境关键设计：
    - 每一步都有明确的状态转换，便于监控和调试
    - 超时保护：防止单个步骤卡死整个 Agent
    - 统计收集：Token 消耗、工具调用次数、错误率
    - 可恢复性：状态持久化后支持断点续传
    """

    def __init__(self, llm, tools: list, max_iterations: int = 10):
        self.llm = llm
        self.tools = {tool.name: tool for tool in tools}
        self.max_iterations = max_iterations
        self.state = AgentState.THINKING
        self.history = []
        self.stats = {"iterations": 0, "tool_calls": 0, "errors": 0, "total_tokens": 0}

    async def run(self, task: str) -> dict:
        self.history = [{"role": "user", "content": task}]

        try:
            for iteration in range(self.max_iterations):
                self.stats["iterations"] = iteration + 1

                # 1. 思考阶段
                self.state = AgentState.THINKING
                thought = await self._think()

                # 2. 检查是否完成
                if self._is_finished(thought):
                    self.state = AgentState.FINISHED
                    return {
                        "status": "success",
                        "answer": self._extract_answer(thought),
                        "history": self.history,
                        "stats": self.stats
                    }

                # 3. 行动阶段 - 解析工具调用
                self.state = AgentState.ACTING
                action = self._parse_action(thought)

                if not action:
                    self.history.append({
                        "role": "system",
                        "content": "Failed to parse action. Please reformulate."
                    })
                    continue

                # 4. 执行行动（带超时和错误处理）
                try:
                    observation = await self._execute_with_timeout(action, timeout=30)
                except TimeoutError:
                    observation = "Action timed out after 30 seconds"
                    self.stats["errors"] += 1
                except Exception as e:
                    observation = f"Error: {str(e)}"
                    self.stats["errors"] += 1

                # 5. 观察阶段
                self.state = AgentState.OBSERVING
                self.history.append({"role": "assistant", "content": thought})
                self.history.append({"role": "observation", "content": observation})

            self.state = AgentState.FAILED
            return {
                "status": "max_iterations_reached",
                "answer": "Could not complete task within iteration limit",
                "history": self.history,
                "stats": self.stats
            }

        except Exception as e:
            self.state = AgentState.FAILED
            return {"status": "error", "error": str(e), "history": self.history, "stats": self.stats}

    async def _think(self) -> str:
        prompt = self._build_react_prompt()
        response = await self.llm.generate_async(prompt, temperature=0.7, max_tokens=500)
        return response

    def _build_react_prompt(self) -> str:
        tools_desc = "\n".join([f"- {name}: {tool.description}" for name, tool in self.tools.items()])
        history_str = "\n".join([f"{msg['role']}: {msg['content']}" for msg in self.history[-6:]])

        return f"""You are an intelligent agent that can use tools to solve tasks.

Available tools:
{tools_desc}

Use the following format:
Thought: you should always think about what to do
Action: the action to take, should be one of [{', '.join(self.tools.keys())}]
Action Input: the input to the action
Observation: the result of the action
... (this Thought/Action/Action Input/Observation can repeat N times)
Thought: I now know the final answer
Final Answer: the final answer to the original input question

Current conversation:
{history_str}

Thought:"""

    def _parse_action(self, thought: str) -> Optional[dict]:
        """解析行动，容错处理多种格式"""
        patterns = [
            r"Action:\s*(\w+)\s*Action Input:\s*(.+)",
            r"Action:\s*(\w+)\s*\n\s*Action Input:\s*(.+)",
            r'"action":\s*"(\w+)",\s*"input":\s*"([^"]+)"'
        ]
        for pattern in patterns:
            match = re.search(pattern, thought, re.DOTALL)
            if match:
                action_name = match.group(1).strip()
                action_input = match.group(2).strip()
                if action_name in self.tools:
                    return {"name": action_name, "input": action_input}
        return None

    async def _execute_with_timeout(self, action: dict, timeout: int = 30) -> str:
        tool = self.tools[action["name"]]
        try:
            result = await asyncio.wait_for(tool.execute(action["input"]), timeout=timeout)
            self.stats["tool_calls"] += 1
            return str(result)[:2000]  # 限制返回长度，防止上下文爆炸
        except asyncio.TimeoutError:
            raise TimeoutError(f"Tool {action['name']} timed out")

    def _is_finished(self, thought: str) -> bool:
        return "Final Answer:" in thought or "I now know" in thought

    def _extract_answer(self, thought: str) -> str:
        if "Final Answer:" in thought:
            return thought.split("Final Answer:")[1].strip()
        return thought
```

---

## 2. 生产级中间件模式

### 2.1 中间件链架构

中间件模式是 Agent 框架中最核心的可扩展性设计。参考 Django/Express.js 的中间件思想，将横切关注点（日志、认证、限流、缓存）与 Agent 业务逻辑解耦。

```
[用户请求] → [中间件管道] → [Agent 核心] → [中间件管道] → [响应]
                  │                                  │
     ┌────────────┼────────────┐         ┌────────────┼────────────┐
     │            │            │         │            │            │
  [认证]      [限流]      [日志]      [缓存]      [审计]      [格式化]
```

### 2.2 中间件实现

```python
from typing import Any, Callable, List, Dict, Optional
from abc import ABC, abstractmethod
from dataclasses import dataclass, field
from datetime import datetime
import time

@dataclass
class AgentContext:
    """Agent 执行上下文 - 在中间件链中传递"""
    task: str
    user_id: str
    session_id: str
    metadata: Dict = field(default_factory=dict)
    start_time: float = field(default_factory=time.time)
    tokens_used: int = 0
    tool_calls: int = 0
    errors: List[str] = field(default_factory=list)

class AgentMiddleware(ABC):
    """Agent 中间件基类"""
    @abstractmethod
    async def before(self, context: AgentContext, inputs: Dict) -> Dict:
        return inputs

    @abstractmethod
    async def after(self, context: AgentContext, result: Any) -> Any:
        return result

class LoggingMiddleware(AgentMiddleware):
    """日志中间件：记录每次 Agent 调用的详细信息"""
    async def before(self, context, inputs):
        context.metadata["log_start"] = datetime.now().isoformat()
        return inputs

    async def after(self, context, result):
        duration = time.time() - context.start_time
        logger.info("Agent execution", extra={
            "user_id": context.user_id,
            "session_id": context.session_id,
            "duration_ms": duration * 1000,
            "tokens_used": context.tokens_used,
            "tool_calls": context.tool_calls,
            "errors": len(context.errors),
        })
        return result

class RateLimitMiddleware(AgentMiddleware):
    """限流中间件：基于用户/会话的 Token Bucket 速率限制"""
    def __init__(self, max_requests_per_minute: int = 60):
        self.max_rpm = max_requests_per_minute
        self._window: Dict[str, List[float]] = {}

    async def before(self, context, inputs):
        key = f"{context.user_id}:{context.session_id}"
        now = time.time()
        window = self._window.setdefault(key, [])
        window[:] = [t for t in window if now - t < 60]
        if len(window) >= self.max_rpm:
            raise Exception(f"Rate limit exceeded: {self.max_rpm} req/min")
        window.append(now)
        return inputs

    async def after(self, context, result):
        return result

class CacheMiddleware(AgentMiddleware):
    """缓存中间件：基于语义相似度的响应缓存"""
    def __init__(self, vector_store, similarity_threshold: float = 0.92):
        self.vector_store = vector_store
        self.threshold = similarity_threshold

    async def before(self, context, inputs):
        query_embedding = await self.vector_store.embed(inputs["task"])
        cached = await self.vector_store.search(query_embedding, top_k=1)
        if cached and cached[0].score >= self.threshold:
            context.metadata["cache_hit"] = True
            return {**inputs, "_cached_response": cached[0].metadata["response"]}
        context.metadata["cache_hit"] = False
        return inputs

    async def after(self, context, result):
        if not context.metadata.get("cache_hit"):
            embedding = await self.vector_store.embed(context.task)
            await self.vector_store.store(embedding, metadata={"response": str(result)})
        return result

class MiddlewareChain:
    """中间件链管理器 — 洋葱模型"""
    def __init__(self):
        self.middlewares: List[AgentMiddleware] = []

    def use(self, middleware: AgentMiddleware):
        self.middlewares.append(middleware)

    async def execute(self, agent_fn: Callable, context: AgentContext, inputs: Dict) -> Any:
        # Before chain（正向）
        for mw in self.middlewares:
            inputs = await mw.before(context, inputs)
            if "_cached_response" in inputs:
                return inputs["_cached_response"]

        # Agent 执行
        try:
            result = await agent_fn(inputs)
        except Exception as e:
            context.errors.append(str(e))
            result = {"error": str(e), "status": "failed"}

        # After chain（反向）
        for mw in reversed(self.middlewares):
            result = await mw.after(context, result)

        return result
```

### 2.3 中间件执行顺序原则

1. **安全相关**放在最外层（认证、授权、输入消毒）
2. **流量控制**次外层（限流、熔断）
3. **可观测性**包裹所有层（日志、Metrics、追踪）
4. **业务逻辑**在最内层（缓存、数据转换）

---

## 3. LangGraph 状态机与 Checkpointer

### 3.1 核心架构

一个生产级的 Agent 状态机包含三个核心节点：
1. **Agent Node**: 调用 LLM 进行推理
2. **Tool Node**: 执行外部工具调用
3. **Human-in-the-loop Node**: 关键操作前的人工审核

```python
from typing import TypedDict, Annotated, Sequence
import operator
from langchain_core.messages import BaseMessage, ToolMessage
from langgraph.graph import StateGraph, END
from langgraph.checkpoint.memory import MemorySaver

class AgentState(TypedDict):
    messages: Annotated[Sequence[BaseMessage], operator.add]
    next_step: str

def call_llm(state: AgentState):
    messages = state["messages"]
    response = llm.invoke(messages)
    return {"messages": [response], "next_step": "tools" if response.tool_calls else "end"}

def execute_tools(state: AgentState):
    last_message = state["messages"][-1]
    tool_outputs = []
    for tool_call in last_message.tool_calls:
        result = tool_registry.invoke(tool_call)
        tool_outputs.append(ToolMessage(content=str(result), tool_call_id=tool_call["id"]))
    return {"messages": tool_outputs, "next_step": "agent"}

def should_continue(state: AgentState):
    return "tools" if state["next_step"] == "tools" else END

# 构建图
workflow = StateGraph(AgentState)
workflow.add_node("agent", call_llm)
workflow.add_node("tools", execute_tools)
workflow.set_entry_point("agent")
workflow.add_conditional_edges("agent", should_continue, {"tools": "tools", "end": END})
workflow.add_edge("tools", "agent")

# 编译 - 生产环境替换为 PostgresSaver
checkpointer = MemorySaver()
app = workflow.compile(checkpointer=checkpointer)
```

### 3.2 Checkpointer 的价值

- **断点恢复**: 长周期任务中断后无缝恢复
- **人机协同**: 在特定节点暂停等待人工审核（`interrupt_before`/`interrupt_after`）
- **审计追踪**: 记录每一步 State Snapshot，支持时间旅行调试
- **状态序列化**: 支持 SQLite / Postgres / Redis 多种后端

### 3.3 生产级存储方案

| 方案 | 适用场景 | 读写延迟 | 容量 | 推荐度 |
|------|---------|---------|------|--------|
| Redis | 短期高频会话 | <1ms | 中等 | ⭐⭐⭐⭐⭐ |
| PostgreSQL | 长期审计查询 | 5-20ms | 大 | ⭐⭐⭐⭐ |
| SQLite | 单机原型 | 1-5ms | 小 | ⭐⭐ |
| S3/GCS | 归档上下文快照 | 50-200ms | 无限 | ⭐⭐⭐ |

---

## 4. 流式处理与异步架构

### 4.1 流式 Agent 架构

流式处理是 Agent 系统核心工程挑战之一。与传统 API 不同，Agent 需要在 LLM 生成的同时并行处理工具调用、状态更新和 UI 更新。

**多层流式架构**:
| 层级 | 内容 | 协议 |
|------|------|------|
| L1 文本流 | Token 级别的增量文字 | SSE: text_delta |
| L2 工具调用流 | 工具调用开始/参数增量/完成 | SSE: tool_call_start/end |
| L3 状态流 | 当前执行阶段、思考/执行/等待 | SSE: state_update |
| L4 元数据流 | Token 消耗、延迟、置信度 | SSE: metadata |

### 4.2 AsyncIO 并发模式

Python Agent 系统的并发挑战：LLM API 调用是 IO 密集型（网络等待），工具执行可能是 CPU 密集型。

| 模式 | 适用场景 | 实现 | 注意事项 |
|------|----------|------|----------|
| asyncio | IO 密集型（API 调用、DB 查询） | async/await + asyncio.gather | 不能阻塞 event loop |
| ThreadPool | CPU 密集型工具（数据处理） | ThreadPoolExecutor | GIL 限制 |
| ProcessPool | 真正 CPU 密集（模型推理） | ProcessPoolExecutor | 进程间通信开销 |

**生产级 Async Agent Loop 最佳实践**:
- 使用 `asyncio.Semaphore` 限制并发 LLM 调用数
- 使用 `asyncio.wait_for()` 设置每步超时
- 使用 `asyncio.TaskGroup` (Python 3.11+) 管理并发子任务
- 异常隔离：一个子任务失败不影响其他

### 4.3 背压与流量控制

当 Agent 请求速率超过下游处理能力时，需要背压机制：
- **LLM Rate Limit**: Token Bucket 限制 LLM 调用速率
- **工具调用队列**: 有界队列缓冲工具调用请求
- **优先级队列**: 高优先级请求（用户交互）优先于后台任务
- **自适应限流**: 根据下游响应时间动态调整发送速率

---

## 5. Agent 执行追踪

```python
class AgentExecutionTracer:
    """Agent 执行过程追踪器"""
    def __init__(self):
        self.traces = []
        self.current_trace = None

    def start_trace(self, task: str, agent_id: str):
        self.current_trace = {
            "task": task, "agent_id": agent_id,
            "start_time": time.time(), "steps": []
        }

    def record_step(self, step_type: str, data: dict):
        if self.current_trace:
            self.current_trace["steps"].append({
                "type": step_type, "timestamp": time.time(), "data": data
            })

    def end_trace(self, result: dict):
        if self.current_trace:
            self.current_trace["end_time"] = time.time()
            self.current_trace["duration"] = \
                self.current_trace["end_time"] - self.current_trace["start_time"]
            self.current_trace["result"] = result
            self.traces.append(self.current_trace)
            trace = self.current_trace
            self.current_trace = None
            return trace

    def get_analytics(self, agent_id: str = None) -> dict:
        filtered = self.traces
        if agent_id:
            filtered = [t for t in filtered if t["agent_id"] == agent_id]
        total = len(filtered)
        successful = sum(1 for t in filtered if t.get("result", {}).get("status") == "success")
        durations = [t["duration"] for t in filtered if "duration" in t]
        import numpy as np
        return {
            "total_executions": total,
            "success_rate": successful / max(1, total),
            "avg_duration": np.mean(durations) if durations else 0,
            "p95_duration": np.percentile(durations, 95) if durations else 0
        }
```

---

## 6. 容错与弹性设计

### 6.1 优雅降级策略

```
降级层次：
NORMAL → DEGRADED → RECOVERING → NORMAL
  ↓         ↓
FAILED ← CRITICAL
```

- **NORMAL**: 所有功能正常
- **DEGRADED**: 部分高级功能不可用（如代码解释器降级为纯文本推理）
- **RECOVERING**: 降级条件消除后逐步恢复
- **CRITICAL**: 核心功能受影响，需人工介入

### 6.2 重试机制

| 策略 | 适用场景 | 参数建议 |
|------|---------|---------|
| 固定间隔 | 瞬时故障 | interval=2s, max_retries=3 |
| 指数退避 | 服务过载 | base=1s, multiplier=2, max=30s, jitter=True |
| 基于错误类型 | 混合场景 | 4xx 不重试, 5xx 重试, 429 用 Retry-After |

### 6.3 幂等性设计

Agent 工具调用必须考虑幂等性：
- **天然幂等**: 查询、读取、搜索
- **需要幂等键**: 创建、更新、删除 — 客户端生成唯一幂等键，服务端去重
- **去重缓存**: 已完成调用结果缓存，相同参数+幂等键直接返回

---

## 关键参考文献

- LangGraph Documentation: Agent Protocol & State Management (2024)
- LangChain Documentation: LCEL & Callbacks System (2024)
- Yao et al. "ReAct: Synergizing Reasoning and Acting in Language Models" (ICLR 2023)
- Google SRE Book. "Handling Overload" — Retry Budget / Circuit Breaker patterns
- Nygard. "Release It!: Design and Deploy Production-Ready Software" (2007) — Stability Patterns

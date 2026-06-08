# 多Agent协作与编排（工业级标准）

> **本章定位**：深入多Agent系统的协作拓扑、编排引擎实现、通信协议（MCP/A2A）、负载均衡与故障恢复。框架选型请参见[第4章](04-Agent工程框架与选型.md)，单Agent工作流请参见[第5章](05-Agent工作流与状态机设计.md)。

---

## 1. 多Agent协作的核心拓扑

多Agent协作是 Agent 系统从"单人工具"进化为"团队系统"的关键能力。单个 Agent 受限于上下文窗口、工具数量和推理能力，而多Agent系统通过分工协作可以处理更大规模、更复杂的任务。

### 1.1 四种核心拓扑

```
1. 层次化 (Hierarchical)
   [管理者Agent] → 分配任务 → [Worker Agent 1, 2, 3...]
   优势: 结构清晰，易于控制和审计
   劣势: 管理者成为瓶颈和单点故障
   适用: 任务明确、可分解的场景（企业工作流、项目分解）

2. 对等网络 (Peer-to-Peer)
   [Agent A] ↔ [Agent B] ↔ [Agent C]
   优势: 无单点故障，弹性好，可扩展
   劣势: 协调复杂，可能死锁或循环对话
   适用: 探索性任务、分布式问题求解

3. 市场机制 (Market-Based)
   [任务发布者] → 竞标 → [Agent 1, 2, 3...]
   优势: 负载均衡，资源优化，Agent竞争提升质量
   劣势: 竞标开销大，评估机制复杂
   适用: 大规模任务批处理、资源受限场景

4. 黑板架构 (Blackboard)
   [Agent A] → [共享黑板] ← [Agent B]
   优势: 松耦合，易于扩展，Agent可动态加入
   劣势: 黑板成为瓶颈，需要并发控制
   适用: 持续分析场景（监控、实时数据处理）
```

### 1.2 业界框架对比

| 框架 | 机构 | 拓扑 | 通信方式 | 适用场景 |
|------|------|------|----------|----------|
| AutoGen | Microsoft | 层次化+对等 | 对话驱动 | 研究、快速原型 |
| CrewAI | CrewAI | 层次化 | 角色+任务 | 商业工作流 |
| LangGraph | LangChain | 图定义 | 状态图 | 复杂DAG工作流 |
| Swarm | OpenAI | 对等 | 函数调用交接 | 轻量级多Agent |
| MetaGPT | DeepWisdom | 层次化(SOP) | 消息总线 | 软件工程 |
| AG2 | AG2.ai | 灵活拓扑 | 对话+事件 | 企业系统 |

---

## 2. 层次化编排引擎实现

### 2.1 生产级管理者-Worker模式

```python
from typing import List, Dict, Any, Optional
from dataclasses import dataclass, field
from enum import Enum
import asyncio
import uuid
import time

class AgentRole(Enum):
    MANAGER = "manager"
    WORKER = "worker"
    OBSERVER = "observer"
    CRITIC = "critic"

class TaskStatus(Enum):
    PENDING = "pending"
    ASSIGNED = "assigned"
    IN_PROGRESS = "in_progress"
    COMPLETED = "completed"
    FAILED = "failed"
    BLOCKED = "blocked"

@dataclass
class AgentCapability:
    """Agent能力声明 — 用于能力匹配和负载均衡"""
    name: str
    description: str
    tools: List[str]
    expertise: List[str]
    max_concurrent_tasks: int = 1
    average_latency_ms: float = 1000.0
    success_rate: float = 1.0

@dataclass
class SubTask:
    task_id: str
    description: str
    assigned_agent: Optional[str] = None
    status: TaskStatus = TaskStatus.PENDING
    dependencies: List[str] = field(default_factory=list)
    result: Optional[str] = None
    attempts: int = 0
    max_attempts: int = 3
    deadline: Optional[float] = None

class HierarchicalOrchestrator:
    """层次化编排器
    
    生产特性:
    1. 能力匹配: 根据Agent能力自动分配任务
    2. 负载均衡: 避免单个Agent过载
    3. 故障转移: Agent失败时自动重新分配
    4. DAG依赖解析: 拓扑排序确保执行顺序
    5. 进度监控: 实时追踪所有子任务状态
    6. 超时处理: 任务超时自动取消和重分配
    """

    def __init__(self, manager_llm_client):
        self.manager_llm = manager_llm_client
        self.agents: Dict[str, dict] = {}
        self.tasks: Dict[str, SubTask] = {}
        self.task_queue: List[str] = []
        self.heartbeat_timeout = 30  # 心跳超时（秒）
    
    def register_agent(self, agent_id: str, role: AgentRole, capabilities: AgentCapability):
        self.agents[agent_id] = {
            "agent_id": agent_id, "role": role,
            "capabilities": capabilities, "current_tasks": [],
            "is_busy": False, "error_count": 0,
            "last_heartbeat": time.time()
        }
    
    async def execute_workflow(self, goal: str) -> Dict[str, Any]:
        # Step 1: 任务分解 (Manager)
        subtasks = await self._decompose_task(goal)
        for task in subtasks:
            self.tasks[task.task_id] = task
            self.task_queue.append(task.task_id)
        
        # Step 2: 执行循环
        results = await self._execution_loop()
        
        # Step 3: 结果汇总
        return self._summarize_results(results)
    
    async def _decompose_task(self, goal: str) -> List[SubTask]:
        prompt = f"""Break down the goal into subtasks.
Goal: {goal}
Available Agents: {self._format_agent_list()}
Output JSON: [{{"description": "...", "dependencies": []}}]"""
        response = await self.manager_llm.agenerate(prompt)
        task_specs = self._parse_json(response)
        return [
            SubTask(task_id=f"task_{i}_{uuid.uuid4().hex[:8]}",
                    description=spec["description"],
                    dependencies=spec.get("dependencies", []))
            for i, spec in enumerate(task_specs)
        ]
    
    async def _execution_loop(self) -> Dict[str, str]:
        results = {}
        while self.task_queue:
            ready_tasks = [tid for tid in self.task_queue 
                          if all(dep in results for dep in self.tasks[tid].dependencies)]
            if not ready_tasks:
                # 检查死锁
                if all(tid not in ready_tasks for tid in self.task_queue):
                    raise RuntimeError("Deadlock detected in task dependencies")
                await asyncio.sleep(0.1)
                continue
            
            for task_id in ready_tasks:
                task = self.tasks[task_id]
                agent_id = self._select_best_agent(task)
                if agent_id:
                    self.task_queue.remove(task_id)
                    task.assigned_agent = agent_id
                    task.status = TaskStatus.ASSIGNED
                    result = await self._execute_task(agent_id, task)
                    results[task_id] = result
        
        return results
    
    def _select_best_agent(self, task: SubTask) -> Optional[str]:
        """能力匹配 + 负载均衡"""
        available = [aid for aid, a in self.agents.items()
                    if not a["is_busy"] and a["role"] in [AgentRole.WORKER, AgentRole.MANAGER]]
        if not available:
            return None
        # 按能力匹配度 + 成功率排序
        scored = [(aid, self._capability_match(aid, task) * self.agents[aid]["capabilities"].success_rate)
                  for aid in available]
        scored.sort(key=lambda x: x[1], reverse=True)
        return scored[0][0] if scored else None
    
    def _capability_match(self, agent_id: str, task: SubTask) -> float:
        """基于任务描述和Agent专长计算匹配度（生产环境使用Embedding相似度）"""
        return 0.8  # 简化实现
    
    def _format_agent_list(self) -> str:
        return "\n".join([
            f"- {aid}: {a['capabilities'].name} ({a['capabilities'].description})"
            for aid, a in self.agents.items()
        ])
    
    def _parse_json(self, text: str) -> list:
        import json, re
        m = re.search(r'\[.*\]', text, re.DOTALL)
        return json.loads(m.group()) if m else []
    
    async def _execute_task(self, agent_id: str, task: SubTask) -> str:
        """执行单个任务，含超时和重试"""
        # 生产环境：通过 gRPC/消息队列 调用远程 Agent
        return f"Result of {task.description}"
    
    def _summarize_results(self, results: Dict[str, str]) -> Dict:
        return {"status": "completed", "subtask_results": results, "total_tasks": len(results)}
```

---

## 3. Agent 间通信协议

### 3.1 MCP（Model Context Protocol）

Anthropic 2024 年发布的 MCP 协议定义了 Agent 与工具之间的标准通信协议。类似于 USB-C 统一了硬件接口，MCP 采用 Client-Server 架构，工具提供方只需实现一个 MCP Server，任何支持 MCP 的 Agent 框架都可使用该工具。

### 3.2 A2A（Agent-to-Agent）协议

Google 提出的 A2A 协议专注于 Agent 之间的通信标准化。核心概念：
- **Agent Card**: 每个 Agent 发布自己的能力描述（类似 OpenAPI）
- **Task**: Agent 间传递的工作单元，有唯一 ID 和状态
- **Message**: Agent 间的标准化消息格式
- **Streaming**: 支持长时间运行任务的进度推送

### 3.3 通信模式选择

| 模式 | 协议 | 延迟 | 可靠性 | 适用场景 |
|------|------|------|--------|----------|
| 同步 RPC | gRPC/HTTP | 低 | 高 | 即时响应需求 |
| 异步消息 | Kafka/NATS | 中 | 最高 | 高吞吐、解耦 |
| 事件驱动 | WebSocket/SSE | 低 | 中 | 实时协作 |
| 共享存储 | Redis/DB | 中 | 高 | 松耦合黑板模式 |

---

## 4. 多Agent系统生产挑战

### 4.1 协调成本与最优Agent数量

Brooks 定律（"向延期的项目添加人力会使它更延期"）在 Agent 系统中同样适用。协调开销可能超过分工收益。

**最佳实践**: 
- 2-3 个 Agent：适合简单工作流（如 Researcher + Writer + Reviewer）
- 5-7 个 Agent：中等复杂度的上限
- 超过 10 个 Agent：需要严格的分层管理和自动化协调

### 4.2 常见故障模式

| 故障模式 | 症状 | 解决方案 |
|---------|------|---------|
| 循环对话 | Agent A 和 B 无限互相提问 | 设置最大轮次、引入终止条件 |
| 任务丢失 | 子任务被分配但从未完成 | 心跳检测 + 超时重新分配 |
| 信息不对称 | Agent 基于不完整信息决策 | 标准化状态同步协议 |
| 级联失败 | 一个 Agent 失败导致全部阻塞 | 依赖宽松化 + 降级路径 |

---

## 关键参考文献

- Wu et al. "AutoGen: Enabling Next-Gen LLM Applications via Multi-Agent Conversation" (Microsoft Research, 2023-2024)
- Hong et al. "MetaGPT: Meta Programming for Multi-Agent Collaborative Framework" (DeepWisdom, 2024)
- Anthropic. "Model Context Protocol (MCP)" (2024)
- Google. "Agent-to-Agent (A2A) Protocol" (2025)
- Liu et al. "AgentBench: Evaluating LLMs as Agents" (THUNLP, ICLR 2024)

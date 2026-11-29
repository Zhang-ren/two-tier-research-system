# Human-in-the-Loop Two-Tier Autonomous Research System (`meta-researcher`)

本系统把**战略层（Tier-2：人类在环文献调研与方案对齐）**与**战术层（Tier-1：美团 V3 `loop-research-agy` 严格执行与审计）**完整打通，核心原则是：**未经用户审阅与签字批准，绝不擅自启动代码构建与 GPU 实验。**

## 统一参数配置中心 (`system_config.json`)

所有需要用户确认和调整的参数均集中维护在 [system_config.json](./system_config.json)（可通过 `<workspace>/system_config.json` 按工作区覆盖，由 `config_loader.py` 统一加载）：
- **双模式并存 (`execution_backend_mode`)**：启动前必问用户二选一（也可在 `review_board.html` 顶部一键切换）：
  1. **`hybrid_dsh`（T=5 混合降本模式，默认）**：5 个非方向高频角色（`orthogonality-review`、`memory-logic-review`、`coder`、`reviewer`、`curator`）优先走本地 `dsh`（`deepseek-flash`），遇 JSON/Pydantic 校验失败或超时**自动无缝升级 `agy`**；全部长程规划与方向把控角色（`survey`、`revise`、`build`、`repair`、`planner`、`analyst`、`research-query`、`literature-screen`）**100% 硬锁定 `agy`**。
  2. **`pure_agy`（全链路纯 `agy` 模式）**：完全关闭 `dsh`，全链路走 `agy` 跨额度桶（`claude_bucket` ↔ `gemini_bucket`）自动容灾。
- **其余统一参数**：各阶段模型容灾链（`model_chains`）、额度桶冷却时长（`failover_policy`）、双卡并行/单卡串行调度（`scheduling`）、Tier-1 V3 默认预算与早停参数（`tier1_v3_defaults`）、工具路径（`paths`）。

## 完整五阶段工作流

```text
Stage A (survey)        ──▶ 硬件探测 + 文献调研 + 候选方向 + 动态甘特图 HTML 评审板 (零执行)
Stage B (review/revise) ──▶ 用户在 review_board.html 批注/勾选/改优先级/切后端模式 ──▶ 多轮 revise
Stage C (approve)       ──▶ 确认执行后端模式 (hybrid_dsh | pure_agy) 并签字 ──▶ approved_plan.json + system_config.json
Stage D (auto/execute)  ──▶ 硬审批门放行 ──▶ 双卡并行调度 + 跨桶容灾/混合路由执行
Stage E (audit)         ──▶ 冻结裁判 SHA256 + 预算守恒 + 零泄漏独立审计 ──▶ 结果回填评审板
```

## CLI 命令

```bash
PY=/home/data3/zr/code/rPPG_MER/research_proj/loop-research-agy/.venv/bin/python
META=/home/data3/zr/code/rPPG_MER/research_proj/meta-researcher/meta_research.py

# 查看当前统一配置
$PY $META show-config

# Stage A：文献调研 + 硬件探测 + 动态甘特图 HTML 评审板（不跑实验）
$PY $META survey goal_mmme_visual.json workspace_mmme

# Stage B：本地起服务打开交互式评审板 / 多轮修订
$PY $META serve-board workspace_mmme --port 8765
$PY $META revise goal_mmme_visual.json workspace_mmme --note "你的补充意见"

# Stage C：签字批准并锁定执行后端模式（hybrid_dsh 或 pure_agy）
$PY $META approve workspace_mmme --by user --mode hybrid_dsh

# Stage D：按批准方案执行（也支持 --mode 临时覆盖）
$PY $META auto goal_mmme_visual.json workspace_mmme --max-paradigms 4 --mode hybrid_dsh
```

# Human-in-the-Loop Two-Tier Autonomous Research System

一套面向真实科研场景的 **人类在环双层自主科研系统（Human-in-the-Loop Two-Tier Autonomous Research System）**，结合 **Tier-2 战略层（`meta-researcher`）** 与 **Tier-1 战术层（美团 V3 完整复现引擎 `loop-research-agy` / `loop-research-deepseek`）**，并在仓库内固化 **BMAD 角色分离（`AGENTS.md` + `SKILL.md`）** 与 **双模式统一配置中心（`system_config.json`）**。

---

## 核心架构与特性

```text
Stage A (survey)        ──▶ 自动探测本机 CPU/RAM/GPU + 文献调研 + 候选方向 + 动态甘特图 HTML 评审板（零执行）
Stage B (review/revise) ──▶ 用户在 review_board.html 勾选/改优先级/切并行与后端模式/写批注 ──▶ 多轮 revise
Stage C (approve)       ──▶ 确认执行后端模式 (hybrid_dsh | pure_agy) 并签字 ──▶ approved_plan.json + system_config.json
Stage D (build/auto)    ──▶ 硬件感知双卡并行调度 + 跨桶容灾 / T=5 dsh 混合降本 + Tier-1 V3 多分支 Pareto 迭代
Stage E (audit)         ──▶ 冻结裁判 SHA256 完整性校验 + 预算守恒审计 + 零泄漏复核 + 结果回填评审板
```

### 1. 统一参数配置中心 & 双模式并存 (`meta-researcher/system_config.json`)
所有用户可调参数（后端模式、模型容灾链、`dsh` 角色白名单与方向保护黑名单、双卡并行模式、V3 默认预算与路径）统一集中在 `meta-researcher/system_config.json`（由 `config_loader.py` 加载，支持单工作区 `<workspace>/system_config.json` 覆盖）：
- **`hybrid_dsh`（T=5 混合降本模式）**：
  - 将 5 个经压测 100% 通过的**纯执行/审计/提炼高频角色**（`orthogonality-review`、`memory-logic-review`、`coder`、`reviewer`、`curator`）优先路由给本地 `dsh`（`deepseek-flash`），遇到 JSON/Pydantic 校验失败或超时**自动无缝升级给 `agy`**；
  - 全部**长程规划与方向把控角色**（`survey`、`revise`、`build`、`repair`、`planner`、`analyst`、`research-query`、`literature-screen`）通过硬代码集合 `DSH_FORBIDDEN_DIRECTION_ROLES` **100% 锁定在 `agy`**。
- **`pure_agy`（全链路纯 `agy` 模式）**：完全关闭 `dsh`，全链路走 `agy` 跨额度桶（`claude_bucket` ↔ `gemini_bucket`）自动容灾。
- **启动前必问**：SOP 与 `AGENTS.md` 强制要求在启动实验前先请用户在 `review_board.html` 或对话中明确选择 `hybrid_dsh` 或 `pure_agy`。

### 2. Tier-2 战略层 (`meta-researcher/`)
- **交互式评审板 (`review_board.py`)**：单文件零 CDN 依赖 `review_board.html`，内置本机硬件画像、**执行后端双模式一键切换**、**CPU / GPU 多泳道实时动态甘特图**（随勾选/淘汰/优先级/双卡开关即时重算）、文献对比表、历史实证表与本地保存服务（`serve-board`）。
- **硬审批门 (`meta_research.py`)**：未签字生成 `approved_plan.json` 前强行拦截 `build` / `execute` / `auto`。
- **跨额度桶模型容灾 (`model_router.py`)**：按供应商额度桶（`claude_bucket` / `gemini_bucket`）解析重置时间整体冷却，触顶一步直切跨族备选模型。

### 3. Tier-1 战术层 (`loop-research-agy/` & `loop-research-deepseek/`)
- 完整复现 **美团 V3 自主科研引擎核心能力**：`CyclicGraph` 多分支图搜索 + 多目标 Pareto 前沿 + `merge` 融合、`coder` 预检自修复与 `coupled` 干预、自动方向证伪与全局去重、范式早停切换门、独立复验与跨项目共享经验库。
- `workers.py` 原生集成 **`dsh` 混合分流 + 硬方向保护 + 失败自动升级 `agy` + 跨额度桶容灾**。

### 4. BMAD 科研产品经理 & 独立监督员规范 (`sop-and-rules/`)
- `AGENTS.md`：常驻角色红线（含启动前模式确认与统一配置文件约束）。
- `.agents/skills/research-pm-supervisor/SKILL.md`：五阶段标准操作规程（SOP）。

---

## 目录结构

```text
.
├── meta-researcher/           # Tier-2 战略层：system_config.json + config_loader + survey/revise/approve/auto + 动态甘特图评审板 + 跨桶容灾
├── loop-research-agy/         # Tier-1 战术层：美团 V3 完整引擎（支持 hybrid_dsh 与 pure_agy 双模式）
├── loop-research-deepseek/    # Tier-1 战术层：DeepSeek API 独立后端移植版
├── sop-and-rules/             # AGENTS.md 与 research-pm-supervisor SKILL.md 模板
└── README.md
```

---

## 快速开始

```bash
# 1. 安装 Tier-1 引擎（建议使用 Python 3.12 虚拟环境）
cd loop-research-agy
python3 -m venv .venv
.venv/bin/pip install -e ".[dev]"

# 2. 运行全量自动化测试
.venv/bin/pytest -q tests/test_worker_contract.py tests/test_v3_enhancements.py
.venv/bin/python ../meta-researcher/test_workflow.py

# 3. 完整五阶段科研流程
PY=loop-research-agy/.venv/bin/python
META=meta-researcher/meta_research.py

$PY $META show-config
$PY $META survey meta-researcher/goal_mmme_visual.json ./workspace
$PY $META serve-board ./workspace --port 8765                  # 浏览器评审并选择 hybrid_dsh / pure_agy
$PY $META revise meta-researcher/goal_mmme_visual.json ./workspace
$PY $META approve ./workspace --by user --mode hybrid_dsh      # 签字解锁硬审批门并锁定后端模式
$PY $META auto meta-researcher/goal_mmme_visual.json ./workspace --max-paradigms 4
```

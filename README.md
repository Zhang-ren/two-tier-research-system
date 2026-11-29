# Human-in-the-Loop Two-Tier Autonomous Research System

一套面向真实科研场景的 **人类在环双层自主科研系统（Human-in-the-Loop Two-Tier Autonomous Research System）**，结合 **Tier-2 战略层（`meta-researcher`）** 与 **Tier-1 战术层（美团 V3 完整复现引擎 `loop-research-agy` / `loop-research-deepseek`）**，并在仓库内固化 **BMAD 角色分离（`AGENTS.md` + `SKILL.md`）**。

---

## 核心架构与特性

```text
Stage A (survey)        ──▶ 自动探测本机 CPU/RAM/GPU + 文献调研 + 候选方向 + 动态甘特图 HTML 评审板（零执行）
Stage B (review/revise) ──▶ 用户在 review_board.html 勾选/改优先级/切并行模式/写批注 ──▶ 多轮 revise 逐条回应
Stage C (approve)       ──▶ 用户显式签字批准 ──▶ 生成 SHA256 签名的 approved_plan.json（硬审批门解锁）
Stage D (build/auto)    ──▶ 硬件感知双卡并行调度 + 跨额度桶模型自动容灾 + Tier-1 V3 多分支 Pareto 自主迭代
Stage E (audit)         ──▶ 冻结裁判 SHA256 完整性校验 + 预算守恒审计 + 零泄漏复核 + 结果回填评审板
```

### 1. Tier-2 战略层 (`meta-researcher/`)
- **人类在环交互式评审板 (`review_board.py`)**：单文件零 CDN 依赖 `review_board.html`，内置本机硬件画像、**CPU / GPU 多泳道实时动态甘特图**（随用户勾选/淘汰/改优先级/切换双卡并行即时重算耗时）、文献对比表、历史实证表与批注导出/本地保存服务（`serve-board`）。
- **硬审批门 (`meta_research.py`)**：未生成签字 `approved_plan.json` 前，强行拦截 `build` / `execute` / `auto`，杜绝未经确认擅自消耗算力。
- **跨额度桶模型容灾 (`model_router.py`)**：支持按阶段分模型（调研/建库/高频迭代），按供应商额度桶（`claude_bucket` / `gemini_bucket`）解析重置时间并整体冷却，触顶一步直切跨族备选模型，避免同桶无效撞墙。
- **硬件感知多卡调度**：自动探测本机 GPU 数量，支持按波次通过 `CUDA_VISIBLE_DEVICES=0/1` 并行派发已批准方向。

### 2. Tier-1 战术层 (`loop-research-agy/` & `loop-research-deepseek/`)
- 完整复现 **美团 V3 自主科研引擎核心能力**：
  - `CyclicGraph` 多分支图搜索 + 多目标 **Pareto 前沿** + 优胜分支 **`merge` 融合**；
  - `coder` 预检自修复（语法/契约/`smoke_command`）与 `coupled` 多轴联合干预；
  - 自动方向证伪与回滚（`auto_apply_refutations`）+ 跨轮次全局去重拦截；
  - **范式早停切换门**（`paradigm_pivot_metric` / `floor` / `batches`）；
  - 独立复验（`independent_review`）与跨项目共享经验库（`shared_memory_dir`）；
  - 双后端支持：`agy` CLI（内置跨桶自动容灾 `LOOP_AGY_FALLBACK_MODELS` + `LOOP_AGY_HEALTH_FILE`）与 DeepSeek API（`loop-research-deepseek`）。

### 3. BMAD 科研产品经理 & 独立监督员规范 (`sop-and-rules/`)
- `AGENTS.md`：常驻角色红线（前台负责需求对齐、评审板迭代、审批把关与独立审计，严禁越门开跑或魔改实验业务代码）。
- `.agents/skills/research-pm-supervisor/SKILL.md`：五阶段标准操作规程（SOP）。

---

## 目录结构

```text
.
├── meta-researcher/           # Tier-2 战略层：survey / revise / approve / auto + 动态甘特图评审板 + 跨桶容灾
├── loop-research-agy/         # Tier-1 战术层：美团 V3 完整引擎（Antigravity agy CLI 后端）
├── loop-research-deepseek/    # Tier-1 战术层：DeepSeek API 后端移植版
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

# 2. 运行自动化测试
.venv/bin/pytest -q tests/test_worker_contract.py tests/test_v3_enhancements.py
.venv/bin/python ../meta-researcher/test_workflow.py

# 3. 完整五阶段科研流程
PY=loop-research-agy/.venv/bin/python
META=meta-researcher/meta_research.py

$PY $META survey meta-researcher/goal_mmme_visual.json ./workspace
$PY $META serve-board ./workspace --port 8765     # 浏览器打开评审板批注
$PY $META revise meta-researcher/goal_mmme_visual.json ./workspace
$PY $META approve ./workspace --by user            # 签字解锁硬审批门
$PY $META auto meta-researcher/goal_mmme_visual.json ./workspace --max-paradigms 3
```

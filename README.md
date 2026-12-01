# Human-in-the-Loop Two-Tier Autonomous Research System

一套**完全领域无关（Domain-Agnostic）**、面向真实定量科研场景的 **人类在环双层自主科研系统（Human-in-the-Loop Two-Tier Autonomous Research System）**，结合 **Tier-2 战略层（`meta-researcher`）** 与 **Tier-1 战术层（美团 V3 完整复现引擎 `loop-research-agy` / `loop-research-deepseek`）**，并在仓库内提供可即插即用的 **BMAD 角色分离模板（`sop-and-rules/`）** 与 **双模式统一配置中心（`system_config.json`）**。

> **开源许可**：本项目全部自研代码与文档采用 **CC BY-NC 4.0（知识共享署名-非商业性使用 4.0 国际许可协议）** 开源（见根目录 [LICENSE](./LICENSE)），**允许任何人自由用于学术研究、教学与个人非商业用途（需署名），未经授权禁止商业化使用**。内置的第三方依赖源码（`EvoScientist` / `EvoSkills`）保留其原有 Apache-2.0 协议（见各子目录 `THIRD_PARTY_NOTICES.md`）。

---

## 核心架构与特性

```text
Stage A (survey)        ──▶ 读取你的 goal.json + 自动探测 CPU/RAM/GPU + 实网 OpenAlex/EvoSkills 论文检索与防幻觉溯源 + 候选方向 + 动态甘特图 HTML 评审板（零执行）
Stage B (review/revise) ──▶ 用户在 review_board.html 勾选/改优先级/切并行与后端模式/写批注 ──▶ 多轮 revise
Stage C (approve)       ──▶ 实验首次确认执行后端 (pure_agy | hybrid_dsh | hybrid_codex | pure_codex) 并签字（后续默认沿用不再重复询问）──▶ approved_plan.json + system_config.json
Stage D (build/auto)    ──▶ 硬件感知多卡并行调度 + 跨桶容灾 / 可选 dsh 或 codex CLI 执行 + Tier-1 V3 多分支 Pareto 迭代
Stage E (audit)         ──▶ 可选冻结裁判校验 + 评测协议/零泄漏/多种子复核 + 结果自动回填评审板
```

### 1. 领域无关：适用于任意科研方向
- **不绑定任何特定任务或数据集**：仓库内提供通用目标模板 [meta-researcher/goal_template.json](./meta-researcher/goal_template.json)，无论你做 **CV、NLP、时序预测、表格 ML、强化学习、生物信息还是科学计算**，只需填写自己的目标、评价指标与评测协议即可启动。
- **可选冻结裁判**：支持在 `goal.json` 中挂载外部只读 `frozen_harness_dir` 与 `read_only_paths` 防篡改；留空则由 Tier-2 Builder 按你的 `evaluation_protocol` 自动生成独立评测脚本。
- **零本机路径硬编码**：`system_config.json` 中所有二进制与 Python 路径默认留空自动探测。

### 2. 统一参数配置中心 & 四模式执行后端 (`meta-researcher/system_config.json`)
- **一次选定、后续沿用**：仅在实验/课题最开始（`backend_mode_confirmed = false`）询问用户选择一次执行后端；确认后持久化至 `<workspace>/system_config.json`，后续所有波次与轮次直接沿用，不再重复打扰，除非用户主动要求切换。
- **`pure_agy`（默认，开箱即用）**：全链路 100% 使用 `agy`（自动启用跨额度桶 `claude_bucket` ↔ `gemini_bucket` 容灾），无需额外安装 `dsh` 或 `codex`。
- **`hybrid_dsh`（T=5 混合降本模式）**：将 5 个非方向高频角色（`orthogonality-review`、`memory-logic-review`、`coder`、`reviewer`、`curator`）优先路由给本地 `dsh`，遇 JSON/Pydantic 校验失败或超时**自动无缝升级 `agy`**；全部长程规划与方向把控角色通过 `DSH_FORBIDDEN_DIRECTION_ROLES` **100% 硬锁定 `agy`**。
- **`hybrid_codex`（T=5 混合 Codex 模式）**：将上述 5 个非方向高频角色优先路由给本地 **`codex` CLI**（`codex exec --output-schema`），失败或超时**自动无缝升级 `agy`**；规划与方向把控 100% 锁定 `agy`。
- **`pure_codex`（纯 Codex 执行模式）**：全部 Tier-1 执行角色优先走本地 `codex` CLI，失败自动回退 `agy`。

### 3. Tier-2 战略层 (`meta-researcher/`)
- **实网文献调研与防幻觉溯源 (`live_literature.py`)**：Stage A `survey` 自动复用 Tier-1 `LiteratureRadar`（OpenAlex + **免费 arXiv Atom 自动兜底** + `EvoSkills/fetch_paper.py`）实时拉取非撤稿真实论文（支持自定义 `literature_queries`、硬超时控制与 `--offline` 优雅降级）；代码级核对每篇论文是否命中真实检索池，命中才在 `review_board.html` 渲染**可点击原论文链接、真实引用数与 `✅ 实网已验证` 徽章**，未命中诚实标为 `🧠 模型先验` 并清除未验证链接。
  - **OpenAlex 免费额度说明（无需付费续费）**：OpenAlex 对匿名共享 IP（如校园网 NAT/代理节点）仅提供每日约 100 credits 限额，遇 429 限流时系统会**自动无缝切到免 Key 免费 arXiv 公开 API 兜底**；如需稳定高速使用 OpenAlex，可在 [openalex.org](https://openalex.org) 免费注册账号（无需绑卡，每日自动赠送 `$1.00 ≈ 100,000` 免费 credits）并在 `Settings → API key` 复制后配置 `export OPENALEX_API_KEY="你的免费Key"` 即可。
- **交互式评审板 (`review_board.py`)**：单文件零 CDN 依赖 `review_board.html`，内置本机硬件画像、执行后端四模式一键切换与锁定状态、**CPU / GPU 多泳道实时动态甘特图**、可点击溯源文献对比表、通用指标历史表与本地保存服务（`serve-board`）。
- **硬审批门 (`meta_research.py`)**：未签字生成 `approved_plan.json` 前强行拦截 `build` / `execute` / `auto`。
- **跨额度桶模型容灾 (`model_router.py`)**：按供应商额度桶整体冷却，触顶一步直切跨族备选模型，且本地超时不污染额度桶。

### 4. Tier-1 战术层 (`loop-research-agy/` & `loop-research-deepseek/`)
- 完整复现 **美团 V3 自主科研引擎核心能力**：`CyclicGraph` 多分支图搜索 + 多目标 Pareto 前沿 + `merge` 融合、`coder` 预检自修复与 `coupled` 干预、自动方向证伪与全局去重、范式早停切换门、独立复验与跨项目共享经验库。

### 5. BMAD 科研产品经理 & 独立监督员规范模板 (`sop-and-rules/`)
- `sop-and-rules/AGENTS.md` 与 `sop-and-rules/.agents/skills/research-pm-supervisor/SKILL.md` 为完全通用模板，可直接复制到你的课题仓库根目录使用。

---

## 目录结构

```text
.
├── LICENSE                    # CC BY-NC 4.0 许可证（学术/个人免费使用与修改，禁止未经授权商业化）
├── meta-researcher/           # Tier-2 战略层：goal_template.json + system_config.json + survey/revise/approve/auto + 动态甘特图评审板
├── loop-research-agy/         # Tier-1 战术层：美团 V3 完整引擎（支持 pure_agy 与 hybrid_dsh 双模式）
├── loop-research-deepseek/    # Tier-1 战术层：DeepSeek API 独立后端移植版
├── sop-and-rules/             # 领域无关的 AGENTS.md 与 research-pm-supervisor SKILL.md 模板
└── README.md
```

---

## 快速开始

```bash
# 1. 安装 Tier-1 引擎（建议使用 Python 3.12 虚拟环境）
cd loop-research-agy
python3 -m venv .venv
.venv/bin/pip install -e ".[dev]"
cd ..

# 2. 运行全量自动化测试
loop-research-agy/.venv/bin/pytest -q loop-research-agy/tests/test_worker_contract.py loop-research-agy/tests/test_v3_enhancements.py
loop-research-agy/.venv/bin/python meta-researcher/test_workflow.py

# 3. 编写你自己的科研课题目标（不会自动跑任何特定方向）
cp meta-researcher/goal_template.json my_goal.json
# 编辑 my_goal.json，填入你的研究问题、数据路径、主指标与评测协议

# 4. 启动五阶段人类在环科研流程
PY=loop-research-agy/.venv/bin/python
META=meta-researcher/meta_research.py

$PY $META show-config
$PY $META survey my_goal.json ./workspace_my_study
$PY $META serve-board ./workspace_my_study --port 8765             # 浏览器评审、批注并选择 pure_agy / hybrid_dsh
$PY $META revise my_goal.json ./workspace_my_study                 # 按需多轮修订
$PY $META approve ./workspace_my_study --by user --mode pure_agy   # 签字解锁硬审批门
$PY $META auto my_goal.json ./workspace_my_study --max-paradigms 4
```

---

## License

- 本项目全部原创代码与文档采用 **[CC BY-NC 4.0（Creative Commons Attribution-NonCommercial 4.0 International）](./LICENSE)** 许可协议：允许自由用于学术研究、学习、修改与署名再分发，**禁止未经授权的商业化使用**（如需商业授权请通过 GitHub 联系作者）。
- 随附的第三方代码片段（`src/loop_research/_vendor/evo` 与 `src/loop_research/_vendor/evoskills`）分别遵循其上游 Apache License 2.0 协议，详见 [loop-research-agy/THIRD_PARTY_NOTICES.md](./loop-research-agy/THIRD_PARTY_NOTICES.md) 与 [loop-research-deepseek/THIRD_PARTY_NOTICES.md](./loop-research-deepseek/THIRD_PARTY_NOTICES.md)。

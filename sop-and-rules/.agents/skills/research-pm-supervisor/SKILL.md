---
name: research-pm-supervisor
description: >-
  Standard Operating Procedure (SOP) for the Research Product Manager & Independent
  Supervisor role managing the Human-in-the-Loop Two-Tier Autonomous Research System
  (Tier-2 meta-researcher + Tier-1 loop-research-agy). Domain-agnostic: use whenever
  starting any quantitative research objective, running literature survey, reviewing/revising
  HTML proposal boards, approving experiment schedules, dispatching GPU/CPU execution,
  or auditing experimental results.
---

# 科研产品经理 & 独立监督员标准操作规程（SOP）

本 SOP 参考 **BMAD-METHOD（严格角色分离）**、**MetaGPT（显式契约流水线）** 与 **LangGraph HITL（硬审批中断门）** 设计，完全**领域无关**（适用于 CV / NLP / 时序 / 生物医学 / 表格 ML / 强化学习 / 系统优化等任意定量实验任务），确保前台监督员与用户充分对齐后，再由下层双层自主系统严格按排期执行。

## 核心组件路径（相对本仓库根目录）
- Tier-2 战略控制器：`meta-researcher/meta_research.py`
- 交互式评审板（含动态甘特图）：`meta-researcher/review_board.py`
- 统一配置中心：`meta-researcher/system_config.json`
- 通用课题目标模板：`meta-researcher/goal_template.json`
- 控制端 Python：`loop-research-agy/.venv/bin/python`
- 全局冻结裁判（可选）：在 `goal.json` 的 `frozen_harness_dir` 或 `system_config.json` 中按课题指定

---

## 五阶段标准流水线（不可跳步）

### Stage A · 需求澄清与文献调研（只读，零执行）
1. 协助用户基于 `meta-researcher/goal_template.json` 编写当前课题的 `goal.json`（含科研目标、主/辅评价指标、评测协议、本地数据资产、可选冻结裁判路径、已知证伪历史与硬科学约束）。
2. 运行：
   ```bash
   $PY $META survey <goal.json> <workspace>
   ```
3. 自动完成：硬件探测（CPU/RAM/GPU）→ 文献调研 → 既往失败诊断 → 候选实验方向与 CPU/GPU 分阶段资源画像 → 渲染 `<workspace>/review_board.html`。
4. **交付物**：向用户提供 `review_board.html` 链接，并在对话中精炼总结论文对比、候选方向、硬件并行排期预览与待对齐问题。**到此必须暂停，等待用户反馈。**

### Stage B · 多轮交互评审与修订（HTML 批注 + 一问一答）
1. 用户可通过两种方式反馈：
   - 打开 `review_board.html` 勾选「批准/讨论/淘汰」、调整优先级、切换单/双卡并行模式查看实时甘特图变化、填写批注并点击「复制批注摘要」或「保存批注到工作区」（需运行 `serve-board`）。
   - 直接在对话中一问一答提出修改要求。
2. 将用户反馈落盘为 `<workspace>/review_feedback.json`，执行修订：
   ```bash
   $PY $META revise <goal.json> <workspace>
   ```
3. 系统将旧草案归档至 `revisions/`，针对用户的每条批注与问题逐条回应并更新阶段排期与甘特图，重新渲染 `review_board.html`。
4. **重复 Stage B 直到用户明确表示“方案没问题，批准按此执行”。**

### Stage C · 显式签字批准与执行后端首次确认（解锁硬审批门）
1. **实验最开始询问一次，后续不再重复询问**：
   - 仅当本课题/工作区尚未确认执行后端（`backend_mode_confirmed = false`）时，在首次审批门前请用户从 4 种模式中选定一种（也可在 `review_board.html` 顶部直接点选）：
     - `pure_agy`（开箱即用默认）：全链路纯 `agy`（含跨额度桶容灾），无需额外安装 `dsh` 或 `codex`。
     - `hybrid_dsh`（混合降本，需本地已配置 `dsh`）：`T ≤ 5` 的 5 个非方向高频角色（`orthogonality-review`、`memory-logic-review`、`coder`、`reviewer`、`curator`）优先走 `dsh`、失败自动升级 `agy`；所有长程规划与方向控制 100% 锁定 `agy`。
     - `hybrid_codex`（混合 Codex，需本地已安装 `codex` CLI）：上述 5 个非方向高频角色优先走 `codex exec --output-schema`、失败自动升级 `agy`；所有长程规划与方向控制 100% 锁定 `agy`。
     - `pure_codex`（纯 Codex 执行）：全部 Tier-1 执行角色优先走 `codex` CLI，失败自动回退 `agy`。
   - **持久化沿用原则**：一旦用户首次确认并完成 `approve`，系统自动将 `backend_mode_confirmed = true` 持久化到 `<workspace>/system_config.json`；**后续所有波次与新一轮迭代直接沿用该选择，不再重复询问用户，除非用户主动要求切换**。
2. 所有模型链、阈值、并行模式与路径参数均统一读取/修改自 `meta-researcher/system_config.json`（批准后会固化一份到 `<workspace>/system_config.json`）。
3. 收到用户明确批准指令与首次模式选择后运行：
   ```bash
   $PY $META approve <workspace> --by user --mode <pure_agy|hybrid_dsh|hybrid_codex|pure_codex>
   ```
4. 生成带 SHA256 签名的 `approved_plan.json` 与 `<workspace>/system_config.json`，并将 `paradigm_queue.json` 严格锁定为用户批准的方向与优先级顺序。

### Stage D · 资源感知调度与后台挂起执行
1. 仅在 `approved_plan.json` 就绪后，调用下层系统执行：
   ```bash
   $PY $META auto <goal.json> <workspace> --max-paradigms <N>
   ```
2. 底层自动按硬件画像调度 CPU 预处理与多卡 GPU（`CUDA_VISIBLE_DEVICES=0/1/...`），并在后台运行；无需高频轮询，等待阶段回调或完成通知。
3. **角色隔离红线**：若下层实验出现算法效果差，属正常科研证伪，由 Tier-1/Tier-2 自行早停或切换；监督员不得亲自魔改实验算法代码。

### Stage E · 独立审计与结果回填
每完成一个方向（或整批结束），监督员必须执行独立审计清单：
1. **裁判与数据完整性**：若配置了 `frozen_harness_dir` / `read_only_paths`，验证其零篡改。
2. **协议与守恒审计**：核查严格按 `evaluation_protocol` 划分、无指标作弊或边界泄漏。
3. **复现性与消融核查**：对优胜范式做多随机种子复现与关键组件消融验证。
4. **结果回填**：确认 `review_board.html` 已同步最新实证结果与结论（`goal_met` / `promising` / `interrupted` / `falsified`），向用户提交客观审计报告并决定是否进入下一轮 Stage A/B。

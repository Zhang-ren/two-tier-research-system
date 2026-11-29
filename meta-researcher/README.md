# Human-in-the-Loop Two-Tier Autonomous Research System (`meta-researcher`)

本系统把**战略层（Tier-2：人类在环文献调研与方案对齐）**与**战术层（Tier-1：美团 V3 `loop-research-agy` 严格执行与审计）**完整打通，核心原则是：**未经用户审阅与签字批准，绝不擅自启动代码构建与 GPU 实验。**

## 完整四阶段工作流

```
Stage A (survey)       ──▶ 文献调研 + 既往失败诊断 + 候选方向 + 交互式 HTML 评审板 (零执行)
Stage B (review/revise)──▶ 用户在 review_board.html 中批注/勾选/改优先级/问答 ──▶ 多轮 revise 对齐
Stage C (approve)      ──▶ 用户明确签字批准 ──▶ 生成带 SHA256 签名的 approved_plan.json
Stage D (auto/execute) ──▶ 硬审批门校验通过 ──▶ Tier-2 自动构建仓库 + Tier-1 V3 跑实验 + 结果回填评审板
```

## CLI 命令

```bash
PY=/home/data3/zr/code/rPPG_MER/research_proj/loop-research-agy/.venv/bin/python
META=/home/data3/zr/code/rPPG_MER/research_proj/meta-researcher/meta_research.py

# 1. Stage A：文献调研 + 生成候选方向与交互式 HTML 评审板（不跑实验）
$PY $META survey goal_mmme_visual.json workspace_mmme

# 2. Stage B：本地起服务打开交互式 HTML 评审板（支持网页内直接点「保存批注到工作区」）
$PY $META serve-board workspace_mmme --port 8765

# 3. Stage B2：根据用户的 HTML 批注或对话意见修订方案并逐条回复（可多轮重复）
$PY $META revise goal_mmme_visual.json workspace_mmme --note "你的补充意见"

# 4. Stage C：用户确认无误后签字批准，解锁执行门
$PY $META approve workspace_mmme

# 5. Stage D：严格按用户批准的方向与优先级自动执行（未批准会被硬审批门直接拦截）
$PY $META auto goal_mmme_visual.json workspace_mmme --max-paradigms 3
```

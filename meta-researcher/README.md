# Human-in-the-Loop Two-Tier Autonomous Research System (`meta-researcher`)

本系统把**战略层（Tier-2：人类在环文献调研与方案对齐）**与**战术层（Tier-1：美团 V3 `loop-research-agy` 严格执行与审计）**完整打通，完全**领域无关**（适用于任意机器学习、计算机视觉、自然语言处理、生物医学、强化学习或科学计算课题）。核心原则是：**未经用户审阅与签字批准，绝不擅自启动代码构建与 GPU 实验。**

## 1. 自定义你的科研方向（零领域硬编码）

克隆本仓库后**不会**默认跑任何特定任务。只需复制通用模板并填入你自己的科研目标、数据路径与评价协议：

```bash
cp meta-researcher/goal_template.json my_goal.json
# 编辑 my_goal.json：填写 project_key、research_objective、target_metric、evaluation_protocol、dataset_and_assets 等
```

- `frozen_harness_dir`（可选）：如果你有一套冻结裁判目录（内含 `harness.py` 与可选 `splits.json`），填入路径即可在每步自动校验零篡改；若留空 `""`，Tier-2 Builder 会按你的 `evaluation_protocol` 为每个方向生成可复现的评测脚本。

## 2. 统一参数配置中心 (`system_config.json`)

所有用户可调参数集中在 [system_config.json](./system_config.json)（支持 `<workspace>/system_config.json` 按工作区覆盖，由 `config_loader.py` 统一加载，所有路径留空时自动检测）：
- **双模式并存 (`execution_backend_mode`)**：
  1. **`pure_agy`（开箱即用默认）**：全链路纯 `agy`（自动启用跨额度桶 `claude_bucket` ↔ `gemini_bucket` 容灾），完全无需安装 `dsh`。
  2. **`hybrid_dsh`（可选 T=5 混合降本模式）**：5 个非方向高频角色（`orthogonality-review`、`memory-logic-review`、`coder`、`reviewer`、`curator`）优先走本地 `dsh`，遇校验失败或超时**自动无缝升级 `agy`**；全部长程规划与方向把控角色（`survey`、`revise`、`build`、`repair`、`planner`、`analyst`、`research-query`、`literature-screen`）**100% 硬锁定 `agy`**。

## 3. CLI 五阶段命令

```bash
PY=loop-research-agy/.venv/bin/python
META=meta-researcher/meta_research.py

# 查看当前统一配置
$PY $META show-config

# Stage A：实网 OpenAlex（遇 429 自动回退免费 arXiv）文献调研 + 硬件探测 + 动态甘特图 HTML 评审板
# 可选：校园网/共享 IP 建议在 https://openalex.org 免费注册拿 Key（无需绑卡，每天送 100,000 credits）
# export OPENALEX_API_KEY="your_free_key"
$PY $META survey my_goal.json ./workspace_my_study

# Stage B：本地起服务打开交互式评审板 / 多轮修订
$PY $META serve-board ./workspace_my_study --port 8765
$PY $META revise my_goal.json ./workspace_my_study --note "你的补充意见"

# Stage C：签字批准并锁定执行后端模式（pure_agy 或 hybrid_dsh）
$PY $META approve ./workspace_my_study --by user --mode pure_agy

# Stage D：按批准方案执行（也支持 --mode 临时覆盖）
$PY $META auto my_goal.json ./workspace_my_study --max-paradigms 4
```

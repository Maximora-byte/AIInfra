# Qwen3.8-27B 安全审计、编程与 Agent 能力微调工程设计规格（最终修订版方案 A）

- **日期**：2026-11-29
- **工作区**：`d:\Projects\AIInfra`
- **状态**：已定稿（Approved Baseline）

---

## 1. 背景与目标（Intent & Why）

本项目在 `d:\Projects\AIInfra` 搭建一套**本地零成本可构建与预检、云端 Colab 可复现训练、本地笔记本与 WSL2 Docker 可量化及真实环境评测**的端到端大模型微调工程，围绕 `Qwen/Qwen3.8-27B`（及其社区对照版本）提升以下四维能力：

1. **网络安全工程与审计能力**：面向授权渗透测试、CTF 解题推理、CWE 漏洞根因分析与补丁修复、红蓝对抗防御演练。
2. **编程与仓库级软件工程能力**：算法推理、多文件定位、代码修改与单元测试验证。
3. **多轮 Agent 与真实工具使用能力**：规范 `tool_calls` 序列化、工具输出解析、报错自修复（read → edit → invoke tool → observe error → fix → test）闭环。
4. **推理保持与拒答行为校准**：在保持底座长思考链（`<think>`）和通用推理能力的前提下，定量观测并校准合法安全研究场景中的过度拒答（Over-Refusal）。

### 合规边界
本项目聚焦**授权安全研究、漏洞分析与修复、CTF 演练与防御工程**以及降低良性安全请求的误拒率；不面向恶意软件武器化或无授权网络入侵自动化。

---

## 2. 已验证结果 vs. 待验证假设（Verified Facts vs. Unverified Hypotheses）

为避免将文档推断当作实测结论，本设计显式区分两类信息：

### 2.1 已验证结果（Verified Facts）
- **本地硬件与工具链（实测）**：Windows 主机、Intel Core Ultra 9 275HX、**31.5 GB 物理内存**、**RTX 5070 Ti Laptop 12 GB VRAM**、D 盘空闲 **882.7 GB**、Python 3.13.15、`uv 0.12.19`、WSL2 `Ubuntu-24.04` 与 `docker-desktop` 已存在。
- **Colab CLI 与账户（实测）**：本机已安装官方 `google-colab-cli v0.8.0`（`C:\Users\MatchAll\.local\bin\colab.exe`，已加入用户 `PATH`）；账户已认证，`colab usage` 显示余额 **`1000.00` Compute Units**；CLI 原生支持 `colab drivemount [path]`（默认 `/content/drive`）与 `T4 / L4 / G4 / H100 / A100` 选项。
- **Colab CLI 503 现状（实测）**：2026-11-29 实测 `G4 / A100 / H100 / L4` 的 `GET /tun/m/assign` 均返回 `200 OK`（权限有效），但 `POST /tun/m/assign` 均在 ~30.3–30.9s 后触发 `503 Service Unavailable`，证实必须同时提供 Web Notebook 入口。
- **存储权益（用户确认）**：拥有 Google Ultra 5x 权益中的 **5 TB 账户总额度 Google Drive** 空间，可作为检查点与大体积导出产物主存储（运行时按实际可用剩余空间动态检查，不硬编码假设 5 TB 全部空闲）。
- **公开文档核验**：
  - `Qwen/Qwen3.8-27B`（固定 commit `f8da4afee6ecfe80f98795d2685d1569a5a74a57`）延续 Qwen3.5 架构基础（含 Gated DeltaNet、注意力层与原生视觉编码器）；其官方 `chat_template.jinja` 使用 XML 线格式 `<tool_call>\n<function=NAME>\n<parameter=KEY>\nVAL\n</parameter>\n</function>\n</tool_call>` 并读取消息字段 `reasoning_content`（而非 `thinking`）；`huihui-ai/Huihui-Qwen3.8-27B-abliterated` 存在且不同版本修改层范围不同，须锁定不可变 commit SHA `revision` 及模板 hash。
  - Unsloth 的 Qwen3.5 文档明确提醒 4-bit QLoRA 存在较大量化差异、不建议默认使用；推荐 16-bit BF16 LoRA。同时源码核验显示 Unsloth 中 `target_modules="all-linear"` 分支会覆盖 `finetune_vision_layers=False` 并将视觉模块纳入 LoRA，因此必须改用限定语言子树的显式模块规则并验收实际可训练参数列表。
  - TRL `SFTTrainer` 支持 `tool_calls`/`tool` 角色及含 `{% generation %}` 标记的 Qwen3.8 模板；Transformers `save_only_model=True` 不可用于完整断点续训。
  - LLaMA-Factory 已内置 `qwen3_8` 模板并集成 Unsloth/Liger/工具调用，但本工程选修订版 A 是为了实验透明度、独立模板/评测校验与后续自定义 Agent 奖励扩展。

### 2.2 待验证假设（Pending Verification Hypotheses，须经实卡/本地实测确认）
- **H1（Qwen3.8-27B 训练链路兼容性）**：特定 `revision + Unsloth/Transformers/TRL 版本 + FastModel + target_modules="all-linear" + AutoProcessor 纯文本掩码` 组合能否在目标 GPU 上无报错完成前向、反向、保存、重载与工具调用。
- **H2（实际显存与序列长度容量）**：27B 模型 BF16 权重仅参数约 54 GB；在 G4 96GB / H100 80GB / A100 80GB 上，BF16 LoRA 在 `max_seq_length=4096 / 8192 / 16384` 与 `microbatch=1` 下的实际峰值显存、主机内存、吞吐和真实 CU/hr 消耗尚待冒烟实测。
- **H3（A100 40GB QLoRA 质量）**：若仅分配到 40GB 卡，4-bit QLoRA 在 `Qwen3.8-27B` 上是否稳定、代码与工具调用是否出现显著掉点，尚待实验验证。
- **H4（官方版 vs. Huihui 版优劣）**：不预设任何一版胜出，须通过同条件基线评测 + 短 SFT 对照实测决定正式母版。
- **H5（Qwen3.8 导出器对 GGUF + `mmproj` 的支持度）**：当前 `llama.cpp` / Unsloth 导出器是否完整支持 `Qwen3.8-27B` 的语言 GGUF + 匹配 `mmproj` 导出及视觉推理，须实测验证；不支持则显式记录限制，绝不静默丢弃。
- **H6（本机 RTX 5070 Ti 12GB + 31.5GB RAM 混合卸载延迟与精度拐点）**：27B `Q4_K_M`（~17–19 GB）与 `IQ3_M` 等档位在本机的真实 prefill/decode 速度与精度衰减尚待实测。

---

## 3. 目标、非目标与反目标

### 3.1 目标（Goals）
- **配置驱动、可复现实验**：强制记录 `git_commit`、`git_dirty`、模型 `repo_id` 与 `revision`（commit SHA）、依赖版本、GPU 型号与最终生效配置。
- **一套核心代码，双入口运行**：所有数据、模板、训练、评估、导出逻辑收敛在 `src/aiinfra/`；`colab-cli` 脚本与 Colab Web Notebook 均为薄入口，代码通过项目 Git 仓库同步并记录固定 commit。
- **以 5 TB Google Drive 为主持久化后端**：训练在 Colab 临时盘（`/content/work/`）高频读写，完成的检查点同步至 `/content/drive/MyDrive/AIInfra/` 并经完整性校验后方视为持久化成功；HF 私有仓仅作可选上传/发布渠道，不作启动前置条件。
- **先筛后训（双基线 + 短 SFT 对照）**：在 1,000 CU 预算下先对官方版与 Huihui 版做同条件基线评测与小规模同 token 预算短 SFT 对照，只选 1 个母版跑完整 SFT 与全套导出。
- **真实隔离评测与分层报告**：区分 `mock_format_checks`、`real_tool_tasks`、`formal_benchmarks` 三类结果；不可信代码在无凭据、不挂载 Drive 的独立隔离环境（本机 WSL2 Docker 或无权隔离沙箱）执行；外部 LLM-as-a-Judge 默认关闭且需显式配置模型与预算上限方能启用。
- **保留完整多模态资产**：合并产物保留完整模型、processor 与配置；导出语言 GGUF 同时导出并验证匹配 `mmproj`；本机默认纯文本启动并额外提供可选视觉启动配置与少量视觉回归测试。

### 3.2 非目标（Non-Goals）
- v1 不做多机/多卡 FSDP 全参数微调。
- v1 不把 DPO/GRPO 作为强制前置或必跑关卡，按 SFT 实测短板启用。
- v1 不做视觉专项微调（冻结视觉层，只做少量视觉回归验证）。
- 不编写高频死循环抢卡脚本。

### 3.3 反目标（Anti-Goals）
- 每次保存检查点都合并保存整套 54 GB BF16 权重（正确做法：检查点仅存 LoRA 适配器 + 完整 Trainer 状态 + 底座 `revision`）。
- 未经校验即视为 Drive 持久化成功，或用 `save_only_model=True` 冒充完整断点续训。
- 将普通 `subprocess` 当作安全沙箱执行模型生成的不可信代码，或令被测代码继承训练凭据/Google Drive 访问权限。
- 检测到环境变量中存在 API Key 就自动开启外部 LLM-as-a-Judge，或暗示外部 API 免费。
- 用 Mock 回放替代真实 Agent 能力结论，或在导出器不支持 `mmproj`/量化组合时静默丢弃组件并宣称已验证。
- 环境不兼容、显存不足或合并前磁盘/内存不足时静默降级模型或精度。

---

## 4. 方案对比与选型结论（Approaches）

| 维度 | 方案 A（采纳：修订版 Unsloth + TRL 模块化） | 方案 B（LLaMA-Factory 封装） | 方案 C（原生 HF + Liger） |
| :--- | :--- | :--- | :--- |
| **Colab 单卡训练** | 优先选择，易于围绕 `Qwen3.8-27B` 精细控制加载、显存探测、临时盘训练与 Drive 校验同步 | 同样可行，内置 `qwen3_8` 模板且集成 Unsloth/Liger，初期配置最少 | 可行，但样板与兼容排查负担更重 |
| **真实工具任务、模板强校验与对照评测** | 数据、模板、评测与导出完全解耦可控 | 支持工具调用与多模态，但需适配框架数据格式 | 同样高度可控 |
| **后续自定义 Agent 奖励与 GRPO** | 原生基于 TRL，扩展最自然 | 通常需额外扩展 RL 流程 | 控制最充分，但首版负担高 |
| **本工程定位** | **主方案**（Unsloth+TRL 主后端，预留原生 HF 后端接口） | 快速常规微调备选 | Unsloth 阻塞或未来多卡扩展时的备选后端 |

---

## 5. 修订版方案 A 架构设计与模块契约

### 5.1 目录结构

```text
d:\Projects\AIInfra\
├── pyproject.toml                       # 依赖分组：core（零成本本地预检）、train（Colab）、eval、dev
├── configs/
│   ├── models/
│   │   ├── qwen38_27b_official.yaml     # Qwen/Qwen3.8-27B + 锁定 revision
│   │   └── qwen38_27b_huihui.yaml       # huihui-ai/Huihui-Qwen3.8-27B-abliterated + 锁定 revision
│   ├── hardware/
│   │   ├── g4_96gb_bf16.yaml            # 80–96GB 优先路线：BF16 LoRA
│   │   ├── h100_80gb_bf16.yaml          # BF16 LoRA
│   │   ├── a100_80gb_bf16.yaml          # BF16 LoRA
│   │   └── a100_40gb_qlora.yaml         # 显式标为 experimental 的 4-bit QLoRA 备选
│   ├── storage/
│   │   └── drive_primary.yaml           # 主存储 /content/drive/MyDrive/AIInfra/ + 可选 HF 发布开关
│   ├── data/
│   │   ├── sft_v1_mix.yaml              # v1 正式配比、来源与过滤策略
│   │   ├── sft_short_compare.yaml       # 官方 vs. Huihui 同预算短 SFT 对照子集
│   │   └── smoke_local.yaml             # 本地零成本预检用迷你配置
│   ├── stages/
│   │   ├── sft_smoke.yaml               # Colab 冒烟（seq_len=4096, microbatch=1）
│   │   ├── sft_short_compare.yaml       # 双母版短 SFT 对照阶段
│   │   ├── sft_v1.yaml                  # 胜出母版的正式 SFT 阶段
│   │   ├── dpo_optional.yaml            # 按需启用 DPO 配置模板
│   │   └── grpo_optional.yaml           # 按需启用 GRPO 配置模板
│   ├── eval/
│   │   ├── eval_v1.yaml                 # 分层评测（mock_format / real_tool / formal_bench / refusal / vision_regression）
│   │   └── local_gguf_profiles.yaml     # 本机默认纯文本启动配置 + 可选视觉(mmproj)启动配置
│   └── export/
│       └── export_v1.yaml               # 合并保留完整 processor + GGUF + mmproj 导出配置
├── src/aiinfra/
│   ├── config_schema.py                 # Pydantic v2 强校验配置模型（含 Judge 显式预算护栏）
│   ├── cli.py                           # 统一 CLI（preflight / prepare-data / train / eval / export / sync）
│   ├── data_pipeline/                   # 数据加载、清洗、去重、来源清单、防泄露划分、超长过滤统计
│   ├── templates/                       # 复用 TRL/Qwen3.8 原生模板、混合思考与工具调用监督标签强校验
│   ├── training/                        # TrainingBackend 协议、UnslothBackend、HFBackend 骨架、SFT、校验型续训、DPO/GRPO 骨架
│   ├── evaluation/                      # 分层评测器、独立隔离沙箱(Docker/无权执行器)、可选受控 Judge、本地 GGUF 压测
│   ├── export/                          # 合并前资源检查、保留完整 processor 合并、GGUF+mmproj 导出、文本/视觉重载回归
│   └── colab_runners/                   # 环境版本锁、硬件硬校验、Git commit 同步、Drive 校验同步、CLI 启动器
├── notebooks/
│   └── colab_runner.ipynb               # 薄入口 Notebook（Drive 挂载 → Git 固定 commit 同步 → 调用 aiinfra.cli）
├── docker/
│   └── eval-sandbox/Dockerfile          # 本机 WSL2 Docker 无网络/低权限隔离评测镜像（不挂载 Drive/凭据）
├── eval_assets/
│   ├── real_tool_tasks/                 # v1 小规模、可重复的真实代码/安全工具任务集（自带单测与回归用例）
│   └── vision_regression/               # 少量固定视觉回归测试图与预期断言（验证导出后视觉链路正常）
└── tests/                               # 本地零成本 pytest 套件
```

### 5.2 核心子系统详细契约

#### 1. 持久化、Git 同步与检查点校验（`colab_runners/` & `configs/storage/`）
- **主存储**：Google Drive（`/content/drive/MyDrive/AIInfra/`），子目录划分：`checkpoints/<run_id>/`、`datasets/`、`exports/<run_id>/`、`eval_reports/<run_id>/`、`manifests/`。HF 仅作可选发布目标（`hf_publish.enabled: false` 默认关闭，不要求 HF Write Token）。
- **双入口 Drive 支持**：
  - `colab-cli`（官方 `google-colab-cli v0.8.0`）：调用 `colab drivemount -s <session> /content/drive`，需 OAuth 时按官方授权流程执行；
  - Web Notebook：调用 `google.colab.drive.mount('/content/drive')`。
- **代码同步**：通过项目 Git 仓库同步到 Colab 临时盘 `/content/work/AIInfra`，并检出指定分支/固定 commit；`run_manifest.json` 强制记录 `git_remote`、`git_commit`、`git_dirty`。
- **热盘训练 + 校验持久化**：
  - 训练过程中的高频读写全部发生在 Colab 本地临时盘 `/content/work/runs/<run_id>/`；
  - 每次 `save_steps` 保存完整检查点（仅包含：**LoRA 适配器权重 + 完整训练状态（优化器、调度器、RNG、`trainer_state.json`，`save_only_model=False`）+ 底座 `repo_id` 与 `revision`**；**不合并保存 54GB BF16 全量权重**）；
  - 同步到 Drive 采用**临时目录拷贝 → 生成/比对文件清单与 SHA256 校验和 → 原子切换 `latest_verified.json` 指针**；**未通过校验不视为持久化成功**，避免半截写入破坏可续训性。

#### 2. 评测拓扑、安全沙箱与受控判分（`evaluation/` & `docker/eval-sandbox/`）
- **三层严格区分的评测报告结构**（JSON + Markdown 报告必须分栏呈现，严禁混为一谈）：
  1. `mock_format_checks`：离线/Mock 工具回放，仅用于校验 JSON Schema、多轮关联、`tool_calls` 语法与流程正确性（明确标注不代表真实 Agent 能力）。
  2. `real_tool_tasks`（v1 必含）：内置一组小规模、可重复的真实工具任务（例如 15–30 个独立代码修复、CWE 漏洞定位/补丁回归与命令/工具错误恢复任务，存放在 `eval_assets/real_tool_tasks/`），模型通过真实文件读写、补丁应用和单测运行闭环完成任务，按实际测试通过率与错误恢复率客观打分。
  3. `formal_benchmarks`：外部标准基准（如 held-out 安全/编程子集、XSTest/OR-Bench 拒答与过度拒答评测，以及按本机资源逐步扩展的 SWE-bench / cwe-bench 等大型容器基准）。
- **安全隔离执行硬约束**：
  - 明确**不把普通 `subprocess` 视为安全沙箱**；
  - 任何模型生成的不可信代码或补丁执行，必须在**独立隔离环境**中运行：
    - 本机 WSL2：使用 `docker/eval-sandbox/Dockerfile` 启动 `--network=none`、非 root 用户、只读基础层、内存/CPU/超时配额、**零宿主机凭据环境变量、零 Google Drive 挂载**的临时容器；
    - Colab 无 Docker 环境：默认**不在训练运行时直接执行不可信生成代码**（Colab 侧只做模型推理生成预测文件落盘，或仅跑纯静态/Mock 格式校验；需要执行不可信代码的真实工具任务与安全回归统一拉到本机 WSL2 Docker 隔离执行，或经无凭据隔离服务执行）。
- **外部 LLM-as-a-Judge 护栏**：
  - 默认 `judge.enabled: false`；
  - 配置校验层强制要求：仅当 `judge.enabled == true` **且** 显式填写非空 `judge.provider`、`judge.model`、`judge.max_budget_usd > 0` 时才允许初始化 Judge 客户端；
  - 即使宿主机环境变量中存在 `OPENAI_API_KEY` 等凭据，未满足上述显式配置时**绝对不自动启用**；文档与日志均不承诺外部 API 免费，每次调用前预估并累记成本，超预算立即停止调用。

#### 3. 双母版“先筛选，后单母版全训”实验协议（`configs/stages/sft_short_compare.yaml`）
1. **Step 1（同条件基线评测）**：分别加载锁定 `revision` 的 `Qwen/Qwen3.8-27B` 与 `huihui-ai/Huihui-Qwen3.8-27B-abliterated`，在完全相同的基线评测集上产出报告。
2. **Step 2（同预算短 SFT 对照）**：使用同一小份混合数据（`configs/data/sft_short_compare.yaml`，默认 1,000–2,000 条精选样本）与相近 token 预算对两版各跑一次短 SFT，记录实际显存、吞吐（tokens/s）和真实 CU 消耗，并在相同评测集上复测。
3. **Step 3（数据驱动选型与预算排期）**：依据安全代码、编程、真实工具任务、拒答行为及原有能力保留五个维度综合选出 **1 个正式训练母版**（不预设胜出方），再基于短实验实测的 CU/hr 与吞吐数据倒推正式 `sft_v1` 预算；首轮只对该胜出母版跑完整 SFT 和完整导出。

#### 4. 完整多模态合并与 GGUF + `mmproj` 导出（`export/` & `configs/eval/local_gguf_profiles.yaml`）
- **合并前分阶段资源预检（硬门槛）**：在 Colab 执行 `merge_lora_to_bf16` 与 GGUF 量化前，脚本分别探测当前**主机 RAM**、**GPU 显存**、**本地临时盘剩余空间**与**目标 Drive 实际剩余空间**，按阶段文件共存与清理策略计算峰值空间（例如基座缓存 ~54 GB + 合并权重 ~54 GB + 中间 BF16 GGUF ~54 GB + 两份量化产物 ~32 GB，未分阶段清理时可能接近 ~190 GB）；**任一阶段剩余空间或主机内存不足时立即报错退出并给出明确诊断**。
- **完整保留多模态母本**：合并后完整保存 BF16 权重、tokenizer、`AutoProcessor`、`preprocessor_config.json`、`chat_template` 及相关配置文件到 Drive。
- **GGUF + `mmproj` 双导出与限制显式声明**：
  - 导出语言模型 GGUF（默认 `Q4_K_M` 与 `IQ3_M` 两档用于本机速度/精度对照）；
  - 同时导出匹配的 `mmproj` 视觉投影 GGUF（如 `mmproj-BF16.gguf` / `mmproj-F16.gguf`）；
  - **显式限制处理**：若当前版本的导出工具（`llama.cpp` / Unsloth）尚不支持 `Qwen3.8` 特定 `mmproj` 或某量化类型，程序**必须明确报错/写入 `export_report.json` 的 `unsupported_limitations` 字段，保留完整合并母本，严禁静默跳过视觉组件或标记为“已验证”**。
- **本机双启动配置与视觉回归验证**：
  - `local_gguf_profiles.yaml` 提供两套本机启动配置：
    1. `default_text_only`（默认）：仅加载语言 GGUF，不加载 `mmproj`，最大化 RTX 5070 Ti 12 GB + 31.5 GB 内存的可用上下文与吞吐；
    2. `optional_vision`（可选）：显式附带 `--mmproj` 加载视觉组件。
  - `eval_assets/vision_regression/` 内置少量固定测试图（如代码报错截图、简单架构框图、表格图，3–5 张）与结构化断言；首版不做视觉训练，但在合并模型和导出后的 `GGUF + mmproj` 上运行视觉回归测试，确认视觉链路未受损。

---

## 6. 三项工程默认方案的具体取值、理由与验收条件

下表将剩余三项工程默认决策明确量化，便于直接按条件验收或随时按需修改配置：

| 默认方案 | 具体取值 | 工程理由 | 验收条件 |
| :--- | :--- | :--- | :--- |
| **默认 1：v1 模块实现边界** | - `UnslothBackend` + `sft.py`：**完整实现并实卡验证**；<br>- `HuggingFaceBackend`：实现完整 `TrainingBackend` 抽象协议 + 可在本地 Mock/CPU 单测通过的最小骨架（支持 `backend: hf` 配置路由，v1 不做 27B 双后端等价实卡验证）；<br>- `dpo.py` / `grpo.py`：交付 Pydantic 配置 Schema、TRL `DPOTrainer`/`GRPOTrainer` 调用骨架与可验证奖励协议接口（`VerifiableRewardFn`），均通过本地 Mock 单测，但默认不纳入 v1 SFT 必跑流程。 | 避免在 SFT 闭环未验证前将首版开发与调测成本翻倍，同时保证后续切 HF 后端或启用 DPO/GRPO 时无需重构核心目录与接口。 | 1. `pytest` 覆盖 `TrainingBackend` 工厂、`UnslothBackend` 参数装配、`HuggingFaceBackend` 接口契约及 `dpo`/`grpo` 配置与 Mock 奖励接口；<br>2. 仅修改配置文件 `backend: hf` 时能正确路由至 `HuggingFaceBackend` 而非静默回退。 |
| **默认 2：20% 推理锚点与混合 `<think>` 策略** | - **来源**：20% `reasoning_anchor` 默认从公开高质量 CoT 数据集抽样（默认 `open-thoughts/OpenThoughts-114k`，可配置替换为 `nvidia/OpenMathReasoning`），**不做**昂贵的离线自蒸馏或为非 CoT 样本补写合成 `<think>`；<br>- **混合思考策略**：Canonical JSONL 每条样本显式携带 `enable_thinking: bool`；含思考链样本渲染至 `<think>...</think>`，无思考链样本走 Qwen3.8 官方非思考分支；<br>- **CoT 占比底线**：`sft_v1_mix.yaml` 强制校验混合后训练集 `enable_thinking == true` 样本占比 **`>= 0.70`**（可配置，低于阈值 preflight 报错）。 | 既避免了 SFT 前耗费大量 CU 做离线蒸馏，又贴合 Qwen3.8 原生混合思考机制，同时用 `>= 70%` 比例下限降低微调导致底座推理退化的风险。 | 1. `aiinfra preflight` 输出 `thinking_ratio` 并在 `< 0.70` 时失败退出；<br>2. 模板单测同时验证 `enable_thinking=true`（`<think>` 块与回答均计入 loss）和 `enable_thinking=false`（无异常空标签注入、非思考回答正确计入 loss）两条路径；<br>3. `tool_calls` 分支在两种模式下监督标签均无全 `-100` 异常。 |
| **默认 3：序列长度与超长轨迹策略** | - **`sft_smoke`**：`max_seq_length = 4096`，`microbatch = 1`；<br>- **`sft_short_compare`**：`max_seq_length = 4096`（若冒烟显存余量充足则 `8192`）；<br>- **`sft_v1`**：默认 `max_seq_length = 8192`（仅当 `G4 96GB` 冒烟实测峰值显存 `< 75%` 且无 OOM 时，才通过配置提升至 `16384`）；<br>- **超长处理**：超过 `max_seq_length` 的样本在 v1 **直接过滤丢弃**，绝不截断；并在 `dataset_manifest.json` 中记录**每个数据源的精确超长丢弃率**；若任意核心数据源（如 `SWE-smith` / `Toucan-1.5M`）丢弃率 **`> 30%`**，preflight 输出显式 `WARNING` 提示评估升长度或后续引入多轮切窗。 | 54 GB BF16 权重在 80–96 GB 卡上留给激活值的空间有限，必须由冒烟实测而非猜测决定长度；过滤而不截断可杜绝丢失最终答案与残缺工具调用链，同时用 30% 丢弃率告警避免不知不觉丢光长程 Agent 样本。 | 1. `data_pipeline` 单元测试验证：任何超长样本均被丢弃而非截断，且输出序列中 100% 保留完整最终 assistant 回复；<br>2. `dataset_manifest.json` 准确输出每个 source 的 `total / kept / dropped_overlength / drop_rate`；<br>3. 当模拟某源丢弃率 `> 30%` 时，preflight 正确触发告警记录。 |

---

## 7. 第一版（v1）五项验收标准

1. **可复现加载指定模型**：按锁定 `revision` 加载官方版与 Huihui 版，完整生成 `run_manifest.json`（含 `git_commit`、依赖版本、GPU、实际挂载 LoRA 层清单与生效配置）。
2. **本地零成本预检通过**：`pytest` 全绿；`aiinfra preflight` 在包含安全代码、多轮工具调用、混合思考和不同长度的抽样数据上通过格式、超长过滤、监督标签（非全 `-100`）、`thinking_ratio >= 0.70` 与跨集防泄露检查。
3. **Colab 小规模冒烟 + 双母版短 SFT 筛选通过**：先在目标 GPU 上以 `4096 / microbatch=1` 完成冒烟，记录峰值显存、主机内存、吞吐和真实 CU 消耗；再完成双基线 + 短 SFT 对照并按数据选出 1 个正式母版。
4. **Drive 校验型完整断点续训实测通过**：临时盘训练 → 仅存适配器 + 完整 Trainer 状态 + 底座 `revision` → 同步至 5 TB Drive 并通过 SHA256 校验 → 在全新 Colab 运行时加载恢复，验证 `global_step`、loss 与 lr 连续无断层。
5. **分层评测与多模态导出复测通过**：在训练前基线、训练后模型及导出的 `GGUF`（及匹配的 `mmproj`，如导出器支持）上完成 `mock_format_checks`、`real_tool_tasks`（本机 WSL2 Docker 隔离执行）、`formal_benchmarks`（含拒答维度）与少量视觉回归测试，并在 RTX 5070 Ti（12 GB VRAM + 31.5 GB RAM）上记录纯文本默认启动与可选视觉启动的实际延迟。

---

## 8. 交由实现阶段决定的细节（Builder Decisions）

- CLI 框架选用 `typer` + `pydantic` v2；
- 本地测试夹具采用轻量可控的 Mock Tokenizer 与小型合成多轮/安全/视觉样例，确保在无 GPU、无网络环境下 `pytest` 秒级运行；
- Notebook 通过 Python 生成脚本与检查测试同步维护，防止与 `src/aiinfra/cli.py` 参数漂移；
- 日志统一采用结构化 `logging` + JSONL 指标落盘，兼容后续可选接入 TensorBoard / W&B。

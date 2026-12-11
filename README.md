# TransferRobot

TransferRobot 是一个面向“先导航、后操作”两阶段具身任务的工程，由导航模块、交接层与操作模块组成，并提供显式的交接契约、编排状态机、事件日志与指标汇总。

导航模块负责室外环境中的语言条件移动，操作模块负责到达后的语言条件操作，交接层定义两者之间的数据契约。操作模块包含 π0.5 + LoRA 的完整微调流程，编排层不修改各模块的算法实现。

## 一、组成

| 部分 | 主要输入 | 主要输出 | 职责 |
|---|---|---|---|
| 导航模块 | 街景全景、导航指令、地图与地标数据 | 动作序列、节点路径、TC/SPD/KPA/nDTW | 语言条件导航与到达判定 |
| 交接层 | 导航终点、朝向、导航指令 | 操作指令、观测图像、站点元数据 | 定义并校验两阶段接口 |
| 操作模块 | 多视角图像、语言指令 | 归一化动作块（action chunk） | 语言条件操作与动作生成 |

### 1.1 导航模块

导航模块以多角色协作方式完成室外视觉语言导航。规划角色把长指令分解为子任务，观察角色对全景观测进行语言描述并提取地标，执行角色在图上的离散动作中选择下一步，反思角色依据子任务完成情况修正计划。规划、执行与反思角色调用 `qwen3.5-omni-plus` 接口，观察角色使用本地 LLaVA-OV。模块输出动作序列与全景节点路径，并给出到达标记、最短路径距离、关键路径准确率与路径相似度。离散动作空间使导航误差主要表现为分支选择错误或提前停止。

### 1.2 交接层

交接层把导航终点、朝向、原始指令与观测转换为操作模块可消费的 `Handoff`。该结构显式记录来源回合、目标节点、操作指令与观测图像，避免两个阶段之间出现隐式假设。操作指令与导航指令分开维护：前者描述“做什么”，后者描述“去哪里”。交接层不进行坐标变换，因为街景节点与桌面工位之间没有先验的几何对应关系。

### 1.3 操作模块

操作模块采用 π0.5 风格的视觉—语言—动作策略。前缀由 PaliGemma 的 SigLIP 视觉塔与 Gemma 语言模型构成，编码多视角图像与操作指令；后缀为较窄的 Gemma 动作专家，接收离散化状态与含噪动作块，并与前缀进行带块因果掩码的联合注意力。动作头以流匹配预测速度场，十步欧拉积分产生长度为 50 的动作块。动作维度为 7，前三维为平移，接着三维为旋转，最后一维为夹爪。

前缀以 LoRA 适配，动作专家与动作投影参与训练。操作模块包含完整的模型实现与微调流程，实现分布在 `components/vla/vla_core` 与 `components/vla/deployment`，对应关系如下。

| 文件 | 职责 |
|---|---|
| `vla_core/policy.py` | 前缀编码、动作专家、块因果联合注意力、流匹配训练目标与十步采样 |
| `vla_core/corridor.py` | 稀疏轨迹锚点、参考轨迹插值与走廊惩罚 |
| `vla_core/lora.py` | LoRA 线性层注入、主干冻结、可训练参数收集、权重导出与合并 |
| `vla_core/train_lora.py` | 读取 JSONL 清单，执行 LoRA 微调，保存完整检查点与 LoRA 权重 |
| `vla_core/configs/pi05_lora.yaml` | PaliGemma 基座、动作专家、LoRA 与采样参数 |
| `deployment/model_server/server_policy.py` | 加载检查点，以 WebSocket 提供策略服务 |

微调流程分为六步。

1. 配置。`vla_core/configs/pi05_lora.yaml` 固定基座、动作专家、LoRA 与采样参数：基座为 `google/paligemma-3b-pt-224`；动作专家 18 层、隐藏维 1024、8 个注意力头、1 个键值头、头宽 256；LoRA 秩 16、缩放系数 16，作用于 `q_proj`、`k_proj`、`v_proj`、`o_proj`、`gate_proj`、`up_proj`、`down_proj`；动作维度 7，补齐到 32 维，动作时域 50，流匹配步数 10。

2. 数据。训练脚本读取 JSONL 清单，每条记录包含 `images`（相对清单目录的图像路径列表）、`instruction`（语言指令）、`actions`（归一化动作块）与可选 `state`（状态向量）。动作块按 `action_horizon` 截断，通道维补零到 32。

3. 建模。`Pi05Policy` 加载 PaliGemma，取 SigLIP 视觉塔、Gemma 语言模型与多模态投影作为前缀；按配置新建 Gemma 动作专家、状态投影、动作输入投影、动作输出投影与时间嵌入；向前缀与动作专家注入 LoRA，随后冻结主干，只保留 LoRA 因子、动作专家、状态投影与动作投影可训练。

4. 训练。图像保持宽高比缩放到 224 并填充为正方形，指令截断或填充到 48 个 token，状态按 256 档离散化为 token。每个批次采样 Beta(1.5, 1.0) 时间步，在动作与高斯噪声之间做线性插值，网络预测从噪声指向动作的速度场，损失为预测速度与真实速度的均方误差。在此基础上计算 K=3 的稀疏锚点损失与走廊损失，两者权重均为 0.5。

5. 保存。优化器为 AdamW，默认学习率 1e-4，逐轮遍历清单并反传；每轮结束后保存完整检查点（配置、归一化统计、状态字典）与单独的 LoRA 权重文件（配置、LoRA 因子）。

6. 部署。`deployment/model_server/server_policy.py` 从检查点恢复策略，可转为 bf16，启动 `WebsocketPolicyServer` 监听指定端口。编排层通过 `WebsocketClientPolicy` 发送图像、指令与采样步数；服务端复用前缀缓存，以十步欧拉积分生成动作块，返回 `normalized_actions`。编排层按 `max_steps` 截断；反归一化统计随检查点保存，可由 `Pi05Policy.unnormalize` 按 `q01`、`q99` 与 `mask` 处理动作。

训练入口如下。

```bash
cd components/vla
python -m vla_core.train_lora \
  --config vla_core/configs/pi05_lora.yaml \
  --manifest <manifest.jsonl> \
  --output checkpoints/pi05_lora.pt \
  --epochs 10 \
  --batch-size 2 \
  --learning-rate 1e-4 \
  --device cuda
```

训练完成后，按第五节命令加载检查点启动策略服务。上述流程覆盖配置、数据、建模、训练、保存与部署的完整链路。

微调数据使用 LIBERO-Plus 公开演示的训练划分，训练与测试按任务划分且不重叠。动作按每维 1% 与 99% 分位数归一化到 [-1, 1]。目标函数在流匹配之外加入 K=3 的稀疏锚点监督与走廊约束：锚点由动作块前三维修正累积和得到，走廊以预测锚点之间的线性插值为中心，对超出 0.05 容差管的位置施加平方惩罚。优化器为 AdamW，学习率 1e-4，批量 2，训练 10 轮。

测试使用 LIBERO-Plus 测试划分，每任务执行 50 个独立回合，成功由环境谓词判定。平均成功率由基线的 75.23% 提高到 83.21%，消融与误差分析见 `docs/experiments.md`。导航模块在 Touchdown 与 Map2Seq 的 unseen dev 划分上分别达到 33.25% 与 49.88% 的到达率，完整记录同见该文件。

## 二、设计原则

1. 模块零修改。阶段调用通过命令行、结果文件和 WebSocket 协议完成，不向模块写入适配代码。
2. 契约先行。导航结果到操作请求之间设置独立的 `Handoff` 数据结构，字段、单位与缺省行为在文档中固定。
3. 分层判定。导航到达、操作成功与端到端成功分别记录，避免把推理结果误当作环境成功。
4. 回放优先。导航阶段支持读取导航结果文件，使编排逻辑可以在无模型、无 API、无 GPU 的条件下验证。
5. 结论克制。仓库内不给出跨仿真或跨机器人的性能结论；所有数值均标注其来源与有效范围。

两阶段分解、动作块生成、交接函数与不进行联合训练的原因，见 `docs/method.md`。

## 三、目录结构

```text
TransferRobot/
├── README.md
├── requirements.txt
├── configs/
│   └── pipeline.yaml
├── docs/
│   ├── architecture.md
│   ├── method.md
│   ├── interface.md
│   ├── evaluation.md
│   ├── boundaries.md
│   ├── experiments.md
│   └── provenance.md
├── examples/
│   └── replay/
│       └── sample_nav_result.json
├── components/
│   ├── nav/
│   └── vla/
├── scripts/
│   ├── run_smoke.py
│   └── run_pipeline.py
├── tests/
│   └── test_pipeline.py
└── transferrobot/
    ├── __init__.py
    ├── config.py
    ├── factory.py
    ├── logging_utils.py
    ├── metrics.py
    ├── nav_adapter.py
    ├── orchestrator.py
    ├── schema.py
    └── vla_adapter.py
```

`components/nav` 与 `components/vla` 分别存放导航模块与操作模块的实现，路径由 `configs/pipeline.yaml` 中的 `paths.nav_root` 与 `paths.vla_root` 指定。

## 四、快速验证

离线冒烟测试不访问网络，不加载模型，不调用大模型接口。它使用合成的导航回放结果与脚本化的操作后端，仅验证控制流、交接字段、日志和指标计算是否正确。

```bash
cd D:\career\projects\TransferRobot
python -m unittest discover -s tests -v
python scripts/run_smoke.py
```

正常输出为一行 JSON，其中 `nav_arrived` 为 `true`，`status` 为 `manipulation_unverified`，`verified` 为 `false`，`end_to_end_success` 为 `null`。这表示流水线已正确完成导航与交接，但脚本化后端不提供可验证的操作成功判定。

结果写入 `runs/smoke/<时间戳>/`，包括：

| 文件 | 内容 |
|---|---|
| `events.jsonl` | 逐事件日志，包含导航结束、交接、操作结束与回合结束 |
| `episode.json` | 单回合完整记录，含动作与指标 |
| `summary.json` | 按当前回合汇总的指标 |

脚本化操作后端的成功值由代码固定产生，且 `verified` 恒为 `false`，汇总时不计入操作成功率与端到端成功率。因此该输出不能作为任何性能证据。

## 五、连接真实策略服务

第一步，在操作模块根目录启动策略服务。该步骤需要 GPU 与已训练检查点，具体路径以实际文件为准。

```bash
cd D:\career\projects\TransferRobot\components\vla
python deployment/model_server/server_policy.py \
  --ckpt_path <checkpoint_path> \
  --port 10093 \
  --use_bf16
```

第二步，在 TransferRobot 根目录运行流水线。以下命令使用真实的导航回放结果，并把操作阶段连接到上述服务：

```bash
cd D:\career\projects\TransferRobot
python scripts/run_pipeline.py \
  --nav-mode replay \
  --results-file components/nav/outputs/touchdown_unseen/qwen3.5-omni-plus/<results_file>.json \
  --idx 4754 \
  --manip-mode server
```

`<results_file>` 需替换为导航模块实际生成的结果文件名。策略服务只返回动作块，不包含仿真环境。因而在没有外部环境判定函数时，操作结果记为 `manipulation_unverified`，端到端成功率保持为空。若需要得到可用的操作成功率，应在 Python 中调用 `build_orchestrator(..., success_fn=...)`，由外部仿真器或真机环境根据执行后的状态返回布尔值。相关约定见 `docs/interface.md`。

## 六、实时导航

实时导航会调用导航模块的命令行入口，需要数据集、视觉模型、`qwen3.5-omni-plus` 的兼容接口密钥，以及可用的 GPU 资源。配置中将 `navigation.mode` 设为 `live`，并填写 `visual_model_path`、`map_dir`、`image_dir` 等路径。

```bash
set DASHSCOPE_API_KEY=<your_key>
python scripts/run_pipeline.py --nav-mode live --manip-mode server
```

实时模式输出的结果文件仍由导航模块生成，TransferRobot 只负责读取与解析。密钥不写入配置文件，默认从环境变量 `DASHSCOPE_API_KEY` 读取，变量名可通过 `navigation.api_key_env` 修改。接口地址默认为 `https://dashscope.aliyuncs.com/compatible-mode/v1`，可通过 `navigation.api_base` 或环境变量 `DASHSCOPE_BASE_URL` 覆盖。

## 七、指标

导航指标沿用导航模块的定义：TC 为到达目标的回合比例，SPD 为终点到目标的最短路径距离，KPA 为关键路径准确率，nDTW 为归一化动态时间规整相似度。操作阶段记录动作步数、动作块数量与成功状态。端到端成功定义为“导航到达且操作成功”，仅在两者都有确定判定时统计。

指标定义、统计口径与报告限制见 `docs/evaluation.md`，分阶段实验记录见 `docs/experiments.md`。回放导航结果反映导航模块在对应数据与配置下的表现，引用时应注明数据划分、实例数与模块版本；脚本化操作后端只用于验证控制流。

## 八、适用范围与限制

本工程覆盖两阶段策略实现、系统连接与评测口径，不解决跨场景的物理一致性。导航阶段输出的是街景图中的节点序列，操作阶段接收的是机械臂视角图像；两者默认不在同一坐标系、同一地点或同一时间。真实部署时，需由站点配置、相机标定与外部观测提供器建立对应关系。仓库不包含该部分硬件与标定工作，也不声称已经完成实机部署。

本工程包含操作模块的 π0.5 + LoRA 微调流程，从配置、数据、建模、训练、保存到策略服务部署，具体步骤见 1.3 节。真机控制、安全急停与碰撞检测不在本工程范围内；编排流程可在无 GPU 条件下通过回放与脚本后端验证。完整限制见 `docs/boundaries.md`。

## 九、模块版本记录

导航模块与操作模块的代码、权重与数据按目录组织，通过 `components/nav` 与 `components/vla` 访问。各模块可单独版本管理，编排层不修改其算法实现。为保证实验可复核，部署时应记录各模块的版本或提交号、检查点标识、关键配置与实际运行日期，记录格式见 `docs/provenance.md`。

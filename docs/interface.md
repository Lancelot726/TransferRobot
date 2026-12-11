# 接口说明

## 1. 配置

配置文件默认为 `configs/pipeline.yaml`。所有相对路径以工程根目录为基准，即配置文件所在目录的上一级。运行时可使用 `--config` 指定其他文件。

### 1.1 路径

| 键 | 类型 | 含义 |
|---|---|---|
| `paths.nav_root` | 字符串 | 导航模块根目录，默认为 `components/nav` |
| `paths.vla_root` | 字符串 | 操作模块根目录，默认为 `components/vla` |

### 1.2 导航

| 键 | 类型 | 含义 |
|---|---|---|
| `navigation.mode` | `replay` 或 `live` | 回放结果或实时运行模块 |
| `navigation.results_file` | 字符串 | 回放模式读取的 JSON 文件 |
| `navigation.output_dir` | 字符串 | 实时模式的结果输出目录 |
| `navigation.datasets_dir` | 字符串 | 实时模式的数据集根目录 |
| `navigation.dataset_name` | 字符串 | 数据集名称 |
| `navigation.scenario` | 字符串 | 场景划分，例如 `unseen` |
| `navigation.split` | 字符串 | 数据划分，例如 `dev` |
| `navigation.image` | 字符串 | 观测图像类型标识 |
| `navigation.model_name` | 字符串 | 接口模型名称，默认 `qwen3.5-omni-plus` |
| `navigation.visual_model_path` | 字符串 | 视觉模型目录 |
| `navigation.api_key_env` | 字符串 | 保存接口密钥的环境变量名，默认 `DASHSCOPE_API_KEY` |
| `navigation.api_base` | 字符串 | 兼容接口地址，默认 `https://dashscope.aliyuncs.com/compatible-mode/v1` |
| `navigation.api_key` | 字符串 | 可选的直接密钥，不推荐写入版本库 |
| `navigation.map_dir` | 字符串 | 地图目录，可为空 |
| `navigation.image_dir` | 字符串 | 全景图像目录，可为空 |
| `navigation.python` | 字符串 | 运行导航模块的解释器 |
| `navigation.num_instances` | 整数 | 本次运行的实例数，`-1` 表示全部 |
| `navigation.max_steps` | 整数 | 导航最大步数 |
| `navigation.seed` | 整数 | 随机种子 |
| `navigation.extra_args` | 列表 | 追加到导航命令行的参数 |

### 1.3 操作

| 键 | 类型 | 含义 |
|---|---|---|
| `manipulation.mode` | `mock` 或 `server` | 脚本后端或 WebSocket 策略服务 |
| `manipulation.host` | 字符串 | 策略服务地址 |
| `manipulation.port` | 整数 | 策略服务端口 |
| `manipulation.max_steps` | 整数 | 单次响应中保留的最大动作步数 |
| `manipulation.action_chunk` | 整数 | 脚本后端生成的动作块长度 |
| `manipulation.action_dim` | 整数 | 动作维度，默认 7 |
| `manipulation.use_ddim` | 布尔 | 是否在请求中启用 DDIM 采样 |
| `manipulation.num_ddim_steps` | 整数 | DDIM 步数 |

### 1.4 交接与流水线

| 键 | 类型 | 含义 |
|---|---|---|
| `handoff.manipulation_instruction_template` | 字符串 | 操作指令模板，使用 `{instruction}` 引用导航指令 |
| `handoff.observation_dir` | 字符串 | 可选观测图像目录，空字符串表示使用零值图像 |
| `handoff.observation_count` | 整数 | 零值图像数量 |
| `handoff.image_size` | 整数 | 零值图像边长 |
| `pipeline.strict_success` | 布尔 | 导航未到达时是否阻止操作阶段 |
| `pipeline.max_manip_retries` | 整数 | 操作失败后的重试次数 |
| `pipeline.output_dir` | 字符串 | 运行结果根目录 |

## 2. 数据结构

数据结构位于 `transferrobot/schema.py`，均为 dataclass，可直接转为字典。

### 2.1 `NavResult`

| 字段 | 类型 | 含义 |
|---|---|---|
| `idx` | 字符串 | 导航实例编号 |
| `instruction` | 字符串 | 导航指令 |
| `destination` | 字符串 | 目标节点，取自主路径末项 |
| `heading` | 浮点数或空 | 到达朝向 |
| `actions` | 字符串列表 | 导航动作序列 |
| `pano_path` | 字符串列表 | 智能体经过的全景节点序列 |
| `arrived` | 布尔 | 是否到达 |
| `tc` | 浮点数 | 逐回合到达标记，通常为 0 或 1 |
| `spd` | 浮点数 | 终点到目标的最短路径距离 |
| `kpa` | 浮点数 | 关键路径准确率，取值 0 至 1 |
| `ndtw` | 浮点数 | 归一化动态时间规整相似度，取值 0 至 1 |
| `source` | 字符串 | `replay` 或 `live` |
| `manipulation_hint` | 字符串 | 可选的站点级操作指令 |

### 2.2 `Handoff`

| 字段 | 类型 | 含义 |
|---|---|---|
| `episode_id` | 字符串 | 回合标识 |
| `nav_idx` | 字符串 | 导航实例编号 |
| `navigation_instruction` | 字符串 | 原始导航指令 |
| `manipulation_instruction` | 字符串 | 操作指令 |
| `destination` | 字符串 | 到达节点 |
| `heading` | 浮点数或空 | 到达朝向 |
| `images` | 列表 | 观测图像，通常为 `numpy.ndarray` 或图像列表 |
| `metadata` | 字典 | 导航编号、动作序列与路径 |

操作指令的优先级为：`Orchestrator.run(manipulation_instruction=...)`、`NavResult.manipulation_hint`、配置模板。模板中的 `{instruction}` 会替换为导航指令；若模板不含该占位符，则按原样使用。

### 2.3 `ManipulationResult`

| 字段 | 类型 | 含义 |
|---|---|---|
| `success` | 布尔或空 | 操作是否成功；空表示未判定 |
| `steps` | 整数 | 保留的动作步数 |
| `chunks` | 整数 | 动作块数量 |
| `actions` | 二维浮点列表 | 动作序列，形状为步数 × 维度 |
| `reason` | 字符串 | 未判定或失败的原因 |
| `verified` | 布尔 | 是否有外部环境判定 |
| `backend` | 字符串 | `mock` 或 `policy_server` |

### 2.4 `EpisodeResult`

| 字段 | 类型 | 含义 |
|---|---|---|
| `episode_id` | 字符串 | 回合标识 |
| `nav_idx` | 字符串 | 导航实例编号 |
| `nav` | `NavResult` | 导航结果 |
| `handoff` | `Handoff` 或空 | 交接内容；导航失败且严格模式下为空 |
| `manipulation` | `ManipulationResult` 或空 | 操作结果 |
| `end_to_end_success` | 布尔或空 | 端到端成功；未判定时为空 |
| `status` | 字符串 | 回合状态 |
| `reason` | 字符串 | 状态原因 |
| `started_at` | 字符串 | 起始时间，UTC |
| `ended_at` | 字符串 | 结束时间，UTC |

## 3. 导航结果映射

回放模式从结果文件的 `instances` 映射中读取实例。字段对应关系如下。

| 结果文件字段 | `NavResult` 字段 | 说明 |
|---|---|---|
| `navigation_text` | `instruction` | 导航指令 |
| `agent_actions` | `actions` | 动作序列 |
| `agent_states` | `heading` | 取末项第二分量 |
| `agent_pano_path` | `pano_path` | 智能体路径 |
| `gold_pano_path` | `destination` | 取末项 |
| `metrics.tc` | `arrived`、`tc` | 大于等于 1 视为到达 |
| `metrics.spd` | `spd` | 直接复制 |
| `metrics.kpa` | `kpa` | 直接复制 |
| `metrics.nDTW` 或 `metrics.ndtw` | `ndtw` | 兼容两种键名 |
| `manipulation_instruction` | `manipulation_hint` | 可选字段，缺失时为空 |

若实例不含 `metrics`，到达判定退化为比较 `agent_pano_path` 末项与 `gold_pano_path` 末项是否相同。实例编号优先取 `idx`，其次取 `id`。

## 4. 策略服务协议

操作适配器通过 WebSocket 发送请求，消息采用 msgpack 编码。请求体如下。

```python
{
    "examples": [
        {
            "image": images,
            "lang": manipulation_instruction,
        }
    ],
    "do_sample": False,
    "use_ddim": True,
    "num_ddim_steps": 10,
}
```

π0.5 后端使用 `num_ddim_steps` 作为流匹配欧拉积分步数；`do_sample` 与 `use_ddim` 保留用于兼容。响应中取 `data.normalized_actions`，其形状为 `[批大小, 动作块长度, 动作维度]`。适配器只取批内第一项，并按 `manipulation.max_steps` 截断。返回值为归一化动作，是否需要反归一化由策略服务端与检查点配置决定，本仓库不做额外变换。

服务端约定由操作模块提供。启动命令示例见 `README.md`。若缺少 `websockets` 或 `msgpack`，客户端在首次连接时抛出 `RuntimeError`，不会静默失败。

## 5. 成功判定回调

操作后端接受可选回调：

```python
def success_fn(handoff: Handoff, actions: list[list[float]]) -> bool:
    ...
```

回调在动作生成后调用，返回值写入 `ManipulationResult.success`，并将 `verified` 置为 `True`。典型实现由仿真器执行动作、读取任务状态并返回布尔值。未提供回调时，`success` 为 `None`，`verified` 为 `False`，编排器将回合状态记为 `manipulation_unverified`。

在 Python 中组装带判定的流水线：

```python
from transferrobot.config import load_config
from transferrobot.factory import build_orchestrator
from transferrobot.logging_utils import EventLogger

config = load_config("configs/pipeline.yaml")
with EventLogger("runs/custom/events.jsonl") as logger:
    orchestrator = build_orchestrator(
        config,
        idx="1",
        logger=logger,
        success_fn=lambda handoff, actions: my_environment.check(handoff, actions),
    )
    episode = orchestrator.run(idx="1")
```

## 6. 命令行

### 6.1 离线冒烟

```bash
python scripts/run_smoke.py [--config PATH] [--idx ID] [--results-file PATH] [--out DIR]
```

脚本强制使用回放导航与脚本化操作，输出状态、到达标记、操作成功值与验证标记。退出码为 0 表示已到达且流程完整推进；否则为 1。

### 6.2 通用流水线

```bash
python scripts/run_pipeline.py \
  [--config PATH] \
  [--idx ID] \
  [--instruction TEXT] \
  [--manipulation-instruction TEXT] \
  [--nav-mode replay|live] \
  [--manip-mode mock|server] \
  [--results-file PATH] \
  [--out DIR] \
  [--no-strict]
```

`--no-strict` 关闭“导航未到达即终止”的行为，仅用于诊断。即使执行了操作，回合状态仍为 `nav_failed`，端到端成功仍为 `false`。

## 7. 事件日志

`events.jsonl` 每行一个 JSON 对象，包含 `event`、`ts` 与事件字段。事件类型如下。

| 事件 | 主要字段 |
|---|---|
| `episode_start` | `episode_id`、`idx`、`instruction` |
| `nav_end` | `episode_id`、`nav` |
| `handoff` | `episode_id`、`handoff`，图像仅记录形状与类型 |
| `manipulation_end` | `episode_id`、`attempt`、`manipulation` |
| `episode_end` | `episode_id`、`result` |

示例：

```json
{"event":"nav_end","ts":"2026-01-01T00:00:00.000+00:00","episode_id":"1-0","nav":{"idx":"1","destination":"pano-d","arrived":true}}
```

`episode.json` 与 `summary.json` 由脚本写入。前者是单回合完整记录，后者是聚合指标。数组在写入日志前转换为形状与类型摘要，原始像素不进入日志。

## 8. 返回码与异常

| 情况 | 行为 |
|---|---|
| 回放文件缺失或结构错误 | 构造或解析阶段抛出 `ValueError` 或 `FileNotFoundError` |
| 导航实例编号不存在 | 抛出 `KeyError` |
| 实时导航缺少密钥 | 抛出 `RuntimeError`，提示环境变量名 |
| 实时导航子进程失败 | 抛出 `RuntimeError`，附带标准错误末尾 |
| 策略客户端依赖缺失 | 抛出 `RuntimeError`，提示安装依赖与检查路径 |
| 策略响应缺少动作字段 | 抛出 `RuntimeError`，附带响应内容 |
| 操作未提供成功回调 | 不抛出异常，状态记为 `manipulation_unverified` |

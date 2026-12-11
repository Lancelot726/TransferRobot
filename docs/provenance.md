# 版本与复现记录

## 1. 目的

本仓库保存编排层与各模块的组织接口。导航模块与操作模块为本工程的组成部分，其代码、权重与数据按模块组织。为保证实验可复核，每次正式运行应登记模块版本、检查点与关键配置，使结果能够对应到确定的软件状态。

## 2. 模块登记

建议在工程根目录维护 `manifest.json`，至少包含以下字段。

| 字段 | 类型 | 含义 |
|---|---|---|
| `role` | 字符串 | `navigation` 或 `manipulation` |
| `version` | 字符串 | 版本号或提交号 |
| `checkpoint` | 字符串 | 检查点标识或文件摘要 |
| `config` | 字符串 | 关键配置文件的路径或摘要 |
| `runtime` | 字符串 | 解释器、框架与关键依赖版本 |
| `registered_at` | 字符串 | 登记时间，UTC |

示例结构如下，尖括号内容需替换为实际值。

```json
{
  "components": [
    {
      "role": "navigation",
      "version": "<version_or_commit>",
      "checkpoint": "<model_identifier>",
      "config": "<config_path_or_digest>",
      "runtime": "<python_and_dependency_versions>",
      "registered_at": "<utc_timestamp>"
    },
    {
      "role": "manipulation",
      "version": "<version_or_commit>",
      "checkpoint": "<checkpoint_path_or_digest>",
      "config": "<config_path_or_digest>",
      "runtime": "<python_and_dependency_versions>",
      "registered_at": "<utc_timestamp>"
    }
  ]
}
```

## 3. 运行记录

每次正式运行在结果目录写入以下信息，可与 `events.jsonl` 一并归档。

| 字段 | 含义 |
|---|---|
| `run_id` | 运行目录名或自定义编号 |
| `started_at`、`ended_at` | 起止时间 |
| `navigation_mode` | `replay` 或 `live` |
| `navigation_results_file` | 回放文件路径；实时模式记录生成文件 |
| `navigation_idx` | 回合编号 |
| `manipulation_mode` | `mock` 或 `server` |
| `policy_host`、`policy_port` | 策略服务地址 |
| `success_fn` | 是否提供外部成功判定 |
| `git_commit` | 本仓库提交号 |
| `component_manifest` | 模块登记的摘要或摘要值 |

当前命令行脚本不会自动写入完整的运行清单。正式评测时，应在外部脚本中补齐上述字段，并把清单与结果目录放在同一位置。

## 4. 引用与归属

TransferRobot 由导航模块、交接层与操作模块组成。三部分共同完成从街景导航到桌面操作的连续任务，代码、文档与样例按模块组织。各部分的算法说明、实验记录与版本信息分别登记，引用时注明对应的模块与版本。导航实验的接口模型为 `qwen3.5-omni-plus`，操作实验的检查点为 `pi05_lora.pt`；数据划分、指标与消融表见 `docs/experiments.md`。

## 5. 变更管理

当模块版本、检查点或关键配置发生变化时，应更新 `manifest.json`，并在新的结果目录中重新登记。不得在旧结果目录上覆盖新版本运行，否则事件日志与版本记录将失去对应关系。

编排层自身升级时，应同时更新 `configs/pipeline.yaml` 中的 `project.version` 与本文档的登记要求。若接口字段发生变化，应在 `docs/interface.md` 中记录兼容性说明。

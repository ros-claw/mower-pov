# 来源、证据边界与基线核对

整理日期：2026-12-01。所有仓库读取锁定用户给出的提交 `02a4b213aeae26c679f632e76b34f5bd25df7111`，不是声称已遍历当前main后续所有修改。

| 编号 | 实际核对来源 | 在方案中的用途 |
|---|---|---|
| R1 | [README](https://github.com/ros-claw/mower-pov/blob/02a4b213aeae26c679f632e76b34f5bd25df7111/README.md) | 104秒发布入口、30例静态、6例CPU预检与既有结果 |
| R2 | [静态案例手册](https://github.com/ros-claw/mower-pov/blob/02a4b213aeae26c679f632e76b34f5bd25df7111/docs/cases/ADDING_CASES.md) | 已实现runner、恢复、独立判定、10/5/2mm复算与失败重放 |
| R3 | [动态制作说明](https://github.com/ros-claw/mower-pov/blob/02a4b213aeae26c679f632e76b34f5bd25df7111/docs/dynamic-production.md) | 当前真值动态后院、共享缓存、0/8ms快门、组合场景尚需扩展 |
| R4 | [公开静态v1 schema](https://github.com/ros-claw/mower-pov/blob/02a4b213aeae26c679f632e76b34f5bd25df7111/schemas/scenario-v1.schema.json) | v1字段边界、空actors/faults、模式限制 |
| R5 | [controller.py](https://github.com/ros-claw/mower-pov/blob/02a4b213aeae26c679f632e76b34f5bd25df7111/src/mower_pov/controller.py) | 刀盘包络、clear-confirm、未来演员数组读取、旧模式保留 |
| R6 | [运行时schema解析器](https://github.com/ros-claw/mower-pov/blob/02a4b213aeae26c679f632e76b34f5bd25df7111/src/mower_pov/cases/schema.py) | 包内schema加载、严格JSON、等距行、默认0.035m余量 |
| R7 | 用户上传 `mowing-coverage-implementation.zh-CN.md` | 机型、相机、割高、一期指标与证据边界；原件副本见reference目录 |
| R8 | [OpenAI：Iterating Development Workflows with Codex](https://developers.openai.com/cookbook/examples/codex/iterating-development-workflows-with-codex) | 以AGENTS、计划与任务入口组织可审查开发，不用于证明特定模型已完成本片 |
| R9 | [仓库AGENTS.md](https://github.com/ros-claw/mower-pov/blob/02a4b213aeae26c679f632e76b34f5bd25df7111/AGENTS.md) | 固定相机、状态持久性、实际审看/试听与发布授权边界 |
| R11 | [机器与相机基线配置](https://github.com/ros-claw/mower-pov/blob/02a4b213aeae26c679f632e76b34f5bd25df7111/configs/backyard.toml) | 再核对0.50×0.42m机身、0.14m中心刀盘、相机外参与运动上限 |
| R10 | [cases目录](https://github.com/ros-claw/mower-pov/tree/02a4b213aeae26c679f632e76b34f5bd25df7111/src/mower_pov/cases) | 已存在模块名称和扩展落点 |

## 本次做了什么

读取上述文档和相关源码，推导中心刀盘直墙边距与通道必要宽度，编写三份设计/实施文档、任务入口、机器可读设计副本和交接验证记录。

## 本次没有做什么

没有修改远端仓库，没有跑新的场景仿真，没有复跑现有30例或GPU渲染，没有实看/试听新片，没有创建新Release。没有以当前工具读取README的文本成功，替代用户已经完成的网页播放器验证。

## 新旧事实如何区分

“当前已实现”只引用R1–R6；一期报告数字按R7记录，不标成本次重测。8个重点场景、128秒分镜、0.60m动物保护试验参数、98%参考覆盖目标、40个新回归变体和T00–T13均为新设计。所有新结果字段保持空值或pending。

10.5cm墙边残留是给定机型与余量下的直墙几何推导；不意味着任意墙边都有完全相同残留，也不是厂商规格。0.49m通道宽度基线只处理横截面，不能代替入口、出口和转弯的可行性。

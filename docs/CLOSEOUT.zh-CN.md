# Mower POV 结题记录

2026-12-26 · [回到首页](../README.zh-CN.md) · [U10 复现步骤](morning-yard/README.zh-CN.md)

本次将开发分支上的完整任务、模拟观测、覆盖判定和影片制作流程合入主线。U10 对应源码 `8260ae44fa82de71b9abf5ef147129c7db2eaeda`。本次归档保留源码、场景、测试和代表性画面。历史工作站上的影片、缓存与中间帧已清理。公开下载的 104 秒影片属于一期。

## 按问题查找资料

| 想了解什么 | 入口 |
| --- | --- |
| 一期视频是哪份代码生成的 | [影片与版本清单](releases/v0.1.0-demo.md) · [五行规划、制作与检查](mowing-coverage-implementation.zh-CN.md) |
| 如何新增或复测困难场景 | [案例编写](cases/ADDING_CASES.md) · [静态对照](cases/static-v1-results.zh-CN.md) · [连续草坪](challenge-v1/continuous-lawn.zh-CN.md) |
| 动物和机体怎样重放 | [犬只资产](u09-dog-asset.zh-CN.md) · [U09 步态与影片](final-closeout/final-film.zh-CN.md) |
| 最终版的路径与覆盖如何计算 | [任务定义](../scenarios/suites/morning-yard.json) · [分区路径](../src/mower_pov/cases/tangent_sweep.py) · [轨迹复算](../scripts/compare_morning_yard.py) |
| 如何复用代码与资产 | [代码许可](../LICENSE) · [第三方归属](../THIRD_PARTY_NOTICES.md) |

## 最终版取舍

U10 的主要收益是减少原地转向与无效行程。下表来自[同一庭院的配对实验](morning-yard/README.zh-CN.md)，两次均使用直径 28 cm 的中心刀盘，固定目标面积 14.592 ㎡。

| 指标 | U09 | U10 |
| --- | ---: | ---: |
| 任务时长（含片尾） | 430.03 秒 | 349.23 秒 |
| 无有效切割行程 | 19.38 m | 12.50 m |
| 重割区域 | 1.8528 ㎡ | 1.7605 ㎡ |
| 目标覆盖率 | 80.18% | 80.56% |

外圈保留一次连续修边，内侧低收益整圈被省去。剩余 2.8360 ㎡ 中，1.7147 ㎡ 有几何不可达证明，1.1213 ㎡ 仍未确定。按该模型推算覆盖率上限约 88.25%，原定 90% 目标未达到。早期更宽刀盘和五行局部目标的结果不能直接比较。

## 结题复核

本次按 U10 复现步骤执行 `simulate` 和 `measure`，任务完成，判定通过。复算得到 349.23 秒、59.37 m、覆盖率 80.56%。[判定摘要](morning-yard/summary.json) 与 [分阶段行程](morning-yard/travel.json) 共用同一状态标识。摘要中的目录相对于重新生成的 numeric 目录。U09 数字沿用配对实验记录。

按 [U10 环境说明](morning-yard/README.zh-CN.md) 安装依赖后，从仓库根目录执行以下命令。本次 30 个静态案例通过配置校验，以下六个文件共 33 项测试通过。配置校验只检查输入合法性。

```sh
python -m mower_pov cases validate scenarios/suites/static-v1.json
python -m pytest -q tests/test_morning_film.py tests/test_morning_review.py \
  tests/test_morning_yard_map.py tests/test_compare_morning_yard.py \
  tests/test_grounded_gait.py tests/cases/test_schema.py
```

本次没有重新渲染、连续观看或试听全片。动物动作自然度仍需人工评审。玩具车观测来自合成 RGB-D，停车、停刀与充电均在运动学仿真中判定，不能据此推断实机安全性、识别率或跨庭院性能。

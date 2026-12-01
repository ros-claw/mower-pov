# Challenge v1 基线审计

本轮从 `02a4b213aeae26c679f632e76b34f5bd25df7111` 新建 `challenge-v1-edges` 工作树，原 `corner-cases-static` 工作树干净。远端 `demo/coverage-104s` 指向原渲染提交 `d6300c6ad5ef5f81d8604d671e41936585f48f84`。本轮只在本地工作树实施，方案包原始文件通过包内 SHA-256 校验。

| 基线验证 | 2026-12-01 本地复跑 |
| --- | --- |
| 配置校验 | 30 个静态 v1 场景有效 |
| CPU 预检 | 6/6 |
| `legacy-greedy` 全静态套件 | 30/30 |
| `legacy-joint` 全静态套件 | 30/30 |
| 全部既有测试，含 Blender 集成 | 184 通过 |

运行使用 Python 3.11.15 和依赖锁。本机 Blender 为 5.2.4 LTS，FFmpeg 含 H.264/AAC 编码，检测到四张本地 NVIDIA RTX A6000。原片缓存为 `8f29db798f5d374dcbe85f52c6ec3f1211e1b3e7bc75764abddd8424233690cd`，原片 SHA-256 为 `0152c06c0e192dae32e155ef707c0d2f8ae903979948bd6716d659d0957b3b8b`。旧数据身份来自[一期证据](../../evidence/v0.1/manifest.json)与原标签。本次重测日志和完整对照保存在工作树的 `runs/challenge-v1/baseline/`。上一次已知托管测试的历史逐位散列断言存在跨环境差异，本次结果对应本地依赖和设备。

## 现有接口与新入口

| 现有能力 | T00–T04 接入方式 |
| --- | --- |
| `cases.schema.read_json` 严格 JSON，包内 v1 schema | `load_spec` 按版本分派。v1 schema 沿用原包内源，v2 公共文件指向其包内源。 |
| `cases.runner` 密封证据、比较、断点恢复 | 现有 runner 新增 `edge-coverage` 策略分支，沿用请求、逐例工件和状态缓存。 |
| `motion.trajectory_from_path`、`cutting.compute_cut_state`、`events.build_events` | 复用已执行轨迹、草根首割、轮迹、刀盘实际状态与事件模型。 |
| `cases.geometry` 平面距离和保守扫掠 | 新版 `minimum_clearance` 接收位姿数组及有效刀盘状态，报告连续下界、时刻与对象。 |
| `rendering.driver`、`preview`、`audio` | 使用同一密封 episode 做固定相机重放，按绝对帧与 WAV 样点取窗。 |

v2 当前支持三种静态作业模板。名义目标和独立参考先于策略生成，参考只纳入已验证构造路线，留出未知区域。动态 schema 字段已保留，动态执行属于后续阶段。

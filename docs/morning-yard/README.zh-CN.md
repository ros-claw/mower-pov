# 晨光里的后院 · U10

![第 594 帧与第 10441 帧的渲染原图](yard.jpg)

这是一条 349.23 秒的原速仿真片。机位从充电桩侧面移动到车身，作业期间保持固定。进入最后的对接走廊后，镜头从车身移开，拍下低速入桩。充电确认 1.6 秒后升高，最后约 3 秒俯看庭院。画面保持同一条连续时间线。

## 从三个位置看作业

- **00:18**　小狗从侧面经过。对照右上角状态和草带，留意底盘停下与刀盘降速的先后次序。
- **01:04 和 03:02**　刺猬停留，机器让行，等待后退出受阻行。回访时沿原有割痕继续。用回放页点选缺口附近的草块，查它第一次变短的时刻。
- **04:03 到 05:49**　看最后一圈如何贴近斜边，沿南侧切线接回充电桩。全景中的留边、玩具车周围的草和未割区域都沿用作业记录。

## 同一场地，哪部分真正省了时间

U09 在东侧窄地块有多次短行和原地转向，回补、修花坛、沿外圈作业之间还有跨区连接。U10 在窄带沿长方向扫过去，把停刀穿越安排在已经处理的区域，回补路线用弧线接到花坛。外圈终点朝向桩口，减少入桩前的转向。

| 实测项 | U09 同机基线 | U10 |
| --- | ---: | ---: |
| 总时长（含等待和片尾） | 430.03 s | 349.23 s |
| 原地转向时间 | 59.89 s | 10.52 s |
| 总行程 | 65.44 m | 59.37 m |
| 无有效切割的行程 | 19.38 m | 12.50 m |
| 首次割到的目标面积 | 11.7001 ㎡ | 11.7560 ㎡ |
| 发生重复切割的面积 | 1.8528 ㎡ | 1.7605 ㎡ |
| 固定目标区覆盖率 | 80.18% | 80.56% |

比较器把策略名、用例 ID 和通过门槛以外的场景输入放进同一个摘要，另核对目标网格和切宽。提高 U10 的通过门槛到 80.5% 只影响验收。归档 U09 与新版代码重跑的 U09 有不同的状态标识，38 组数组、事件、动作记录和判定内容一致。计算时用真实轨迹的相邻点距离，使用区间左端的有效切割状态判定行程。重割面积统计经历两次及以上独立割草的网格，每个网格只计一次。

按最终首次割到的面积除以全程仿真时间，折算从 97.95 到 121.18 ㎡/小时。本次只对照这座不规则庭院。纵向通过的连接和花坛侧的转向依赖这套分区拓扑。其他院型仍需验证。

## 没割到的草在哪里

固定 1 cm 网格内有 145,920 个目标格。车身 50 × 42 cm，中心刀盘半径 14 cm，静态余量 3.5 cm。此场景要求有效切割时整车留在草坪内，平直边上即使贴到允许极限，刀盘仍距边线约 10.5 cm。总计 2.8360 ㎡ 未割，其中 1.7147 ㎡ 已有不可达证明，另有 1.1213 ㎡ 仍然未割、且尚无不可达证明。这给出整块目标覆盖率 88.25% 的上界。独立参考路径见证的区域只有 2.2484 ㎡，其覆盖比例不宜用作全院成绩。

主扫、回补、花坛和外圈的首次割到面积依次为 7.8763、0.5364、0.4453 和 2.8980 ㎡。刺猬导致的 0.5189 ㎡ 缺口后来割到 0.5166 ㎡，这部分已在上述数字中。未额外走完整内圈。把旧版内缩 42 cm 的轮廓投影到剩余草地，预计 57.3 秒只增加 0.0157 ㎡，另有 3.4802 ㎡ 与现有扫掠重合。该值只评估这条候选线，不包含到达该线的耗时。

## 工程入口

从仓库根目录运行。数值部分使用 Python 3.11 和仓库锁定依赖。制作需要 Blender 5.2.4、OptiX、FFmpeg、FFprobe 和系统 Noto CJK 字体。字体路径见 `scripts/morning_yard_map.py`。渲染过程会产生约 40 GB PNG，另给编码与检查留出空间。用新目录保留历史输出。

```sh
python3.11 -m venv .venv
.venv/bin/python -m pip install -r requirements-lock.txt
.venv/bin/python -m pip install --no-deps -e .
.venv/bin/python scripts/produce_morning.py --output runs/u10 --scratch runs/work --stage simulate
.venv/bin/python scripts/produce_morning.py --output runs/u10 --scratch runs/work --stage measure
.venv/bin/python scripts/produce_morning.py --output runs/u10 --scratch runs/work --stage baseline
.venv/bin/python scripts/produce_morning.py --output runs/u10 --scratch runs/work --stage compare
```

只需完整生产时可用下面一条命令。已有相同身份的阶段可以复用。示例用一张 GPU，在本次工作站上用 `--gpus 0,1,2,3,0,1,2,3,0,1,2,3` 分配 12 个进程。恢复时保留相同进程分配，`--dry-run` 可打印命令。

```sh
.venv/bin/python scripts/produce_morning.py --output runs/u10 --scratch runs/work --blender /path/to/blender --gpus 0
```

`--stage` 还可以单独指定 `map`、`render`、`encode` 或 `review`。回放页与 `film/`、`cover.jpg`、`U09-U10-comparison.png` 保持相对位置，用支持 H.264/AAC 的浏览器打开。60 秒版截取八个原速片段，画面标明原片起点，精确源帧范围见同名 JSON。

| 文件 | 用途 |
| --- | --- |
| `benchmarks/morning-yard/suite.json` | U09 原始 28 cm 配置 |
| `scenarios/suites/morning-yard.json` | U10 场景和通过门槛 |
| `src/mower_pov/cases/tangent_sweep.py` | 东侧窄带、缺口回补、花坛、外圈和入桩衔接 |
| `src/mower_pov/cases/yard_mission.py` | 将合成观测、受阻任务与执行轨迹接到求解器 |
| `scripts/compare_morning_yard.py` | 根据两次轨迹重新栅格化并核对判定器结果 |
| `src/mower_pov/rendering/blender_morning.py` | 房屋、植物和庭院细节 |
| `src/mower_pov/rendering/blender_product_camera.py` | 绝对时间机位与对接拉远 |
| `src/mower_pov/morning_sound.py` | 落脚、环境、启动和回桩提示音 |
| `scripts/morning_review.py` | 从首次切割时间生成可点击网格与选段 |
| `scripts/produce_morning.py` | 数值、对照、地图、渲染、编码和复查入口 |

小狗沿用 U09 修正后的骨架、蒙皮与足底接触模型，增加随颈骨运动的编织项圈与落脚声。草叶色差来自实际叶段和割后倒伏。运行时的玩具车静止在草坪，未预先标注。合成 RGB-D 在 9.20 秒给出首次观测，16.80 秒转入更新后的作业路线。这里的观测、动物响应、停转和充电都是模拟量。画面不能证明真实摄像头识别能力或实机安全性。

```sh
.venv/bin/python -m pytest -q
```

检查主片的逐帧对应关系见 `frame-sources.jsonl` 和 `render-ledgers/`，音画时间与哈希见 `film-manifest.json`。跨平台复现应比较状态、时间和几何，再检查画面差异。

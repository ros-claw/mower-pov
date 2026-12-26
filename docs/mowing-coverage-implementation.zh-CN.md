# Mower POV 多行割草成片实施文档

> 一期历史记录。原工作站的运行目录已清理，文中 runs 路径仅用于标识当时的产物。[公开影片与版本清单](releases/v0.1.0-demo.md)

本文对应 104 秒的覆盖效率优化版。割草机按五行往返作业，四次掉头让此前的短草带重新进入机载相机视野。软管、彩球和浇水壶占据作业区，底盘经过限速、绕行与回接后继续割下一段。同样的 104 秒内，五行目标区覆盖率从 **72.30% 提高到 85.68%**，离开后再次带刀经过的面积从 **1.0855 m² 降至 0.9021 m²**。

## 1. 成片与版本

| 项目 | 本地记录 |
| --- | --- |
| 主片 | 104.000 秒，1920×1080，30 fps，连续 3,120 帧，固定机载视角 |
| 封装 | MP4，H.264、BT.709、`yuv420p`，AAC 48 kHz 立体声，557,893,794 字节 |
| 渲染提交 | `d6300c6ad5ef5f81d8604d671e41936585f48f84` |
| 作业缓存 ID | `8f29db798f5d374dcbe85f52c6ec3f1211e1b3e7bc75764abddd8424233690cd` |
| 成片 SHA-256 | `0152c06c0e192dae32e155ef707c0d2f8ae903979948bd6716d659d0957b3b8b` |
| 成片之后的源码 | `3b744cb` 在候选评分前增加花坛与庭院边界筛选。默认场景复算后，数组、事件和选定路线均与成片一致。 |

本地缓存准备时记录的 Git HEAD 是 `ae7a9e7`。缓存内的源码 SHA-256 与成片渲染请求记录的源码 SHA-256 相同。定位实际渲染版本时，可同时核对渲染提交、源码指纹和缓存 ID。
主片（`../runs/coverage-optimized/feature/mower-pov-mowing-course.mp4`） · 成片清单（`../runs/coverage-optimized/feature/manifest.json`） · 缓存指针（`../runs/coverage-optimized/work-bundle.txt`） · 花坛回归记录（`../runs/coverage-optimized/comparison-interior/flowerbed-guard.json`）

## 2. 场景与数据流

生产配置 [mowing-course.toml](../configs/mowing-course.toml) 继承 [backyard.toml](../configs/backyard.toml) 的机器、场景、草高和相机参数，把时长设为 104 秒，将正式采样上限设为 28 spp。种子为 `20261120`。

| 对象 | 实施参数 |
| --- | --- |
| 庭院与作业区 | 庭院 12×10 m。五行名义作业线的 X 范围为 −1.65 至 1.42 m，Y 依次为 1.30、1.05、0.80、0.55、0.30 m。相邻行间距 25 cm。 |
| 底盘与刀盘 | 机身平面轮廓 50×42 cm，轮距 32 cm，中心刀盘有效直径 28 cm。 |
| 运动与相机 | 240 Hz 作业时钟。相机外参为车身前方 18 cm、向上 22 cm，水平视场 100°，下俯 12°。 |
| 草 | 原始高度 8–12 cm，目标割高 4.5 cm。实际首割网格 1 cm，另存每个草根首次被割到的时刻。 |
| 软管 | 由曲线段组成，规划占用采用半径 3.1 cm 的折线扫掠，可同时表达盘管和伸进作业区的引出段。 |
| 彩球和浇水壶 | 平面占用分别为以 `(-0.80, 0.92)` m 与 `(-0.34, -0.09)` m 为圆心的圆，半径分别为 11.5 cm 与 24 cm。 |

道具网格与碰撞查询共享米制布局。软管、壶身和球的模型使用程序化几何，Blender 集成测试检查它们贴地且位于各自的占用范围内。场景还使用程序化地形、草叶、庭院植物和矮栏。砖墙与露台混凝土使用 Poly Haven 的 Red Brick 和 Concrete Floor Worn 001 共六张 CC0 纹理。锁文件记录来源、材质比例和 SHA-256。代码采用 GPL-3.0-or-later。
[共享布局](../src/mower_pov/course_layout.py) · [Blender 道具](../src/mower_pov/rendering/blender_course.py) · [资产锁](../assets/catalog.lock.json) · [第三方许可](../THIRD_PARTY_NOTICES.md)

```mermaid
flowchart TD
    A["配置、种子、地形与占用几何"] --> B["候选绕行与五行覆盖规划"]
    B --> C["240 Hz 底盘、轮迹和刀盘时间线"]
    C --> D["草根与 1 cm 网格的首次切割时间"]
    D --> E["控制、轮迹与切割事件"]
    C --> F["可校验的作业缓存"]
    D --> F
    E --> F
    F --> G["固定机位与绝对时间草坪重放"]
    F --> H["覆盖、重访与净距评估"]
    F --> A1["生成程序音轨"]
    G --> I["Cycles 分段渲染"]
    A1 --> J["FFmpeg 编码与音画检查"]
    I --> J
```

## 3. 导航、避障和覆盖规划

### 3.1 生成并筛选可行绕行

先沿名义直线路径检查有朝向的底盘矩形，找到被障碍占用的区间。每条作业行生成横向偏移、提前或延后进入、不同回接位置的候选。平滑过渡沿行程连续变化，首尾仍接到原行的换行点。曲率给出角速度，速度曲线同时受最高线速度、线加速度、角速度、角加速度和近障限速约束。

道具净距以底盘矩形到圆形占用或软管折线的距离计算，再扣除对应代理半径。相邻姿态间额外扣除半步平移与车角转动的上界，得到整段扫掠的保守净距。远处候选先用包围盒下界筛除无关检查。配置设计余量为 3.5 cm，候选筛选额外预留 1 mm。最终 240 Hz 轨迹再检查道具、庭院边缘及其他场景约束。后续提交把边界和可配置花坛也加入了候选筛选，让与花坛冲突的高分候选提前退出。

四次换行采用半径 12.5 cm 的半圆弧。每次约 4.59 秒，受限角速度和角加速度控制。启程等待、四次掉头、刀盘停转及末尾停留都计入 104 秒预算。准备阶段会报告无可行候选或时间预算不足。
[候选、限速与换行实现](../src/mower_pov/course.py) · [连续净距实现](../src/mower_pov/course_layout.py) · [底盘与地形姿态](../src/mower_pov/motion.py)

### 3.2 联合选择五条作业行

首版逐行决定绕行，使用中心线距离估计重复。优化版先将合格路线的刀盘扫掠投影到 **2.5 cm 规划网格**。用位集的并集和交集计算新增面积与重叠，四条换行弧也参与组合。每行扫掠相同的候选保留耗时最短的一个。成片缓存记录五行分别有 825、213、685、326 和 900 个有效且扫掠互异的候选。

设 `A_unique` 为组合的总并集面积，`A_target` 为这个并集与名义目标区的交集面积，`A_extra` 为各扫掠面积之和减去并集面积，`A_interior_repeat` 为作业区内部的重访面积。面积均使用平方米，`T` 使用秒，`D` 使用米。

```text
score = 0.40 A_unique + 1.15 A_target
      − 0.20 A_extra − 1.05 A_interior_repeat
      − 0.004 T − 0.005 D
```

内部重访扣分避开两个行端各 0.4 倍机身长度的区域，减少对相连作业行与掉头的连续接触重复计罚。固定掉头的扫掠影响面积，固定时间开销提前从总预算扣除。束搜索至多保留 96 个前缀组合，并给后续行已无法覆盖的目标格增加优先级。最后对最高分的三个组合成对重试作业行，检查更好的联合选择。这个启发式搜索在固定行序、给定候选和时间预算内取解，成片验收使用下文的独立精细重放。
[覆盖评分、束搜索与成对改进](../src/mower_pov/course_coverage.py)

## 4. 草坪状态与镜头连续性

1. **从底盘计算刀盘位置。** 刀盘相对机身的安装点随位姿变换。切割模块处理相邻底盘样本之间的有效刀盘线段，用圆盘扫掠求格心和草根首次接触的时刻。刀盘有效状态由归一化转速决定，阈值为 0.28。启动与停转包络分别为 0.65 和 0.72 秒。
2. **按绝对时间重放草叶。** 每株草保留原始位置、稳定 ID、高度、宽度和外观。播放时间达到首次被刀盘覆盖的时刻后，草高取原始值与目标割高的较小者。未切到的时间记为正无穷。轮迹独立保存左右轮接触线段及绝对时间，影响压弯姿态。风随绝对时间驱动，草根的身份和外观随帧保持稳定。
3. **验证闲置段才允许关刀。** 程序从格心和草根的首次切割时间共同寻找可完全停转并提前重启的空档。它用新转速及机体振动重算刀盘轨迹，只在两份首次切割数组都逐元素相等时保留这次关刀。功能有独立测试。成片的 `blade_idle_intervals` 为空，途中降低重复作业主要来自选路。
4. **让相机随底盘运动。** 轮地接触决定机身的高度、俯仰和横滚，机载相机使用固定外参。更改相机安装点只改变取景。渲染单帧、顺序渲染和恢复缺帧都用绝对帧号查询同一时间线。

[切割实现](../src/mower_pov/cutting.py) · [相机外参](../src/mower_pov/camera.py) · [草叶重放](../src/mower_pov/rendering/blender_grass.py) · [风场](../src/mower_pov/rendering/blender_wind.py)

缓存目录含以下数据。清单记录规范化配置、源码、数组、事件、工具环境和资产的身份。读取时校验文件及数组并禁用 NPZ pickle。

| 文件 | 内容 |
| --- | --- |
| `config.json`、`manifest.json` | 完整配置、缓存 ID、文件 SHA-256、规划和版本记录 |
| `terrain.npz` | 标高、可割草掩码与网格坐标 |
| `trajectory.npz` | 绝对时间、底盘位姿、轮速和有效切割状态 |
| `grass_state.npz` | 稳定草根属性、格心与草根首次切割时刻、左右轮迹 |
| `story.npz`、`events.json` | 控制模式、关联障碍、连续净距、刀盘指令和转速、演员轨迹及事件 |

[缓存读写实现](../src/mower_pov/cache.py) · 首次切割时间图（`../runs/coverage-optimized/diagnostics/first-cut.png`） · 最终草高图（`../runs/coverage-optimized/diagnostics/final-height.png`）

## 5. 时间线、光照与声音

下表给出实际控制事件时间，四舍五入到 0.01 秒。`REPLAN` 表示从名义路线进入预计算绕行的接近段，`BYPASS` 与 `REJOIN` 分别表示通过和回接。控制占用来自仿真场景几何。

| 成片时间 | 机载画面与作业事件 |
| --- | --- |
| 0.00–0.75 s | 静止启动，刀盘升速后开始前进。 |
| 6.36–17.21 s | 第一行从软管引出段旁绕过，再回接作业行。 |
| 18.93–23.53 s | 第一次掉头。以前进方向重新构图，观察相邻行和第一趟短草。 |
| 30.59–45.78 s | 第二行绕彩球，随后回到作业行。 |
| 47.12–51.71 s | 第二次掉头。 |
| 51.71–61.03 s | 第三行从返程方向再次绕开彩球，随后回接。 |
| 65.75–70.35 s | 第三次掉头，第四行平行推进。 |
| 83.41–88.01 s | 第四次掉头，进入最后一行。 |
| 90.02–98.34 s | 最后一行绕浇水壶并回接。 |
| 102.60–104.00 s | 底盘驻停，103.32 秒附近刀盘停止，短草保留到结束。 |

院景使用多重散射天空和暖色斜阳。低机位、近景草叶、压弯、风和车身轻微随地形俯仰共同形成机载运动感。短草带的可读性来自换行后的机位和真实草高差。场景还配置了小狗和刺猬的背景动作，沿用独立的演员轨迹和资产。正式版使用 `house` 场景、`onboard` 机位、AgX 色彩管理、大景深和 0 ms 瞬时快门。
画面联系表（`../runs/coverage-optimized/feature/contact.jpg`） · 逐帧状态（`../runs/coverage-optimized/feature/state.jsonl`） · 作业事件（`../runs/coverage-optimized/feature/timeline-events.json`） · [场景实现](../src/mower_pov/rendering/blender_scene.py) · [犬只绑定与接触测量](dog-rig.zh-CN.md)

程序音轨由左右轮速、刀盘转速和新割草量驱动。切割事件以 100 ms 桶汇总实际缩短的草根并估计移除体积，已割区域再次通过时无需再产生相同负载。电机、刀盘、草叶和庭院环境声混成一份 48 kHz 立体声 WAV。每段按绝对音频样点从该 WAV 取片，视频与音轨使用同一起点。
[事件实现](../src/mower_pov/events.py) · [音频合成](../src/mower_pov/audio.py) · 源音轨（`../runs/coverage-optimized/feature/timeline.wav`）

## 6. 覆盖和运控验收

比较保持庭院、障碍、机身、速度约束、名义作业行和 104 秒时长一致。分母 4.2264 m² 来自五条名义直线的刀盘扫掠与原可割草掩码的交集，其中包含障碍净距要求下保留的草。精细指标基于 1 cm 网格和实际重放的刀盘状态。连续接触计作一次，离开后刀盘有效且再次扫到才算重访。累计额外扫掠会将同一格的第二次、第三次及后续有效到访分别计入。低收益行驶按约 14 cm 行程分桶，每桶新增首次切割面积至多为理论满幅的 10%。

| 同场景指标 | 上一版 | 成片版 |
| --- | ---: | ---: |
| 目标区首次割到 | 3.0555 m² | 3.6212 m² |
| 目标区覆盖率 | 72.30% | 85.68% |
| 所有首次割到的面积 | 3.2527 m² | 3.8184 m² |
| 其中目标区外首次割到 | 0.1972 m² | 0.1972 m² |
| 至少重访一次的面积 | 1.0855 m² | 0.9021 m² |
| 重访面积占首次割到总面积 | 33.37% | 23.63% |
| 累计额外扫掠面积 | 1.7788 m² | 1.2388 m² |
| 低收益行程 | 2.66 m | 1.40 m |
| 底盘总行程 | 17.7555 m | 17.8409 m |
| 底盘活动时间 | 101.18 s | 101.85 s |

覆盖率提高 **13.38 个百分点**，重访面积和低收益行程分别下降约 **16.90%** 与 **47.37%**。新增目标区面积主要来自后三行，其行内首次切割分别由 0.3591、0.3717、0.4449 m² 增至 0.5774、0.4968、0.6261 m²。总行程增加约 8.5 cm，效率改善体现为同一片长内割到更多目标草、重复扫掠更少。
覆盖与重访对照图（`../runs/coverage-optimized/comparison-interior/coverage-comparison.png`） · 指标明细（`../runs/coverage-optimized/comparison-interior/coverage-comparison.json`） · [对照脚本](../scripts/compare_coverage.py)

| 运控指标 | 成片实测或保守下界 | 设计约束 |
| --- | ---: | ---: |
| 底盘线速度峰值 | 0.300 m/s | ≤ 0.30 m/s |
| 底盘线加速度峰值 | 0.336 m/s² | ≤ 0.35 m/s² |
| 角速度峰值 | 0.800 rad/s | ≤ 0.80 rad/s |
| 角加速度峰值 | 1.200 rad/s² | ≤ 1.20 rad/s² |
| 软管最小连续净距下界 | 3.87 cm | ≥ 3.5 cm |
| 彩球最小连续净距下界 | 5.46 cm | ≥ 3.5 cm |
| 浇水壶最小连续净距下界 | 6.96 cm | ≥ 3.5 cm |

目标区余下 0.6052 m²。中心刀盘半径 14 cm，底盘内接圆半径 21 cm，加上 3.5 cm 安全余量后，距障碍占用边界不足 10.5 cm 的草不在该机器平面模型的安全可割范围内。基于这个必要条件，至少 0.2793 m² 名义目标不可达，安全覆盖面积上界约 3.9471 m²。其余缺口保留在对照图中。这组数字适用于本片的五行目标区、静态占用和给定底盘模型。
净距和运动数据（`../runs/coverage-optimized/comparison-interior/final-motion.json`） · 安全可达上界（`../runs/coverage-optimized/comparison-interior/safe-coverage-bound.json`）

## 7. 制作、恢复与复现

下列命令从仓库根目录执行。复刻成片源码时使用表中的渲染提交。使用后续源码时重新准备缓存并重新验收样片。已验证环境采用 Blender 5.2.4 LTS 构建 `cd5dc428cce1`、Python 3.11.15 和依赖锁。FFmpeg 需含 libx264、AAC、zscale、realtime 和 arealtime。长片播放检查使用 `ffplay`、`xvfb-run`、`Xvfb` 和 `xauth`。工具安装记录见 [复现说明](reproducibility.md)。

```bash
uv venv --python 3.11
uv pip install -r requirements-lock.txt
uv pip install --no-deps -e .

python=.venv/bin/python
blender="$PWD/.tools/blender-5.2.4-linux-x64/blender"
root="$PWD/runs/coverage-reproduction"
mkdir -p "$root"
"$python" -m mower_pov prepare --config configs/mowing-course.toml \
  --runs "$root/work" --diagnostics "$root/diagnostics" | tee "$root/prepare.log"
run="$(awk '/^Bundle: / { print substr($0, 9) }' "$root/prepare.log")"
reviews="$root/reviews"
```

已有本地成片缓存时，`run="$(cat runs/coverage-optimized/work-bundle.txt)"` 可直接定位。几何或轨迹改动后应从新缓存的 `events.json` 重新选样片。本片审查的三个区间使用左闭右开绝对帧号。可先在独立目录试跑三帧，再按成片区间进行预览。

```bash
MOWER_DEVICE=CPU scripts/render_dynamic_feature.sh course-review work-area \
  "$run" "$blender" "$root/smoke" 0:3 --preset smoke
scripts/render_dynamic_feature.sh course-review avoidance "$run" "$blender" "$reviews" 803:1073
scripts/render_dynamic_feature.sh course-review turning "$run" "$blender" "$reviews" 1382:1580
scripts/render_dynamic_feature.sh course-review work-area "$run" "$blender" "$reviews" 2134:2305
```

绕行样片 9 秒，验证彩球附近的走位和回接。换行样片 6.6 秒，验证第二次掉头与相机随动。作业区样片 5.7 秒，验证返程邻行的短草与继续推进。执行下列命令前，将三段实际观察分别写入对应的笔记变量。实看连续视频可用 `--visual-method playback`。试听完成后可传 `--audio-notes` 记录。正式渲染会校验三个验收记录、样片 SHA-256、缓存 ID 和当前渲染源码。

```bash
scripts/render_dynamic_feature.sh accept avoidance "$reviews" --visual-method contact-sheet \
  --visual-notes "$avoidance_visual_notes"
scripts/render_dynamic_feature.sh accept turning "$reviews" --visual-method contact-sheet \
  --visual-notes "$turning_visual_notes"
scripts/render_dynamic_feature.sh accept work-area "$reviews" --visual-method contact-sheet \
  --visual-notes "$work_area_visual_notes"
MOWER_GPU_INDICES=0,1,2,3 scripts/render_dynamic_feature.sh course \
  "$run" "$blender" "$root/feature" "$reviews"
```

成片使用 Cycles/OptiX、28 spp 上限和 OIDN 降噪。四个连续分段各渲染 780 张 PNG，起点帧分别为 0、780、1560、2340。成片清单记录单帧中位耗时 2.69 秒、第 95 百分位 2.77 秒，四路并行渲染阶段历时 2,286 秒。含中间帧的本地成片目录约占 11 GiB。输出目录由生产锁保护，恢复时以同一缓存、源码、Blender 构建、快门和 GPU 列表原样运行，脚本凭请求指纹及帧校验和补齐缺失或损坏帧。两台设备的像素可有差异，作业状态可以通过数组哈希核对。
[正式制作脚本](../scripts/render_dynamic_feature.py) · [渲染驱动](../src/mower_pov/rendering/driver.py) · 绕球样片（`../runs/coverage-optimized/reviews/avoidance/avoidance.mp4`） · 换行样片（`../runs/coverage-optimized/reviews/turning/turning.mp4`） · 作业区样片（`../runs/coverage-optimized/reviews/work-area/work-area.mp4`）

```bash
baseline="$(cat runs/mowing-course/work-bundle.txt)"
"$python" scripts/measure_course.py "$run" "$root/evidence"
"$python" scripts/compare_coverage.py "$baseline" "$run" "$root/comparison"
MOWER_BLENDER="$blender" "$python" -m pytest -q
video="$root/feature/mower-pov-mowing-course.mp4"
ffprobe -v error -show_streams -show_format "$video"
ffmpeg -v error -xerror -i "$video" -map 0:v:0 -map 0:a:0 -f null -
```

对比命令使用旧版的本地缓存指针。复现环境没有这份缓存时，可用独立检出中的旧版规划提交 `f577518` 与同名作业配置重新生成，再将其 `prepare` 输出路径赋给 `baseline`。完整制作命令与后台断点恢复说明见 动态制作手册（`dynamic-production.md#割草作业区成片`）。

## 8. 已执行的复核

| 验收项 | 留存结果 |
| --- | --- |
| 仿真测试 | 成片源码测试 130 项通过。花坛候选保护对应的测试 131 项通过。 |
| 花坛回归 | 默认缓存数组、事件和路线逐项相同。测试将花坛移到作业区附近，筛选后选出替代路线，布局冲突为空，最小道具净距下界 3.87 cm。 |
| 割草持久性 | 测试覆盖刀盘关闭、相机安装点变化、未来切割不提前生效、重访保持短草、缓存直接或乱序读取。 |
| 3,120 帧与分段 | 成片清单记录全部 PNG 校验通过。另留存第 780、1560、2340 帧附近的联系表及相邻帧像素变化，用于核查接缝。 |
| 媒体解码与播放 | 成片完成全量音视频解码。FFplay 在 Xvfb 软件窗口用虚拟音频设备原速播放，记录 0 丢帧，末尾时钟 103.97 秒，启动 250 ms 后的绝对音画时差中位数 21 ms。 |
| 音频对齐 | 源 WAV 与 AAC 解码 PCM 的最佳对齐偏移为 0 样点，归一化相关系数 0.99981，解码峰值 −5.09 dBFS。 |
| 人工审看 | 三段样片以抽帧联系表通过视觉复核。项目记录中的完整连续观感检查和人工试听仍待完成。 |

成片源码测试（`../runs/coverage-optimized/final-tests.txt`） · 花坛保护测试（`../runs/coverage-optimized/layout-tests.txt`） · 接缝联系表（`../runs/coverage-optimized/comparison-interior/render-shard-boundaries.jpg`） · 接缝数据（`../runs/coverage-optimized/comparison-interior/render-shard-boundaries.json`） · 播放审计（`../runs/coverage-optimized/feature/ffplay-audit.json`） · 音频对齐报告（`../runs/coverage-optimized/feature/audio-alignment.json`）

目前的规划输入是已知静态占用。本片的净距和效率由仿真、缓存重放及媒体检查得到。此前的 40 秒动态后院使用独立配置演示小狗横穿、刺猬等待和停车恢复，其结果见 [动态制作手册](dynamic-production.md)。104 秒方案沿用这条制作流程，验证重点是静态家庭障碍下的五行覆盖、换行可读性和前后草坪状态一致性。

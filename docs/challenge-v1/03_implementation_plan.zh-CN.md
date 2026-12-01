# Corner Case Challenge v1 Implementation Plan｜Codex/Astra 实施任务书

> **For agentic workers:** 使用可用的 `superpowers:executing-plans`，或在确有独立子代理能力时使用 `superpowers:subagent-driven-development`，逐任务实现与复核。下列步骤是待执行任务，所有复选框保持未完成。本文件本身不是测试通过记录。

**Goal:** 在不破坏 `ros-claw/mower-pov` 已发布104秒基线的前提下，新增8个重点困难场景、40个开发变体、因果动态响应，以及目标128秒的可追溯挑战片。

**Architecture:** 复用现有静态 `cases` runner、独立评估器、作业缓存、Blender/Cycles重放与音频。以新增v2场景契约表达多边形任务区、可通行铺装、当前观测和动态事件；策略、真值、裁判、剪辑分别持有必要信息，不互相泄露未来或填造结果。

**Tech Stack:** 仓库锁定Python/NumPy/jsonschema，现有Blender/Cycles与FFmpeg。以基线环境为起点，版本以本机检测及锁文件为准。不为了本方案重写渲染器或迁移Unreal。

**Spec:** [01_shotlist.zh-CN.md](01_shotlist.zh-CN.md) 与 [02_hero_cases.zh-CN.md](02_hero_cases.zh-CN.md)。

## Global Constraints

- 基线提交为 `02a4b213aeae26c679f632e76b34f5bd25df7111`；成片tag `demo/coverage-104s`不移动、不覆盖。若本地有新提交，先保存并比较，禁止直接reset覆盖工作。
- 机身0.50×0.42m，轮距0.32m，中心刀盘半径0.14m，静态余量0.035m；主片不暗改机型。
- v≤0.30m/s，|a|≤0.35m/s²，|ω|≤0.80rad/s，|α|≤1.20rad/s²；可选静态后退≤0.12m/s。
- 世界240Hz；新动态观测30Hz、控制60Hz。相机沿用前移0.18m、上移0.22m、HFOV100°、下俯12°。
- 不以相机位置代替刀盘位置；不在实际有效刀盘扫掠之外改变草高；不为通过隐藏动物/障碍。
- 动态主模式 `causal-current-truth` 不读取未来演员脚本。v1已知静态地图模式、旧动态真值lookahead模式保持可追溯。
- 主片128s/30fps/1080p为剪辑目标；不是完整覆盖任务的总时间要求。H08完整运行初始上限300s另存。
- 本轮所有安全距离与停稳阈值仅是模型测试参数，不是实机安全认证。
- 新字段采用v2契约，不能直接塞进仅支持空actors/faults的v1。运行时包内schema与公开schema必须来自同一来源。
- 公共发布、README替换、Release上传和付费算力均需要单独授权；本轮任务完成可先准备本地发布包。

## Review Focus

1. **角部伪可行：**两个端点都不碰，但中间机身外摆擦碰；T02/T04用连续扫掠变异测试捕捉。
2. **分母作弊：**将实际扫掠或策略失败区域排除后再报100%；T03/T09锁定目标与独立参考。
3. **未来泄漏：**直接读未来狗位置或为镜头放置预见性动作；T05/T06使用相同观测前缀测试。
4. **暂停不同步：**停车了但转角、草状态、刀盘或声音仍按旧轨迹前进；T06/T11验证共享实际时间线。
5. **剪辑误导：**多个场景或长任务摘录被冒充一镜到底/短时全覆盖；T10/T13验证run身份、时间跳转和字幕。

---

## 1. 已核对的现有模块与改动边界

| 现有入口 | 本轮处理 |
|---|---|
| `schemas/scenario-v1.schema.json` | 保持旧版不变；新schema版本独立，避免破坏静态30例 |
| `src/mower_pov/cases/schema.py` | 当前从包内schema读取；增加版本分派，继续严格JSON解析 |
| `cases/contracts.py`, `resolve.py`, `legacy.py` | 保留v1 dataclass与旧适配器；新增v2对象和清楚的转换 |
| `cases/geometry.py`, `evaluation.py`, `metrics.py` | 复用框架，增加多边形/角部和动态判定；保留独立计算路径 |
| `cases/runner.py`, `evidence.py`, `render_failure.py` | 扩展现有恢复、证据与重放，不另建一套竞争runner |
| `controller.py` | 保留旧模式；提取刀盘包络，新增无未来信息的可中断控制 |
| `actors/`、`course.py`、`course_coverage.py` | 复用演员和覆盖候选思路；边界规划及动态回接需新逻辑 |
| `cutting.py`, `cache.py`, `camera.py` | 保持真实轨迹→切割→相机关系；以新版本扩展数据，而非改旧缓存含义 |
| `rendering/`、`scripts/render_dynamic_feature.*` | 复用绝对时间、子快门、音画流程；新片窗口与EDL通过适配接入 |

目录存在性及上述行为基于R1–R6；没有逐行审阅所有当前文件。T00须读取实际接口，发生冲突时更新本计划的签名/路径映射，不能假装这里列出的新函数已经存在。

## 2. 建议新增文件职责

```text
src/mower_pov/cases/
  contracts_v2.py       # 场景、观测、动作、运行及证据的稳定类型
  schema_v2.py          # 严格解析、规范化、散列
  scenario-v2.schema.json
  regions.py           # 草区/可通行区/禁区，固定目标掩码
  boundary_geometry.py # 多边形及旋转矩形连续扫掠
  reachability.py       # 与被测策略分离的离散参考与见证
  coverage_v2.py        # 名义/参考覆盖、缺口与重复
  observation.py       # 当前观测、时间戳和可选故障注入
  dynamic.py           # 因果步进、实际动作记录、恢复
  edit_manifest.py     # 从episode到成片的可追溯窗口
src/mower_pov/policies/
  edge_coverage.py      # 边界、内外角、通路和补割候选
  task_execution.py    # 任务进度与可中断动作
  yield_controller.py  # 制动、等待、停刀、清空确认
src/mower_pov/actors/
  triggers.py          # 状态事件与演员运动分离
scripts/
  render_challenge.py
  assemble_challenge.py
scenarios/hero-video-v1/  # 待实现为scenario-v2，不放设计草案冒充可运行场景
scenarios/suites/hero-video-v1.json
scenarios/suites/hero-regression-v1.json
schemas/scenario-v2.schema.json  # 从包内规范源生成并测试一致性
tests/challenge/         # 具体路径以仓库测试习惯对齐
```

上表为建议新增文件，不意味着应该无条件创建所有目录。若仓库已经有同职责模块，扩展它并记录映射，避免重名、重复控制器和重复身份系统。

## 3. 新接口合同（提议，不是现有API）

统一在 `contracts_v2.py` 定义必要的冻结dataclass；不用每个任务各造一套同名对象。

| 类型 | 必要字段 |
|---|---|
| `HeroSpec` | `id, seed, mode, robot, regions, initial_pose, task, actors, observation, constraints, termination, expected` |
| `RegionSet` | 名义目标、草区、可通行区、实体/刀盘禁区、坐标变换及几何hash |
| `Observation` | `sample_time_s, delivered_time_s, robot_pose, robot_velocity, actor_estimates, freshness`；不含未来轨迹 |
| `ControlAction` | `v_target_mps, omega_target_radps, blade_command, valid_until_s` |
| `TaskProgress` | 当前段/弧长、未完成区域、转向状态、恢复点；与草cut-state分离但共同checkpoint |
| `HeroEpisode` | 240Hz时间、实际位姿、轮速、刀盘命令/转速、演员状态、观测/动作日志、事件、cut-state及身份 |
| `ReachabilityReference` | 参考mask、格长、角度步长、可行见证、已证明不可达/不确定区域、构建hash |
| `MetricReport` | 名义/参考面积与覆盖、残留连片、重访、净距、时间、计算耗时、失败原因 |
| `HeroVerdict` | 结果枚举、逐断言判定、首个失败时刻、依赖hash；数值与人工验收状态分开 |
| `ClipSpec` | case/run ID、源帧左闭右开区间、成片帧区间、speed、跳转标签、字幕/音轨身份 |

计划中的 `HeroSpec` 是领域对象，不直接作为策略观测。策略初始化只接收被允许的静态地图/机器约束/任务；演员真值脚本只保留在模拟器端。

---

## T00｜冻结基线与确定真实接口

**文件：**读取 `AGENTS.md`、README、案例/动态文档、schema与实际测试；新增 `docs/challenge-v1/baseline-audit.md`。

**输入：**当前工作区、基线提交、旧Release身份。\
**输出：**完整HEAD、dirty状态、基线回归结果、旧资产/缓存身份、真实模块映射、不可用工具清单。

- [ ] 执行 `git status --short` 与 `git rev-parse HEAD`；保存输出，检查是否包含用户未提交工作。
- [ ] 阅读适用 `AGENTS.md` 和R1–R6对应源码；确认包内schema与公开schema的实际差异。
- [ ] 按依赖锁准备环境；不得覆盖用户现有环境或为缺GPU伪装成功。
- [ ] 运行当前6例预检、30例全静态对照和相关单元测试；分别记录本次结果与README历史结果。
- [ ] 建立独立工作分支/隔离工作区；保留旧tag，提交审计文档。无权限或依赖阻塞时保留具体失败，不改写历史为通过。

现有命令，可先执行验证语法（本任务书未替你运行）：

```bash
.venv/bin/python -m mower_pov cases validate scenarios/suites/static-v1.json
.venv/bin/python -m mower_pov cases run scenarios/suites/static-smoke-v1.json \
  --policy legacy-joint --no-render --out runs/challenge-baseline-smoke
.venv/bin/python -m pytest -q
```

## T01｜v2场景契约，旧v1不破坏

**文件：**新增 `cases/contracts_v2.py`, `schema_v2.py`, 包内 `scenario-v2.schema.json`；修改 `cases/schema.py` 的版本分派；测试 `tests/challenge/test_schema_v2.py`。

**接口：**`load_hero_spec(path: Path) -> HeroSpec`；`normalize_hero_spec(spec: HeroSpec) -> bytes`。

- [ ] 写失败测试：重复字段、NaN/Infinity、自交多边形、未知单位、非法负半径、重复演员ID、无限时长、非法资产路径都拒绝；旧v1样例仍按原逻辑解析。
- [ ] 执行 `python -m pytest tests/challenge/test_schema_v2.py -q`，确认失败是缺功能而不是环境不通。
- [ ] 实现v2解析与类型；允许显式初始位姿、regions和事件；未知字段仍拒绝。固定单位m/s/rad和Z-up。
- [ ] 生成公开schema副本，测试其语义与包内源相同；相同规范化输入hash一致，修改边界类型hash改变。
- [ ] 全部相关测试通过后提交。设计包JSON不得绕过这个转换步骤直接宣称可运行。

## T02｜草区、铺装、实体边界与连续扫掠

**文件：**新增 `regions.py`, `boundary_geometry.py`；扩展已有几何评估；测试 `test_region_masks.py`, `test_swept_corners.py`。

**接口：**`resolve_regions(spec: HeroSpec) -> RegionSet`；`min_body_clearance(episode: HeroEpisode, regions: RegionSet) -> ClearanceResult`。`ClearanceResult`至少含下界、时刻、对象ID和误差/保守项。

- [ ] 写解析几何测试：直墙平行姿态中心y=0.245m时机身净距0.035m、刀盘边缘离墙0.105m；同位置改齐平铺装后可通行但不新增草。
- [ ] 写中间姿态碰撞测试：两端不碰、转角扫入障碍，必须失败；增加窄通道0.48m的必要条件拒绝测试。
- [ ] 实现多边形/线段距离与朝向连续上界；复用已有保守扫掠，但不只做采样格点碰撞。
- [ ] 用独立解析样例和高密度参考轨迹核对边界值；记录保守误差，不用放松0.035m余量消除失败。
- [ ] 测试通过后提交。输出H01–H03俯视布局与初步可行性图，不急渲染。

## T03｜固定分母、可达参考与残留指标

**文件：**新增 `reachability.py`, `coverage_v2.py`；测试 `test_target_identity.py`, `test_coverage_reference.py`。

**接口：**`build_reference(spec: HeroSpec, regions: RegionSet) -> ReachabilityReference`；`evaluate_coverage(spec, episode, reference) -> MetricReport`。

- [ ] 写测试：改变被测策略不能改变 `M_nominal` 或既有参考hash；目标中留一块未割草，不能通过重新归一化得到100%。
- [ ] 写测试：不可达证明与“没找到路”分开；参考mask之外的区域默认不确定，不自动标为不可达。
- [ ] 实现先于被测策略的离散SE(2)参考/构造性路径；固定格长和角度步长，连接必须能在运动约束下执行。首版可小区域计算，不把复杂全院精确可达作为上线前提。
- [ ] 实现名义、参考、残留连片、重复面积及10/5/2mm收敛报告；确保有效刀盘而非车中心生成覆盖。
- [ ] 通过测试并提交。阈值是设计目标，未达标就保留失败，不调整目标使之通过。

## T04｜贴边/直角/外角规划与前三个镜头样片

**文件：**新增 `policies/edge_coverage.py`，扩展轨迹构建；测试 `test_edge_pass.py`, `test_corner_patch.py`。

**接口：**`plan_edge_coverage(spec: HeroSpec, regions: RegionSet, reference: ReachabilityReference) -> TaskPlan`；`TaskPlan`含带类型的line/arc/pivot/reverse段及候选身份，不直接提供“已通过”判定。

- [ ] 写H01/H02可达边带和实体墙反例；写整车旋转扫掠、带符号轮速、后退停刀测试。
- [ ] 执行测试确认红灯；禁止先靠镜头遮住问题。
- [ ] 生成边界偏移、转弯连接、第二方向补割和受限后退候选；先硬筛合法性，再按新增有效切割和耗时选择。
- [ ] 运行独立判定，输出H01/H02/H03各三个关键帧与一段5–8秒低清连续样片，实际检查角部可读性。
- [ ] 提交代码及数值证据；人工观看/试听未做的项目标pending。**此处是首个制作关口：边角不成立就不铺开全片。**

## T05｜当前观测与未来信息隔离

**文件：**新增 `cases/observation.py`；保留/标明旧 `controller.py`；测试 `test_observation_causality.py`。

**接口：**`sample_observation(world: CurrentWorldState, history: ObservationHistory, sample_time_s: float) -> Observation`；策略接口 `step(obs: Observation, progress: TaskProgress) -> ControlAction`。

- [ ] 写“相同前缀、不同未来”的测试：狗在t=4s以后才分叉，之前观测相同且所有动作必须相同。
- [ ] 写测试：观测没有脚本终点、未来轨迹数组或整体world对象引用；随机源分离且固定seed。
- [ ] 实现30Hz采样、60Hz控制与240Hz积分；允许当前几何真值，但预测只从历史估计产生。
- [ ] 保留旧lookahead策略名用于旧片复现，新片显式用 `causal-current-truth`；加入观测陈旧/丢包的保守处理测试。
- [ ] 通过并提交。用同一已知简单轨迹对照行为差异，不把旧演示描述为错误的视觉系统。

## T06｜可中断任务、制动/停刀/等待/恢复与checkpoint

**文件：**新增 `policies/task_execution.py`, `yield_controller.py`, `cases/dynamic.py`；适配 `cache.py`；测试 `test_yield_states.py`, `test_resume_checkpoint.py`。

**接口：**`advance(world, action: ControlAction, dt_s: float) -> CurrentWorldState`；`run_episode(spec: HeroSpec, policy, checkpoint=None) -> HeroEpisode`；`save_checkpoint(path, state) -> None`。

- [ ] 写测试：转弯时动物出现，线速度与角速度都制动；安全状态优先于名义转弯；超时不能自动靠近动物。
- [ ] 写测试：关刀指令不立刻等于停稳；包络与归一化停稳阈值独立；降速期间合法扫到草允许变化，停转后不允许。
- [ ] 实现状态机：`MOW/BYPASS/TURN/REJOIN`任务状态与`BRAKE/WAIT/CLEAR_CONFIRM/RESUME`安全状态正交。清空确认1.0s、转子≤0.001保持0.25s为模拟默认。
- [ ] 在等待、转弯中、刚重启、二次干扰前保存并恢复；恢复后的轨迹/草状态在声明的数值容差内一致，事件不重复触发。
- [ ] 回归所有旧片缓存读取与旧30例，提交。新动作造成时间变化时重新生成cut-state与音轨，不沿用旧首割时间。

## T07｜演员事件与H06/H07变体

**文件：**新增 `actors/triggers.py`；适配现有演员资产/运动；新增H06/H07场景JSON；测试 `test_actor_events.py`。

**接口：**`update_actor_events(world, event_state, dt_s) -> tuple[ActorStates, EventState, list[Event]]`。事件由当前状态/区域门触发，不依赖最终影片帧。

- [ ] 写测试：动物持续存在；等待不让演员隐藏；checkpoint恢复不重复触发；缺观测不等于障碍消失。
- [ ] 写测试：H06越过保护区、H07持续停留、二次进入和转弯中干扰都有明确期望。
- [ ] 实现状态门和演员轨迹，复用合法资产；代理包络与可视身体/四肢关系做抽帧检查。
- [ ] 运行5+5变体；H06输出含恢复的连续预览，H07输出仍保持等待的连续预览。保护距离0.60m只是测试参数，全部记录。
- [ ] 提交。不能因为某个变体过近而修改演员使所有场景“好看”；应保留不可行/失败结果并说明初始条件。

## T08｜接入现有runner与40例回归

**文件：**修改 `cases/runner.py`, `evidence.py`, `cli.py` 的版本适配；新增8×5场景与两个suite；测试 `test_hero_suite.py`。

**接口：**复用 `cases validate/run/compare/render` 入口，以版本分派处理HeroSpec。返回结构兼容已有汇总，增加有版本的动态字段。

- [ ] 写测试：旧30例ID/哈希不变；新40例ID唯一；漏例、unsupported、崩溃不能算作PASS。
- [ ] 写测试：resume请求指纹变化拒绝混用；损坏输出保留现场；并行任务使用隔离随机源。
- [ ] 接入H04/H05、H01–H03与动态章节；v1 policy无法处理v2时返回明确UNSUPPORTED，不用失败惩罚误导基线比较。
- [ ] 跑全部40例及旧静态回归；保存逐例结果而不仅平均值。设计hero suite只选明确主变体，拒绝变体单独标识。
- [ ] 提交。下列新文件/CLI输入在此任务通过之前不可宣称已经可运行。

## T09｜H08组合与公平效率对照

**文件：**扩展edge planner与coverage候选选择；新增 `test_combined_recovery.py`, `test_paired_efficiency.py`。

**接口：**`compare_policies(spec, policy_a, policy_b, reference) -> ComparisonReport`；报告绑定同场景、模型、预算、目标和参考身份。

- [ ] 写测试：球第二次进入时机器重新响应；暂停后未割目标不丢失；换行和掉头也计入时间与重复。
- [ ] 写测试：策略A/B得到相同场景规则和计算预算；不能给某策略未来演员脚本；目标hash不因结果变化。
- [ ] 将边界、条带、静态绕行与动态安全状态串联，未完成区优先补割。分别实现同候选库的序贯与联合选择用于公平对照。
- [ ] 在完整300s上限内运行H08五变体，输出原始覆盖、参考覆盖、残留图、重复、净距与实际时长。≥98%仅是目标；不达标保存实际值。
- [ ] 提交。不要强行用旧等距行规划器对不支持的多边形任务作基线，然后宣称新策略大幅胜出。

## T10｜剪辑清单与可追溯字幕

**文件：**新增 `cases/edit_manifest.py`, `scripts/assemble_challenge.py`；测试 `test_edit_manifest.py`。

**接口：**`validate_edit(clips: list[ClipSpec], episode_manifests) -> EditValidation`；`assemble(clips, output_path) -> MediaManifest`。

- [ ] 写测试：128s×30fps=3840帧，无重叠/丢帧；源帧与目标帧在speed=1时长度一致。
- [ ] 写测试：H08不同窗口必须同episode；跳时必须有可读标签；H05切换变体必须有标签；不能把H01–H07面积累计给H08。
- [ ] 实现从真实事件选窗口，再落成有实际源帧的EDL。设计包中的 `source_window=null` 不得通过正式发布检查。
- [ ] 字幕从真实指标文件读取；缺指标就不渲染百分比，不能输出占位100%。音频按同一源时间裁取。
- [ ] 提交。输出干净主片与独立调试版；保留每章raw frame关系。

## T11｜统一视觉、快门与事件音轨

**文件：**适配现有 `rendering/`、`audio.py`、`scripts/render_dynamic_feature.*`；新增 `scripts/render_challenge.py`；测试 `test_hero_render_state.py`, `test_audio_windows.py`。

**接口：**`render_episode_window(episode, clip, render_settings) -> RenderManifest`；复用已有绝对帧与子时刻API，签名以T00审计为准。

- [ ] 写测试：相机刚性变换、不同渲染顺序同状态、镜头/灯光改变不改已知几何控制的episode；非零曝光正确采样子时刻。
- [ ] 检查现有逐叶截断与狗脚接触实现，不重复实现已修复内容。必要修订先用近景参考和接触测量验证。
- [ ] 比较0ms与8ms/3子样本：草闪烁、快速动物、转弯和停刀边界；在线性空间积分，音轨保持统一时间。
- [ ] 用草密集、阴影、动物三类代表窗口实际测GPU/内存/帧耗时，再选正式spp。不能把旧片28spp耗时当作本片保证。
- [ ] 输出所有章节540p连续预览、关键帧及原速检查记录后提交。未试听明确pending，不用频谱图代替。

## T12｜独立验收、故意错误与回归防护

**文件：**扩展评估与mutation测试；新增 `tests/challenge/test_fault_injection.py`, `docs/challenge-v1/acceptance.md`。

**接口：**`evaluate_hero(spec, episode, reference) -> HeroVerdict`；验收器不读取规划器自称的success作为安全事实。

- [ ] 故意缩小代理/隐藏动物、提前割草、关闭刀盘后继续变短、瞬间改yaw、超速、复用旧目标mask、删一次滚球事件、拼错episode：每种都应触发明确失败。
- [ ] 所有状态量合法性、有限数、时间单调性、事件一致性与mask身份独立核验。
- [ ] 分别执行旧30例、新40例、可达性与网格收敛、checkpoint、解析几何和异序渲染测试。
- [ ] 对连续视频实际观看并试听；自动解码/音画对齐单列，不填造人工笔记。
- [ ] 完成后提交证据和未解决项。主片可以发布“挑战未通过/部分完成”，不能把失败改标通过。

## T13｜正式渲染与本地发布候选包

**文件：**新增 `docs/challenge-v1/release-notes.md` 与制品manifest；不直接修改现有Release。

**接口：**`build_release_candidate(evidence, edit_manifest, media) -> ReleaseBundle`，必须拒绝缺hash/缺源窗口/缺规定验收的输入。

- [ ] 数值、预览、完整观看和试听关口通过后，按冻结源码/资产/参数正式渲染，恢复时不混用请求。
- [ ] 全量解码并核对帧数、分辨率、时间跳转、字幕、声音片段、H08完整录像与摘录来源。
- [ ] 生成八章、主片、H08全程、逐例指标、同状态俯视图、复现说明、许可说明与SHA256SUMS。
- [ ] 写实际AI贡献记录：真实模型/工具标识、人工干预、迭代与测试。没有日志就不写“一次生成”。
- [ ] 本地候选包通过验证后提交发布文档。远端推送、README替换、Release创建及付费算力另行获得授权。

---

## 4. 最小执行顺序与停止条件

**第一轮只做T00–T04。**拿到H01/H02/H03的几何、判定和短预览；不先铺开8段全片。此轮必须解决“实体墙不能零留边”和“齐平角允许跨越”的区别。

**第二轮做T05–T08。**保留当前资产，把动态控制与场景契约接入现有runner。主要目标是因果性、可暂停与正确等待，不是添更多毛发。

**第三轮做T09–T13。**先完整跑H08，再选事件窗口；把实测结果填入剪辑与字幕，正式出片。

存在硬约束失败、未来泄漏、分母变化、状态恢复不一致或未解决画面穿模时，不能启动正式长片渲染。性能不够时降低预览画质、缩小测试窗口，不降低判定严谨性。

## 5. 测试步骤的统一执行要求

每个代码任务按“先写失败测试→确认失败原因→最小实现→运行相关与回归测试→独立检查→提交”执行。提交描述必须与实际检查范围一致。

设计里的函数签名是目标接口，不是当前仓库已有API。T00需要读取实物接口；若映射必须改变，先更新类型和依赖关系再继续，不能让多个任务各用一套参数名。

不可将“单元测试通过”写成“观众看起来真实”，不可将“模拟无碰撞”写成“真实动物安全”，不可将“恢复后数组相同”写成“任何GPU像素逐位相同”。

## 6. 来源与执行入口

固定版本来源见 [REFERENCES.md](REFERENCES.md)。启动提示见 [CODEX_START.md](CODEX_START.md)。OpenAI官方将项目约束、计划、上下文与可重复入口分开组织的工作流可作为这种交接方式的参考。[R8]

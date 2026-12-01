# Corner Case Challenge v1｜T00–T04 本地验收

实现提交为 `c282499cadac9961951b2c54b7642668a7ce3bb3`，位于本地分支 `challenge-v1-edges`。基线为 `02a4b213aeae26c679f632e76b34f5bd25df7111`，一期成片仍对应旧标签 `demo/coverage-104s`。本轮范围是 H01–H03 静态运行、独立判定和机载短预览。

## 数值结果

下表采用 10 mm 网格。名义目标先由场景的目标区和真实草地共同确定。可达参考来自与策略分开构建并验证的见证路径，另行保留可证明不可达和尚缺证据的面积。

| 场景 | 已割 / 名义目标 | 独立参考覆盖 | 连续净距下界 | 首要场景断言 |
| --- | ---: | ---: | ---: | --- |
| H01 齐平边 | 0.2880 / 0.2880 m²，100.00% | 100.00% | 17.34 cm，至作业区边界 | 有效割草时轮子实际压过铺装。把铺装改为实体墙后，原路径被拒绝。 |
| H02 直角补割 | 0.0894 / 0.0900 m²，99.33% | 100.00% | 4.34 cm，至作业区边界 | 第一趟割到 49.00%，第二趟新增 0.0453 m²。最大未割连片为 0.0006 m²。 |
| H03 花坛外角 | 0.8814 / 2.3052 m²，38.24% | 77.28% | 9.99 cm，至花坛 | 转弯前切到 0.4172 m²，转弯后新增 0.3276 m²。0.4449 m² 有不可达证明，0.9310 m² 的可达性仍不确定。 |

机器使用 50×42 cm 机身、32 cm 轮距、14 cm 半径的中心刀盘和 3.5 cm 静态余量。平行实体墙反例给出 10.5 cm 的刀盘留边。连续判定用姿态之间的保守扫掠核对矩形车身，同时核对有效刀盘。60 条独立高密度采样轨迹中的最大保守误差为 0.100 mm（四舍五入）。

5 mm 到 2 mm 的名义覆盖率变化依次为 0、0.0444、0.0028 个百分点。独立参考覆盖率的最大变化为 0.1774 个百分点，各面积项的最大变化为 0.00504 m²。三例均通过 0.5 个百分点和 0.01 m² 的收敛检查。H03 的评测目标是连续通过外角并在两侧有效作业，表中面积保留整个预声明 ROI。几何图按实际割草、参考已验证但未割、不可达和可达性未定标色。

缺陷注入覆盖了整车在两个合法采样姿态之间碰撞、全程关刀通过 H03、H02 首割时间被提前、墙替换铺装，以及面积变化很小但覆盖比例仍未收敛。H02 搜索也包含一个关刀短后退候选，最终路线使用正向回接。H03 的独立见证被更窄场地阻挡时，未证实的区域保留为未知。

新版入口复跑 v1 两种旧策略，各 30/30 通过。逐例对照基线的场景、轨迹数组、事件和判定文件散列完全一致。新版源代码散列进入 `state_id`，因此重跑获得新的状态标识。旧记录已用当前读取器重新打开。H01–H03 同一请求再次运行时验证并复用了密封的逐例记录。

交付提交通过 231 项全量测试，含 47 项挑战专项测试。打包的 Python wheel 已核对，两个 schema 均与仓库内原文件一致。逐例身份和文件校验和记录在[机器可读证据清单](../../evidence/challenge-v1/t00-t04.json)。

## 样片与视听验证

三段均为固定机载相机、960×540、30 fps、H.264 和 48 kHz 立体声 AAC。相机外参沿用前移 0.18 m、离地 0.22 m、水平视场角 100°、下俯 12°。每段都从同一作业记录取连续绝对帧和对应的 WAV 样点。

| 场景 | 时长 | 源帧区间，左闭右开 | 画面复核 |
| --- | ---: | --- | --- |
| H01 | 8.0 秒 | [323, 563) | 延伸目标区外的庭院草坪用于取景，目标边带仍为 2.40×0.12 m。掉头后回望短草边带。 |
| H02 | 8.0 秒 | [687, 927) | 从第二方向进角开始，机身朝草坪一侧掉头，已补割的草进入画面下缘。第一趟和补割增量可以用俯视图对读。 |
| H03 | 7.6 秒 | [309, 537) | 进弯时能看到花坛第一面，出弯时能看到相邻面。花坛在转弯中段短暂离开固定相机视野。 |

每段的三张关键帧、每秒抽帧和几何图均已检查。原速 FFplay 在虚拟显示和虚拟音频设备上播完整段，掉帧数均为 0。两个媒体流均完成全量解码，解码音轨和同一源窗的最佳相关延迟均为 0 样点，相关系数均高于 0.9997。人工连续观看和实际试听仍待记录。当前画面是工程预览，H02 的补割区只占机载画面的一部分，几何对照图更适合核对准确边界。

## 复现命令

使用锁定的 Python 依赖、Blender 5.2.4 LTS 和 FFmpeg。下面的环境变量使用本机路径，循环中 `--gpu-index` 可按设备分配。本次三个机位预览在三张 RTX A6000 上分别使用 OptiX。

```bash
export OPENBLAS_NUM_THREADS=1
export MOWER_BLENDER=/data/projects/mower/mower-pov/.tools/blender-5.2.4-linux-x64/blender
.venv/bin/python -m mower_pov cases validate scenarios/suites/hero-video-v1.json
.venv/bin/python -m mower_pov cases validate scenarios/suites/static-v1.json
.venv/bin/python -m pytest -q tests/challenge
.venv/bin/python -m pytest -q

out=runs/challenge-v1/delivery-r4
.venv/bin/python -m mower_pov cases run scenarios/suites/hero-video-v1.json \
  --policy edge-coverage --no-render --jobs 3 --out "$out/hero"

for id in H01-edge-flush H02-inner-90 H03-outer-sweep; do
  .venv/bin/python scripts/measure_challenge.py "$out/hero" "$id" \
    --output "$out/measurement/$id"
  .venv/bin/python scripts/render_challenge.py "$out/hero" "$id" \
    --output "$out/previews/$id" --blender "$MOWER_BLENDER" --device OPTIX
done
```

一期复跑命令、源版本和资产身份见[基线审计](baseline-audit.md)。本地基线日志目录是 `runs/challenge-v1/baseline/`。

## 变更文件

| 区域 | 文件 |
| --- | --- |
| 场景契约与入口 | `schemas/scenario-v2.schema.json`、`cases/contracts_v2.py`、`cases/schema_v2.py`、`cases/schema.py`、`cases/resolve.py`、`cases/runner.py`、`scenarios/hero-video-v1/`、`scenarios/suites/hero-video-v1.json` |
| 几何、覆盖与轨迹 | `cases/regions.py`、`cases/boundary_geometry.py`、`cases/reachability.py`、`cases/coverage_v2.py`、`cases/hero.py`、`cases/hero_motion.py`、`policies/edge_coverage.py` |
| 预览与证据 | `cases/render_failure.py`、`rendering/blender_scene.py`、`rendering/blender_hero.py`、`scripts/measure_challenge.py`、`scripts/render_challenge.py` |
| 回归 | `tests/challenge/` |

表中的模块均相对于 `src/mower_pov/`。本地制品根目录是 `runs/challenge-v1/delivery-r4/`。数值账本、轨迹和状态在 `hero/episodes/<场景>/`，几何图、分段证据和网格报告在 `measurement/<场景>/`。视频、三个绝对时刻关键帧、音轨和媒体校验记录在 `previews/<场景>/`。

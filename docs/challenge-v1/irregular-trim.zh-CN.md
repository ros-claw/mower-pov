# U03 不规则草坪的连续割草、避让与修边

任务使用八边草坪，其中东侧有连续斜边，西北角另有斜切。工作边界与草坪轮廓相同，斜边外有齐平石板、花境和露台。中心区域保留实体花坛与蓝色玩具卡车。机身、中心刀盘尺寸以及 35 毫米仿真净距要求沿用 U02。机器只在草坪内移动。固定机载相机用同一个绝对时间轴记录 437.5 秒作业。

| 正片位置 | 实际动作 |
| --- | --- |
| 00:05.13 | 小狗进入作业行。机器制动、关刀、等待，确认保护区域清空后停刀通过。 |
| 04:58.03 | 小刺猬从石板旁进入另一条作业行，停留后自行退回。机器对这次进入单独制动和等待。 |
| 05:29.68–05:44.80 | 返回刺猬影响的南侧行，补割 0.9152 平方米。 |
| 05:58.03–06:10.50 | 重走小狗影响的北侧行，补割 0.7986 平方米。 |
| 06:18.03–07:16.50 | 衔接闭合修边轨迹，沿着八条边和转角连续割一圈。 |
| 07:17.50 | 终点静止，刀盘停转。 |

刺猬的渲染模型水平半径约 0.156 米，纳入 0.16 米的登记碰撞半径。两个动物事件按机器人位置触发，控制器只用当前观测与历史推算让行状态。未割带使用实际停刀轨迹和首割记录计算。完整回放接上补割之前，位姿、动作与动物记录逐样本一致。

## 覆盖结果

| 同一口径指标 | U02 矩形草坪 | U03 八边草坪 |
| --- | ---: | ---: |
| 草坪固定目标面积，扣除实体占地 | 10.3594 m² | 14.5368 m² |
| 实际有效刀盘扫掠面积 | 7.2190 m² | 11.6517 m² |
| 整块覆盖率 | 69.69% | 80.15% |

相差 **10.47 个百分点**。分母是各自场景在作业前锁定的草坪面积。场地几何和路线均发生变化。

10、5、2 毫米网格计算的 U03 覆盖率分别为 **80.15%、79.84%、79.95%**。以表格的 10 毫米网格为准，未割面积为 **2.8851 平方米**。其中 **1.8419 平方米**可由机身、刀盘、实体和边界的几何关系证明不可达。其余 **1.0432 平方米**本次未覆盖，可达性尚未完整证明。三种网格均复核了补割以及修边前的边带状态。

首轮割到 7.4387 平方米，两个动态避让缺口共补回 **1.7138 平方米**。修边前 30 厘米预留带的累计切割为零。最后一圈行程 **13.3413 米**，其中在预留带内新增切割 **2.0728 平方米**，八条边均有新增覆盖。实测连续净距下界为 **36.07 毫米**，经过最窄斜角转向时仍满足仿真设定。

## 本地复现

```bash
python -m mower_pov cases validate scenarios/suites/irregular-trim-v1.json
python -m mower_pov cases run scenarios/suites/irregular-trim-v1.json \
  --policy challenge-v2 --out runs/irregular/numeric
python scripts/measure_enclosed.py runs/irregular/numeric runs/irregular/measurement \
  --case-id U03-irregular-trim
python scripts/render_enclosed.py --run runs/irregular/numeric --output runs/irregular \
  --case-id U03-irregular-trim --prioritize-actor hedgehog \
  --scratch /path/to/fast/storage/irregular --blender /path/to/blender
python scripts/package_enclosed.py runs/irregular --case-id U03-irregular-trim \
  --notes docs/challenge-v1/irregular-trim.zh-CN.md \
  --scratch /path/to/fast/storage/irregular --test-log /path/to/regression.log \
  --source-commit "$(git rev-parse HEAD)"
```

原始成片为 1280 × 720、30 fps、48 kHz 立体声。交付包保存 MP4、中文字幕、仿真本体、分阶段覆盖图、机载对照、源码和校验记录。闭环轨迹只在一份作业记录里推进。渲染可以按帧区间并行，成片按绝对帧时间顺序恢复。

# U08 有序覆盖割草

U08 在 U07 的八边形后院里执行一次完整任务。机器从充电桩驶入第一行，交替方向完成平行扫掠，经过狗和刺猬的动态让行、漏割回访、花坛修边及外圈收口，最后返回同一充电桩。

U08 固定使用原来的 **14.592 m²** 草坪目标、50 × 42 厘米底盘和 3.5 厘米静态余量，渲染同步读取实际模拟切割盘。U08 的切宽是独立配置的 **40.8 厘米**，U07 为 **28 厘米**。这是一个居中圆形切割盘的运动学仿真设定，真实底盘的内部布局和实机安全需要单独验证。

## 验收口径

- 覆盖计算使用固定的 1 厘米目标网格和有效转速下的实际刀盘扫掠。图中保留未割网格，刀盘关闭的接行距离单独列出。
- 主扫优先衔接相邻草行。机器保留狗横穿后的停车、确认通过和原行续割，并在刺猬停留后验证当前可行的离开路径，再回访漏割草带。
- 开始时地图里只有已知障碍。静止的玩具车须由模拟 RGB-D 的当前观测建立占用。动物让行读取当前模拟距离观测。连续评估独立检查真实障碍、整车净距、刀盘转速、草坪边界和最终停靠。
- 紧贴外圈仍至少保留真实底盘与边缘约束要求的绝对余量。未割区分列为几何上已证明不可达和暂未证明可达的剩余部分。
- 全片按模拟时钟逐帧渲染，帧率为 30 fps，速度为 1×。机载画面右上角叠加来自同次运行的覆盖地图。回桩停稳后接全景镜头。

## 复现

在已安装项目渲染和测试依赖的环境里执行以下命令。精度报表、轨迹和照片由实际运行产生。

```bash
python -m mower_pov cases run scenarios/suites/ordered-mowing-v5.json \
  --policy challenge-v2 --out runs/u08/numeric --timeout-s 550

python scripts/audit_mowing_path.py --run runs/u08/numeric \
  --case-id U08-ordered-mowing --output runs/u08/u08-motion-audit.json
python scripts/measure_ordered_sweeps.py --run runs/u08/numeric \
  --output runs/u08/u08-controlled-primary.json

python scripts/product_minimap.py --run runs/u08/numeric \
  --case-id U08-ordered-mowing --output runs/u08/minimap.mkv
python scripts/render_product_raw.py --run runs/u08/numeric \
  --case-id U08-ordered-mowing --output runs/u08/delivery \
  --scratch runs/u08/frames --hud runs/u08/minimap.mkv \
  --stage render --blender /path/to/blender
python scripts/render_product_raw.py --run runs/u08/numeric \
  --case-id U08-ordered-mowing --output runs/u08/delivery \
  --scratch runs/u08/frames --hud runs/u08/minimap.mkv --stage encode
```

同配置对照读取 U08 捕获的同一个玩具车占用，在两个固定切宽各运行 U07 和 U08 主扫规划器。这组测试关闭动物事件，用来区分规划器的路线收益和切宽变化。完整影片对照另读取两次实际仿真，包含动物、修边和回桩。

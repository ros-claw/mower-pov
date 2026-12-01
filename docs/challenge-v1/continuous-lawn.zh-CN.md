# 一块草坪 · 连续贴边、绕行和补割

本版是一台固定机载相机记录的 168.3 秒仿真作业。全部画面使用同一场景、同一条轨迹和同一份绝对首割时间。立体声音轨按同一时间生成，视频从启动一直到最后停机，原速 30 fps，源帧连续。贴边样片是完整视频的开头；俯视图是另附的测量证据。

## 在同一段视频中辨认作业结果

| 播放位置 | 可核对的动作 |
| --- | --- |
| 00:00.65–00:13.95 | 贴着齐平的石板边割。实际刀盘扫到 12 厘米目标边带的全部 0.372 m²。 |
| 00:22.52–00:33.79 | 掉头后沿相邻作业行返回。靠画面左前方、石板旁的短草来自上一次经过。 |
| 00:33.79–00:47.25 | 减速接近草边延伸出的软管，绕过端部并回接作业。 |
| 01:09.75–01:19.60 | 穿过两座实体花坛之间的 0.54 m 通道，记录的最高速度低于 0.15 m/s。 |
| 01:40.87–01:44.03 | 小狗横穿，引发制动、停刀、等待与恢复。 |
| 02:09.47–02:16.10 | 刺猬停留，机器一直等待到保护区确认清空。 |
| 02:28.28 | 首轮作业完成，以实际有效扫掠计算出中间还剩一条未割带。 |
| 02:35.93–02:47.30 | 从当时的真实位置调整方向，补割该带并停机。 |

## 实测结果

| 项目 | 数值 |
| --- | ---: |
| 预先锁定的整块草坪 | 4.34 m² |
| 补割前覆盖率 | 85.00% |
| 按实际漏割图新增切割 | 0.651 m² |
| 最终覆盖 | 4.34 / 4.34 m²，100.00% |
| 10、5、2 mm 网格最后残留 | 均为 0 m² |
| 目标内草根实例 | 7,695，均有有效首割记录 |
| 重访面积 | 0.6329 m² |
| 最小连续车身净距下界 | 45.34 mm，仿真要求 35 mm |

在同一块草坪的前一版路线中，整趟用时 184.5 秒，行驶 28.26 m，重访面积 1.3840 m²。改进后主作业只追加预计至少有 80% 新草的长行，复查阶段选择仍有新增收益的补割路径。实测用时缩短 16.2 秒、行驶减少 3.28 m、重访面积减少 0.7511 m²。

控制器用 30 Hz 的当前几何观测，60 Hz 输出动作，世界以 240 Hz 推进。机器人的位置先触发动物活动，控制器再根据独立观测决定制动、等待和恢复。补割先使用首轮实际回放得到的草坪掩码和停车位姿选路，然后从原始时钟重新执行完整路线。最终回放与首轮直到补割接点的位姿、刀盘、观测、控制与演员轨迹逐采样一致。画面、声音和测量沿用这份完整记录。

## 复现与验证

完整视频为 1280×720、H.264、48 kHz 立体声。使用 Blender 5.2.4 LTS 与 Cycles/OptiX。每段渲染记录绝对帧编号、请求身份和逐帧 SHA-256。连续源帧与音频以相同时间范围合成，打包时再次检查每一帧的播放时间。程序播放器验证、人审和实际试听分别记录。

```bash
python -m mower_pov cases validate scenarios/suites/continuous-lawn-v1.json
python -m mower_pov cases run scenarios/suites/continuous-lawn-v1.json \
  --policy challenge-v2 --out runs/continuous/numeric
python scripts/measure_continuous.py runs/continuous/numeric --output runs/continuous/measurement
python scripts/render_continuous.py --run runs/continuous/numeric --output runs/continuous \
  --scratch /dev/shm/mower-continuous-frames --blender /path/to/blender
python scripts/package_continuous.py runs/continuous --scratch /dev/shm/mower-continuous-frames \
  --notes docs/challenge-v1/continuous-lawn.zh-CN.md --test-log /path/to/regression.log \
  --source-commit "$(git rev-parse HEAD)"
```

草坪尺寸及安全余量为该场景的仿真设定。覆盖率来自整块已登记草坪的扫掠面积与草根首割时间。动物响应由仿真的几何代理验证。

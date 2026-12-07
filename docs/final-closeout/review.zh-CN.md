# U09 第一批样片复现

此批处理结构、接触和动物表现。历史 U08 研究机型使用 40.8 厘米切宽。展示机型 `u09-presentation-280` 使用独立核验的 28 厘米几何，机身平面轮廓仍为 0.50 × 0.42 米，驱动轮距为 0.32 米。两种机型都有自己的场景记录和结果。展示机型的接触与包络检查针对模拟网格、明确的承载模型和试验时段。

## 数值和环境

Python 使用项目锁定的依赖。渲染确认使用 Blender 5.2.4 LTS、Cycles OptiX 及 FFmpeg。软件、运行与帧清单见交付包。

- `docs/final-closeout/baseline.json` 记录冻结提交以及对当时源码和原数值、媒体证据的复核。
- 交付包内 `numeric/presentation-280` 保存两套原规划器在相同 28 厘米基准场景中的仿真。配置、动态观测、轨迹和连续裁判都可复核。结果用于独立展示机体的数值身份。
- 玩具的合成 RGB-D 使用原来的合成感知模块，动物使用距离采样和登记的保护代理。庭院画面使用装入的 Blender 曲面、毛流和支撑模型。图像、观测与任务状态在交付记录里分别保有来源。

## 复现评审片

定位到已安装依赖的源码目录。轮组连续评审、犬只中性光和庭院固定低机位等窗口定义在 `scripts/u09_review.py`。机体、刺猬及实际狗横穿镜头读取封存任务的源帧时钟。两个十秒犬样片共享一份走、停、嗅、转头和继续走的动作夹具，庭院镜头使用实际回放在第 20.1 秒的安装位姿。

```bash
python scripts/u09_review.py prepare --run /path/to/numeric/presentation-280 --output runs/u09
blender -b --python-exit-code 1 --python scripts/blender_u09_review.py -- \
  --kind wheel-dock --bundle /path/from/review-inputs.json --review-plan runs/u09/review-inputs.json \
  --first 60 --stop 297 --gpu 0 --output runs/u09/wheel-dock
python scripts/u09_review.py encode wheel-dock \
  --frames runs/u09/wheel-dock --output runs/u09/previews --review-plan runs/u09/review-inputs.json
```

`review-inputs.json` 给出绑定本次数值状态的 `world_bundle` 及绑定犬只表演夹具的 `dog_empty_yard`。庭院犬样片传入后者。犬只中性光、灰模和面部视图直接构建资产，不需要传入庭院包。每一帧保留原时钟和文件 SHA-256，编码后逐帧解码检查。样片为无声的画面和接触评审，完整音轨验收需在正式影片阶段执行。

```bash
python -m pytest -q
```

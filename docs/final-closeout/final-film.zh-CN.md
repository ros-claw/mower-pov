# U09 犬只步态修订与完整影片复现

完整影片读取 `U09-280-u08-planner` 的单一任务状态。复现包中的 `fixture/suite.json` 和 `fixture/U09-280-u08-planner.json` 固定环境、机器参数和策略。数值回放应得到状态 `e102bf3817f0b06c07f5c178d05d5427bdef4bf93b6d53a2a1b93dc5ecc0ffdc`。这次用直径 28 厘米的展示机型。影片中的狗和刺猬沿同一任务时钟运动，割草状态、小地图和合成音轨也读取这份回放。

## 重建完整影片

在源码目录执行下面的命令。环境需要已安装项目依赖的 Python、Blender 5.2.4、兼容的 OptiX GPU 和 FFmpeg。`--gpus` 可以指定多张卡。每重复一个编号会为该设备再启动一个工作进程。

```bash
export PYTHONPATH="$PWD/src:$PWD/scripts"
work=/path/to/u09-reproduction
blender=/path/to/blender
case_id=U09-280-u08-planner

python -m mower_pov cases run "$work/fixture/suite.json" \
  --policy challenge-v2 --out "$work/numeric" --timeout-s 550
python scripts/product_minimap.py --run "$work/numeric" --case-id "$case_id" \
  --output "$work/minimap.mkv"

render=(--case-id "$case_id" --run "$work/numeric" --output "$work/delivery" \
  --scratch "$work/frames" --presentation-profile u09-presentation-280 \
  --preset continuous-hd)
python scripts/render_product_raw.py "${render[@]}" --stage render --gpus 0 --blender "$blender"
python scripts/render_product_raw.py "${render[@]}" --stage encode --hud "$work/minimap.mkv"
```

成片为 1920×1080、30 fps、1×。`film-manifest.json` 关联逐帧来源、原时钟、音轨、镜头章节和成片哈希。渲染目录可按原参数恢复。画面生成由本机 Blender 及 GPU 完成，跨设备复现时可先核对状态和时间，再比较画质。

## 复现犬只检查

犬只的中性光和低机位样片使用同一组走、停、嗅闻、转向和继续走的测试动作。实际任务镜头读取封存的庭院回放。各窗口的绝对帧号可从 `scripts/u09_review.py` 的 `WINDOWS` 读取。[样片命令](review.zh-CN.md)

```bash
python scripts/audit_u09_dog_gait.py --check
python -m pytest -q
```

`audit_u09_dog_gait.py` 输出足部支撑、落足顺序、关节角度和静止段统计。它用于定位异常动作，连续画面的体态与皮肤形变仍需检查渲染样片。犬只的网格、绑定及材质均由随源码交付的程序构建，资产来源和版本见 `assets/animals/dog/assets.lock.json`。

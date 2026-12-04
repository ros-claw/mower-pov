# U04 · 原速双圈修边

影片从同一次八边庭院任务取用连续的 **19,303 帧**，原生 1280 × 720、30 fps、48 kHz 双声道。时长 **10 分 43.43 秒**。仿真时间与播放时间以 1:1 对应。开头按原设计由桩旁机位切入机载，回桩后延续原本的升空全景。

小狗经过时停刀让行。刺猬持续占用时退避，先在其他区域作业，稍后回访补掉 **0.8741 m²** 的延期缺口。花坛与玩具旁的补割单独执行，随后沿同一条草坪外缘完成两道闭环。

## 双圈修边

| 阶段 | 原速时间 | 闭环长度 | 闭环内首次新增 |
| --- | --- | ---: | ---: |
| 障碍补割 | 05:49.65–07:19.84 | 按花坛和玩具的可达侧面 | 0.4393 m² |
| 第一圈靠内 | 07:30.44–08:26.50 | 12.4889 m | 0.6215 m² |
| 第二圈靠外 | 08:37.96–09:46.85 | 13.3445 m | 1.9551 m² |
| 停稳回桩 | 10:29.40 | 0.42 米低速对接走廊 | 0 m² |
| 镜头开始升空 | 10:31.00 | 保持已停靠的场景状态 | 0 m² |

两条闭环使用同一条边界。第一圈直线中心约在边界内 0.420 米。第二圈直线使用 0.283 米切线，在可验证的长直段缓慢移向约 0.253 米。转角保留真实连续净距。全程按 0.50 × 0.42 米机身和 0.14 米中心刀盘半径校核，切割期间整车保持在草坪里。最小连续净距下界 **36.07 mm**。两圈分别在八条边上取得首次新增面积。

第一圈、第二圈驶入闭环前的实际扫掠又分别新增 0.0074、0.0301 平方米。计入各自进场段，两道修边合计新增 **2.6141 m²**。

固定目标保持 **14.5368 m²**，最终首次覆盖 **11.9716 m²（82.35%）**。上一 U04 版本为 82.40%。这次把边带的处理拆为两道实际闭环，最终覆盖基本持平。几何已证不可达 **1.8419 m²**，还有 **0.7233 m²** 未切且缺少完整可达证据。可达覆盖保守下界 **94.30%**。边缘的剩余窄条和角部可在证据图上查看。

## 右上角作业地图

312 × 184 像素的北向上地图显示割草机图标与朝向、已经走过的路线、目标草地的已割与未割状态、障碍物、充电桩和任务时间。位置和方向使用同一帧的底盘状态。覆盖百分比采用封存的 1 厘米首次切割栅格和固定目标区分母，每个栅格在记录的首次接触时间到达后上色。升空中段淡出地图，展示完整庭院构图。

## 文件与证据

- `film/U04-双圈修边-原速.mp4` 为主片。随附中文字幕、媒体探测、音画全量解码摘要。
- `preview/` 包含取自相同时间轴的路段样片和地图示意。
- `comparison/U04-双圈修边同机位.jpg` 比较同一机位的修边前、第一圈后和第二圈后。原始 PNG 的绝对帧号与哈希保存在 `tripod-views.json`。
- `measurement/U04-coverage-stages.png` 展示各阶段的实割区和轨迹。`U04-measurement.json` 保留两圈逐边面积、连续净距、事件、停靠和多分辨率复核。
- `numeric/` 封存案例、观测与动作、几何、草高和独立判定。`state/` 为精确的 Blender 重放输入。
- `film-manifest.json`、`frame-sources.jsonl` 与 `render-ledgers/` 记录原始帧到视频帧的一一对应和渲染身份。
- `assets/product-body-and-dock.blend` 是可编辑的原创机体和充电桩。`delivery-manifest.json` 提供交付文件 SHA-256。
- 回归、程序播放和代表性画面检查的记录随包交付。完整人工观看和人工试听待记录。覆盖、净距和对接属于可重放的运动学仿真结果。

## 本地复现

在源码根目录使用 `pip install -e '.[dev]'`，安装 FFmpeg、FFprobe、Noto CJK 字体和 Blender 5.2.4 LTS。正式影片支持 OptiX，下面使用四卡每卡两个渲染工人。可用 `--gpus` 选择设备和并行度。

```bash
export PYTHONPATH="$PWD/src"
work="$PWD/runs/u04-realtime"
blender="/path/to/blender"
python -m pytest -q
python -m mower_pov cases run scenarios/suites/product-mission-v3.json \
  --policy challenge-v2 --out "$work/numeric" --timeout-s 550
python scripts/measure_product.py "$work/numeric" "$work/measurement"
python scripts/product_minimap.py --run "$work/numeric" --output "$work/minimap.mkv"
python scripts/render_product_raw.py --run "$work/numeric" --output "$work" \
  --scratch "$work/frames" --blender "$blender" --stage render
python scripts/render_product_raw.py --run "$work/numeric" --output "$work" \
  --scratch "$work/frames" --hud "$work/minimap.mkv" --stage encode
```

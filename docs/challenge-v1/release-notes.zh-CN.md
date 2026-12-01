# Corner Case Challenge v1｜本地影片候选与仿真结果

主片使用约定的八章结构和固定机载相机，时间线 128 秒、1920×1080、30 fps。H08 的任务摘录及结尾复核来自同一个完整 episode。正文标题、跳时说明和动物响应文字从已登记剪辑及状态生成，另附中英字幕和技术版。原速的 H08 全程使用 960×540，包含完整的实际作业时间。

## 实施与制作

- 后院加入住宅立面、庭院门、老木栅栏、绿篱、盆栽、花坛和树影。砖与铺装使用仓库内锁定的 CC0 贴图，动画和其余几何来自项目源码。
- H01 用回返证明齐平边短草持续存在。H02 用实际改变方向后的刀盘扫掠补割。H03 在花坛两侧都保留有效作业，并核对整车连续扫掠。
- H04 在固定世界坐标中绕开软管，再回到作业线。镜头用两段真实时间窗和跳时标记。可视软管名义直径 24 mm，碰撞检测使用保守代理，代理足迹在当前草地掩码里排除。
- H05 记录了两个不同变体。0.54 m 变体低速通行，0.48 m 变体在入口前停车。后者的几何证书给出 0.49 m 的必要宽度。
- H06 读取当前观测和历史估计，依次制动、关刀、等待、清空确认和恢复。H07 的刺猬保持在场，机器以安全等待结束。犬只保护校验使用有例案余量的圆形代理，距离对应仿真模型，资产尾部和毛发的逐顶点距离仍可另行核对。
- H08 的两个滚球事件分别检查实际制动、底盘与刀盘停稳及恢复。对照片段共享真实首割时间、轮迹与机器状态，覆盖图绑定同一结束状态及源图散列。

## 实测范围

| 检查 | 结果 |
| --- | --- |
| 八章数值源与 H05 独立拒绝变体 | 9/9 |
| 新困难场景回归 | 40/40 |
| 旧静态案例回归 | 30/30 |
| 最终源码全量测试，含 Blender 集成 | 266 项通过 |
| H08 相同场景的联合与序贯对照 | 两组各 5/5 |
| 主变体 H08 的实际任务时长 | 联合 205.4667 s，序贯 213.7333 s，缩短 8.2667 s（3.87%） |
| H08 两策略名义覆盖 | 4.4085 / 6.1829 m²，均为 71.30% |
| H08 重访面积 | 联合 0.9210 m²，序贯 0.9168 m² |
| H08 可达参考与残留 | 参考见证区 1.3776 m²，覆盖其全部。4.3895 m² 的可达性未定，最大未割连片 1.1007 m²。 |

H08 的提速来自同一候选库中的受限圆弧连接。五个变体实测缩短 3.63–8.27 秒，两次滚球的触发时刻和响应维持一致，机身连续净距和实际切割仍通过裁判。71.30% 对应预先锁定的草地目标，保留了 98% 设计目标的差距。逐例差异和计算预算见 `metrics/refined-comparison.json`。

## 来源、复核与复现

渲染源码冻结于 `b5ada98d36953e97cdc38d446c7ec67d3752cc23`。H01–H07 来自这一数值源，H08 来自独立核验的 `e0d89d7f3b4da2b5f800fee4f7d1bf9702f6042b`。剪辑清单记录每个窗口使用的绝对帧、场景状态、事件及证据散列。Blender 5.2.4 LTS、Cycles/OptiX 和 RTX A6000 用于制作，1080p 使用 12 spp。固定相机的三类窗口另做 0 ms 与 8 ms 三子时刻测量，主片采用 0 ms。程序合成音轨按同一绝对时间线采样，维持电机、刀盘、切草负载和环境声。

程序检查和人工记录由 `review.json` 保存。人工连续观看和实际试听仍待记录，当前标为本地候选。技术验证包括逐帧账本、完整媒体解码、原速虚拟播放器、源音轨样点核对、故意缺失第二次滚球响应、篡改首割时间、几何中间碰撞和篡改画面文件。发布清单与附件有 SHA-256。

用仓库锁定环境执行。下列目录应为各阶段的真实输出。

```bash
python -m mower_pov cases validate scenarios/suites/hero-regression-v1.json
python -m mower_pov cases run scenarios/suites/hero-regression-v1.json --policy challenge-v2 --jobs 5 --out runs/new-hero-regression
python -m mower_pov cases run scenarios/suites/combined-v1.json --policy challenge-v2 --out runs/new-joint
python -m mower_pov cases run scenarios/suites/combined-v1.json --policy combined-sequential --out runs/new-sequential
python scripts/compare_challenge.py runs/new-joint runs/new-sequential --out runs/new-comparison.json
python scripts/assemble_challenge.py plan --run runs/main-episodes --combined-run runs/new-joint --edit runs/new-edit.json
```

后续 GPU 分段和合成使用仓库的 `produce_challenge.py`、`assemble_challenge.py` 和 `finalize_challenge.py`。媒体打包命令的 `--require-human-review` 用于验证已签核的候选。完整资产归属见《第三方许可说明》。

交付包的 `replay/trial` 和 `replay/refined-joint` 保留了两份真实请求和已用 episode。将这两个目录分别传给 `assemble_challenge.py plan` 的 `--run` 与 `--combined-run`，可以重新读取封存状态并重建同一主片剪辑。

实现、路线对照、渲染样片迭代和工程复核由本次 Codex 会话执行。会话记录给出的代理身份为 GPT-6，精确模型构建号未记录。用户提供了分镜、场景设计和视觉反馈，实际作业状态、素材、帧段和媒体由测量与渲染任务分别保存。

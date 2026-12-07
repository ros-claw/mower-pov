# U09 暖棕短毛犬

U08 使用本项目原创的连续皮肤与 21 骨骼绑定。定稿基线 `483d547` 的犬只由米制截面经体素融合生成。单一焊接网格覆盖躯干、四肢、头耳及尾部，关节已有过渡权重。随附 U08 横穿截图仍有圆滑口鼻、珠状高光、厚耳缘和接近胶塑的背部。旧毛层是 32,000 片网格纤维，整条纤维按根部插值骨权重变形。截图的 SHA-256 为 `627c03daef52a348af643f61b5d713f4f04ca5be98b576171767de0f9ed56775`，对应制作包中 U08 用户参考。旧生成器原样保留，其 SHA-256 为 `051c82b19f1baf483d0e92e4a8bc6058a33f6331fb370dd4d63019015637aeb0`。 [U08 生成器](../src/mower_pov/rendering/blender_dog_legacy.py)

U09 首版沿用 U08 四肢骨长、29 mm 脚掌到踝部的支撑偏移，以及局部 +X 朝向鼻端的坐标。参考小型短毛猎犬的胸廓、额段与下垂耳，造型采用暖棕家犬、深背和浅胸。眼睛从实际头部表面定位，分出眼缘、虹膜、瞳孔和角膜高光。耳褶位于连续皮肤，鼻镜有凹入鼻孔，趾端有短爪，脚底有独立肉垫。模型和材质均从本项目的原创源码生成，参考插图用于观察。 [骨骼与皮肤](../src/mower_pov/rendering/blender_dog.py) · [脸部与脚掌](../src/mower_pov/rendering/blender_dog_details.py) · [FCI 比格犬参考](https://www.fci.be/nomenclature/Standards/161g06-en.pdf)

皮肤分区控制毛长、方向和密度，耳、脸和前腿使用短而贴伏的毛，胸和尾部留稍长的毛。356 根引导毛分区插值出 56,000 根固定曲线，每帧按 UV 图集将毛根附着在实际变形后的表面。头颈试验使用明确嗅闻和转头通道，步态与庭院验证继续通过同一绝对时钟和支撑缓存重放。U08 复现入口使用冻结生成器。 [毛发源](../src/mower_pov/rendering/blender_dog_groom.py) · [资产许可与源文件哈希](../assets/animals/dog/assets.lock.json)

## 步态修订版

首版的前腿在自然站立时长期屈肘。下胸和腹部的蒙皮有按高度分配的腿权重，迈步时会拖动腹底。耳骨权重也延伸到额外的后背区域，导致低头嗅闻时背线突起。修订版使用 23 根骨骼，重新拟合前臂长度，并在两条后腿上分别驱动飞节。胸肩和臀腿分别通过同侧骨轴过渡，腹底随躯干，耳骨只驱动耳部附近的皮肤。采用保体积蒙皮和局部变形后平滑。脚掌缩短，趾爪和肉垫随脚掌骨。 [骨骼拟合](../src/mower_pov/actors/gait.py) · [蒙皮回归测试](../tests/final_closeout/test_dog_skin_weights.py)

Blender 5.2.4 LTS 的修订皮肤有 56,922 顶点和 56,920 面。导出程序记录站姿、迈步、减速、嗅闻、转头和恢复等九个抽样姿态，并输出空间包络、毛根附着距离及三个皮肤区域的边长变化。最大水平半径为 0.450284 m，碰撞代理半径为 0.46 m。最大抽样毛根距离为 0.000000124 m。中性光样片 2.80 秒处，腹底边长的第 5 至第 95 百分位由原始长度的 0.883–1.153 倍收窄到 0.969–1.071 倍，腿和脚掌区域由 0.949–1.058 倍收窄到 0.987–1.016 倍。肩臀接合区在部分姿态仍有较高局部拉伸，同一姿态的第 95 百分位为 1.229 倍。导出件包含骨架、蒙皮、毛根图集和程序材质。

```sh
blender -b -t 4 --python-exit-code 1 -P scripts/export_u09_dog_asset.py -- \
  --output runs/u09/assets/dog/U09-family-dog.blend \
  --report runs/u09/assets/dog/dog-asset-audit.json

MOWER_BLENDER=blender python -m pytest -q \
  tests/final_closeout/test_actor_asset_contract.py tests/final_closeout/test_dog_skin_weights.py \
  tests/integration/test_skinned_dog.py
```

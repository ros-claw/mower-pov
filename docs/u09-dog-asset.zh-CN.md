# U09 暖棕短毛犬

U08 使用本项目原创的连续皮肤与 21 骨骼绑定。定稿基线 `483d547` 的犬只由米制截面经体素融合生成。单一焊接网格覆盖躯干、四肢、头耳及尾部，关节已有过渡权重。随附 U08 横穿截图仍有圆滑口鼻、珠状高光、厚耳缘和接近胶塑的背部。旧毛层是 32,000 片网格纤维，整条纤维按根部插值骨权重变形。截图的 SHA-256 为 `627c03daef52a348af643f61b5d713f4f04ca5be98b576171767de0f9ed56775`，对应制作包中 U08 用户参考。旧生成器原样保留，其 SHA-256 为 `051c82b19f1baf483d0e92e4a8bc6058a33f6331fb370dd4d63019015637aeb0`。 [U08 生成器](../src/mower_pov/rendering/blender_dog_legacy.py)

U09 保留四肢骨长、29 mm 脚掌到踝部的支撑偏移，以及局部 +X 朝向鼻端的坐标。参考小型短毛猎犬的胸廓、额段与下垂耳，造型仍沿用暖棕家犬、深背和浅胸。重塑胸肩、腰胯、尾根和趾轮廓，加入局部弯曲形状校正、保体积蒙皮及关节表面平滑。眼睛从实际头部表面定位，分出眼缘、虹膜、瞳孔和角膜高光。耳褶留在连续皮肤上。鼻镜有凹入鼻孔，趾端有短爪，脚底有独立肉垫。模型和材质均从本项目的原创源码生成，参考插图只用于观察，未收入资产。 [骨骼与皮肤](../src/mower_pov/rendering/blender_dog.py) · [脸部与脚掌](../src/mower_pov/rendering/blender_dog_details.py) · [FCI 比格犬参考](https://www.fci.be/nomenclature/Standards/161g06-en.pdf)

皮肤分区控制毛长、方向和密度，耳、脸和前腿使用短而贴伏的毛，胸和尾部留稍长的毛。356 根引导毛分区插值出 56,000 根固定曲线，每帧按 UV 图集将毛根附着在实际变形后的表面。头颈试验使用明确嗅闻和转头通道，步态与庭院验证继续通过同一绝对时钟和支撑缓存重放。U08 复现入口使用冻结生成器。 [毛发源](../src/mower_pov/rendering/blender_dog_groom.py) · [资产许可与源文件哈希](../assets/animals/dog/assets.lock.json)

Blender 5.2.4 LTS 的静止皮肤有 62,230 顶点和 62,228 面。T03 资产诊断以同一模型检查站姿、弯腿、嗅闻、转头和继续行走，测量输出记录每个姿态的空间包络与 4,308 个抽样毛根的表面距离。该检查与连续片主观审片分开记录。碰撞代理直径未变，最大水平半径以 0.46 m 为验收界。导出件保留骨架、变形蒙皮、局部校正、毛根数据及程序材质，无外部纹理依赖。

```sh
blender -b -t 4 --python-exit-code 1 -P scripts/export_u09_dog_asset.py -- \
  --output runs/u09/assets/dog/U09-family-dog.blend \
  --report runs/u09/assets/dog/dog-asset-audit.json

MOWER_BLENDER=blender python -m pytest -q \
  tests/final_closeout/test_actor_asset_contract.py tests/integration/test_skinned_dog.py
```

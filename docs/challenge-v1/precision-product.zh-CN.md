# U06 视觉避障与精修

U06 延续同一块不规则后院。机器出桩后从西侧开始平行主扫，依次完成草带回补、花坛修边、内缘局部补割和闭合外缘修边。停刀对接后，机载镜头平滑过渡到庭院全景。影片使用仿真原速，右上角地图按实际刀盘扫掠更新。

## 障碍与覆盖策略

- 已标注花坛是固定实体。根据实际剩草决定是否执行一条经过连续净距检查的四面修边路线。
- 玩具车是按独立世界时钟运动的未标注障碍。把它从策略的真值观测中移除。低分辨率合成机载 RGB-D 相机提供带遮挡的独立图像。颜色和深度检测结合相机位姿估算世界坐标。规划器读估计范围，画面右上角的蓝色标记也来自估计记录。电影渲染另用 Blender。
- 玩具车第一次移动后，基于观察更新剩余主扫路径。当它后来移动到铺装，至少三次相互一致的重新观测才允许更新修补地图。此前被占据的作业区由剩草补割规划重新选择。玩具车没有专用修边路线。
- 小狗与刺猬按照世界时钟活动，策略只接收当前和过去的动物观测。刺猬停留时保留底盘停稳、刀盘停转和确认清空的等待过程。机载画面读取同一条轨迹。刺猬附近的抬头和闻嗅属于视觉动画。
- 内缘补割按新增面积和行驶时间筛选，只执行仍有收益的草带。最后一圈外缘保持完整。实体花坛、切割时车身留在草坪内及 35 毫米连续净距均由现有独立判定器验证。
- 草坪直边理论最小留草距离为 10.5 厘米，来自半车宽 21 厘米、净距 3.5 厘米和刀盘半径 14 厘米。实际转角会因整车外摆再留一定余量。此结果属于运动学仿真。

## 复现

在仓库根目录运行。指定本机 Blender 5.2.4 LTS、已验证的 OptiX GPU 和独立制品根目录。

    export PYTHONPATH="$PWD/src"
    python -m mower_pov cases run scenarios/suites/precision-product-v3.json --policy challenge-v2 --out "$out/numeric" --timeout-s 550
    python scripts/product_minimap.py --run "$out/numeric" --case-id U06-precision-mission --output "$out/minimap.mkv"
    python scripts/render_product_raw.py --run "$out/numeric" --case-id U06-precision-mission --output "$out/delivery" --scratch "$out/frames" --stage render --gpus 0 --blender "$blender"
    python scripts/render_product_raw.py --run "$out/numeric" --case-id U06-precision-mission --output "$out/delivery" --scratch "$out/frames" --stage encode --hud "$out/minimap.mkv"

如果保留了 U05 的封存运行，用 scripts/measure_precision_product.py 在相同 1 厘米草坪网格上比较轨迹。U05 的固定目标排除了原静态玩具车的占地。U06 新增的可割面积保留在自己的完整目标区指标里。两版对比使用 U05 原目标区。报告同时保留主要相机观测、覆盖图、事件时序和成片帧账本。

# U07 后院自主割草

割草机在同一庭院出桩、平行割草、让行、补割、修边并回桩。主片使用完整仿真时间线，右上地图显示实际切割、过去轨迹与已观测障碍。

## 机器如何获取信息

- 蓝黄色玩具车一直停在草坪上。初始规划只认识固定花坛，第一次进入合成机载 RGB-D 视野后，基于像素、深度和姿态估计玩具车占用区。行间顺序读取这份地图。转弯时视野丢失不会擦除占用，控制器对将要走过的整车几何作预测。
- 另一路合成短距传感器产出小狗与刺猬的可见范围测量，受花坛遮挡。动物沿独立的庭院活动轨迹运动，路径规划器不读取它们的时间表。
- 小狗通过后确认清空、接续原行。刺猬长时间停留时，必须在停刀和停稳以后验证倒车与转入下一行是否可行。被推迟的草带随后仍按剩余覆盖选择补割。

## 数值约束

主扫按花坛和已观测占用分段，优先到同侧相邻行。修边包括已知花坛四面与一条闭合草坪外圈。其余补割按新增面积和转场代价选取直线。静止玩具车没有专门的绕物修边。

底盘 50×42 厘米，居中刀盘半径 14 厘米，净距 35 毫米。直边的理论最小留草带是 10.5 厘米。所有百分比使用任务开始前锁定的完整草坪目标区，玩具车的占地没有从目标区扣除。与上一版的任务片对比和同一障碍配置下的规划器对照是两种实验。

## 复现

在仓库根目录用项目 Python 环境执行。下列 out 是文件输出目录，blender 指向 Blender 5.2.4 LTS 可执行文件。

    export PYTHONPATH="$PWD/src"
    python -m mower_pov cases run scenarios/suites/yard-autonomy-v4.json --policy challenge-v2 --out "$out/numeric" --timeout-s 550
    python scripts/measure_yard_variants.py --run "$out/numeric" --output "$out/same-obstacle.json"
    python scripts/product_minimap.py --run "$out/numeric" --case-id U07-yard-autonomy --output "$out/minimap.mkv"
    python scripts/render_product_raw.py --run "$out/numeric" --case-id U07-yard-autonomy --output "$out/delivery" --scratch "$out/frames" --stage render --gpus 0 --blender "$blender"
    python scripts/render_product_raw.py --run "$out/numeric" --case-id U07-yard-autonomy --output "$out/delivery" --scratch "$out/frames" --stage encode --hud "$out/minimap.mkv"

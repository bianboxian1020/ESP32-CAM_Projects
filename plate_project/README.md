# 车牌识别

基于 ESP32-CAM 的实时车牌定位与字符识别系统。

## 功能

- YOLOv5 车牌定位检测
- CRNN 车牌字符识别 (省份 + 字母数字)
- 车牌颜色识别
- 双版本: main.py (YOLOv5+CRNN) / versions/main_v2_hyperlpr.py (HyperLPR)

## 模型

| 文件 | 用途 |
|------|------|
| models/plate_detect.pt | YOLOv5 车牌检测 |
| models/plate_rec_color.pth | CRNN 字符识别 |

## 参考项目

- [we0091234/Chinese_license_plate_detection_recognition](https://github.com/we0091234/Chinese_license_plate_detection_recognition)
- [HyperLPR](https://github.com/szad670401/HyperLPR)

## 训练

训练代码位于 train/crnn_recognition/

## 运行

`
conda activate tf
cd plate_project
python main.py
`

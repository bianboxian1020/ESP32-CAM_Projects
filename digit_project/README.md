# 手写数字识别

基于 ESP32-CAM 的实时手写数字识别系统。

## 功能

- ESP32-CAM 实时视频流采集
- 绿框 ROI 区域手写数字识别 (0-9)
- 闪光灯自动/手动控制
- 预处理调试 (debug_roi.png / debug_28x28.png)

## 模型

- cnn_mnist.h5: TensorFlow/Keras CNN 模型
- 训练脚本: train/train_cnn.py

## 预处理管线

灰度 -> 高斯降噪 -> CLAHE 对比度增强 -> 自适应阈值 -> 形态学清理 -> 缩放居中

## 运行

`
conda activate tf
cd digit_project
python main.py
`

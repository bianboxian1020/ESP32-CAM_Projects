# 人脸识别

基于 ESP32-CAM 的人脸检测与身份识别系统。

## 功能

- dlib 人脸检测 + 128维嵌入特征提取
- PyTorch 神经网络分类器 (主) + SVM 分类器 (备用)
- 支持多人同时识别
- 人员注册/删除管理
- 支持电脑摄像头和 ESP32-CAM 双模式

## 模型文件

| 文件 | 用途 | 大小 |
|------|------|------|
| shape_predictor_68_face_landmarks.dat | dlib 人脸关键点 | ~100MB |
| dlib_face_recognition_resnet_model_v1.dat | dlib 人脸识别 | ~22MB |
| face_nn_classifier.pt | PyTorch NN 分类器 | ~316KB |
| face_classifier.pkl | SVM 分类器(备用) | ~4KB |

## 训练流程

1. 将人员照片放入 data/train/<姓名>/ 目录
2. 运行 prepare_data.py 提取嵌入向量
3. 运行 train_nn.py 训练神经网络分类器

## 运行

`
conda activate tf
cd face_project
python main.py
`

# ESP32-CAM AI 视觉识别系统

基于 ESP32-CAM 摄像头模块的三个 AI 视觉识别项目。

## 项目概览

| 项目 | 目录 | 功能 | 模型 |
|------|------|------|------|
| 手写数字识别 | digit_project/ | 实时识别手写数字 0-9 | CNN (MNIST) |
| 人脸识别 | face_project/ | 人脸检测 + 身份识别 | dlib + PyTorch NN |
| 车牌识别 | plate_project/ | 车牌定位 + 字符识别 | YOLOv5 + CRNN |

## 硬件要求

- ESP32-CAM 开发板
- USB-TTL 烧录器
- 电脑(运行上位机)

## 软件环境

- Python 3.11
- Conda 环境: tf
- 依赖安装: pip install -r requirements.txt

## ESP32 固件

将 boot.py 烧录到 ESP32-CAM 的 MicroPython 环境中,配置好 WiFi 后上电自动运行。

- 视频流: TCP 端口 9090
- 闪光灯控制: UDP 端口 9091

## 项目结构

`
CAM/
├── boot.py                    ESP32 固件
├── requirements.txt           共享依赖
├── .gitignore
├── digit_project/             手写数字识别
├── face_project/              人脸识别
└── plate_project/             车牌识别
`

## 使用方式

1. ESP32-CAM 上电,等待 WiFi 连接
2. 激活 conda 环境: conda activate tf
3. 进入对应项目目录,运行 python main.py

# PC 端 — ESP32-CAM 手写数字实时识别系统
# 协议：TCP 接收帧，画面中心固定识别框 + 手动点击识别

import io
import logging
import os
import socket
import sys
import time

import cv2
import numpy as np
import tensorflow as tf
from PIL import Image
from PySide6.QtCore import QSettings, Qt, QThread, QTimer, Signal
from PySide6.QtGui import QIcon, QImage, QPixmap
from PySide6.QtWidgets import (

    QApplication,
    QComboBox,
    QGroupBox,
    QHBoxLayout,
    QLabel,
    QLineEdit,
    QMessageBox,
    QPushButton,
    QVBoxLayout,
    QWidget,
)
BASE_DIR = os.path.dirname(os.path.abspath(__file__))

logging.basicConfig(
    level=logging.INFO, format="%(asctime)s [%(levelname)s] %(name)s: %(message)s"
)
logger = logging.getLogger(__name__)

CAPTURE_IMAGE_DATA = None
CTRL_PORT = 9091
VIDEO_PORT = 9090
FRAME_W, FRAME_H = 480, 320

# 画面中心的固定识别框（HVGA 480x320 中心区域）
ROI_X, ROI_Y = 120, 60
ROI_W, ROI_H = 240, 200


def recvall(sock, n):
    buf = bytearray(n)
    view = memoryview(buf)
    while view:
        got = sock.recv_into(view)
        if got == 0:
            raise ConnectionError("TCP disconnected")
        view = view[got:]
    return bytes(buf)


class CaptureThread(QThread):
    result_ready = Signal(str)
    esp32_ip_ready = Signal(str)

    def __init__(self, listen_ip, listen_port):
        super().__init__()
        self.listen_ip = listen_ip
        self.listen_port = listen_port
        self.run_flag = True
        self.tcp_client = None
        self.server_sock = None
        self.latest_frame = None  # 最近一帧（共享给识别用）

        try:
            self.model = tf.keras.models.load_model("cnn_mnist.h5")
            logger.info("CNN 模型加载成功")
            dummy = np.zeros((1, 28, 28, 1), dtype="float32")
            self.model.predict(dummy, verbose=0)
        except Exception:
            logger.error("模型加载失败", exc_info=True)
            self.model = None

    def run(self):
        global CAPTURE_IMAGE_DATA

        self.server_sock = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
        self.server_sock.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
        self.server_sock.bind((self.listen_ip, self.listen_port))
        self.server_sock.settimeout(1.0)
        self.server_sock.listen(1)
        logger.info(f"TCP server listening on {self.listen_ip}:{self.listen_port}")

        while self.run_flag:
            try:
                self.tcp_client, addr = self.server_sock.accept()
                self.tcp_client.settimeout(5.0)
                logger.info(f"ESP32 connected: {addr}")
                self.esp32_ip_ready.emit(addr[0])
            except socket.timeout:
                continue
            except Exception:
                if self.run_flag:
                    time.sleep(0.5)
                continue

            while self.run_flag:
                try:
                    header = recvall(self.tcp_client, 4)
                    frame_len = int.from_bytes(header, "big")
                    if frame_len <= 0 or frame_len > 100000:
                        continue

                    jpeg_data = recvall(self.tcp_client, frame_len)
                    image = Image.open(io.BytesIO(jpeg_data))
                    img = np.asarray(image)
                    self.latest_frame = img.copy()  # 存原始帧供识别用
                    display_img = img.copy()

                    # 画固定识别框
                    cv2.rectangle(display_img, (ROI_X, ROI_Y),
                                  (ROI_X + ROI_W, ROI_Y + ROI_H), (0, 255, 0), 2)
                    cv2.putText(display_img, "Put digit here", (ROI_X + 5, ROI_Y - 8),
                                cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 255, 0), 1)


                    temp_image = QImage(
                        display_img.flatten(), FRAME_W, FRAME_H, QImage.Format_RGB888
                    )
                    CAPTURE_IMAGE_DATA = QPixmap.fromImage(temp_image)

                except (ConnectionError, OSError) as e:
                    logger.warning(f"TCP 断开: {e}")
                    try:
                        self.tcp_client.close()
                    except Exception:
                        pass
                    self.tcp_client = None
                    break
                except Exception:
                    logger.error("帧处理失败", exc_info=True)

    def recognize(self, img):
            if self.model is None:
                self.result_ready.emit("模型未加载")
                return

            try:
                roi = img[ROI_Y:ROI_Y + ROI_H, ROI_X:ROI_X + ROI_W]

                cv2.imwrite(os.path.join(BASE_DIR, "debug_roi.png"),
                            cv2.cvtColor(roi, cv2.COLOR_RGB2BGR))

                gray = cv2.cvtColor(roi, cv2.COLOR_RGB2GRAY)

                # 1. light Gaussian blur
                blurred = cv2.GaussianBlur(gray, (3, 3), 0)

                # 2. CLAHE contrast enhancement
                clahe = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8, 8))
                enhanced = clahe.apply(blurred)

                # 3. OTSU binary inverse (black bg, white digit)
                _, thresh = cv2.threshold(
                    enhanced, 0, 255, cv2.THRESH_BINARY_INV + cv2.THRESH_OTSU
                )

                # 4. light close to connect broken strokes only
                kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2, 2))
                cleaned = cv2.morphologyEx(thresh, cv2.MORPH_CLOSE, kernel)

                # 5. scale to 24x24, pad to 28x28
                h, w = cleaned.shape
                target = 24
                scale = target / max(w, h)
                nw, nh = max(int(w * scale), 1), max(int(h * scale), 1)

                # INTER_NEAREST for sharp edges on binary image
                digit_rs = cv2.resize(cleaned, (nw, nh), interpolation=cv2.INTER_NEAREST)

                pt = (28 - nh) // 2
                pb = 28 - nh - pt
                pl = (28 - nw) // 2
                pr = 28 - nw - pl
                resized = cv2.copyMakeBorder(
                    digit_rs, pt, pb, pl, pr, cv2.BORDER_CONSTANT, value=0
                )

                cv2.imwrite(os.path.join(BASE_DIR, "debug_28x28.png"), resized)

                # CNN predict
                input_img = resized.reshape(1, 28, 28, 1).astype("float32") / 255.0
                prediction = self.model.predict(input_img, verbose=0)

                confidence = float(np.max(prediction))
                digit = int(np.argmax(prediction))

                if confidence > 0.40:
                    self.result_ready.emit(
                        f"识别结果: {digit} ({confidence:.0%})"
                    )
                elif confidence > 0.20:
                    top2 = np.argsort(prediction[0])[-2:][::-1]
                    self.result_ready.emit(
                        f"不确定: {top2[0]} ({prediction[0][top2[0]]:.0%})"
                        f" 或 {top2[1]} ({prediction[0][top2[1]]:.0%})"
                    )
                else:
                    self.result_ready.emit("无法识别 (请调整光线/位置)")

            except Exception:
                logger.error("识别异常", exc_info=True)
                self.result_ready.emit("识别出错")
    def stop_run(self):
        self.run_flag = False
        try:
            if self.tcp_client:
                self.tcp_client.close()
            if self.server_sock:
                self.server_sock.close()
        except Exception:
            pass

class CaptureVideoWidget(QWidget):
    def __init__(self):
        super().__init__()
        layout = QHBoxLayout()
        self.video_label = QLabel("选择顶部的操作按钮...")
        self.video_label.setAlignment(Qt.AlignHCenter | Qt.AlignVCenter)
        self.video_label.setScaledContents(True)
        self.video_label.setMinimumSize(640, 480)
        layout.addWidget(self.video_label)
        self.setLayout(layout)


class VideoWindow(QWidget):

    def __init__(self):
        super().__init__()
        self.setWindowTitle("ESP32-CAM 手写数字识别")
        self.resize(900, 700)

        self.ctrl_sock = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
        self.esp32_ip = None  # auto-detect from ESP32 connection

        # --- 监听信息 ---
        ip_label = QLabel("本机 IP:")
        _, _, ips = socket.gethostbyname_ex(socket.gethostname())
        ips.insert(0, "0.0.0.0")
        self.combox = QComboBox()
        self.combox.addItems(ips)

        port_label = QLabel("端口:")
        self.port_edit = QLineEdit(str(VIDEO_PORT))

        g1 = QGroupBox("监听信息")
        g1.setFixedHeight(55)
        g1_layout = QHBoxLayout()
        g1_layout.addWidget(ip_label)
        g1_layout.addWidget(self.combox)
        g1_layout.addWidget(port_label)
        g1_layout.addWidget(self.port_edit)
        g1.setLayout(g1_layout)

        # --- 功能按钮 ---
        self.camera_btn = QPushButton("启动显示")
        self.camera_btn.clicked.connect(self.camera_open_close)



        self.light_on_btn = QPushButton("开灯")
        self.light_on_btn.clicked.connect(lambda: self._send_ctrl("LIGHT_ON"))

        self.light_off_btn = QPushButton("关灯")
        self.light_off_btn.clicked.connect(lambda: self._send_ctrl("LIGHT_OFF"))

        g2 = QGroupBox("功能")
        g2.setFixedHeight(55)
        g2_layout = QHBoxLayout()
        g2_layout.addWidget(self.camera_btn)
        g2_layout.addWidget(self.light_on_btn)
        g2_layout.addWidget(self.light_off_btn)
        g2.setLayout(g2_layout)

        # --- 识别结果 ---
        self.ai_label = QLabel("等待启动...")
        self.ai_label.setStyleSheet(
            "font-size: 42px; font-weight: bold; color: #E53935;"
            "background-color: #FFF9C4; border: 2px solid #FFC107;"
            "border-radius: 8px; padding: 12px; min-height: 60px;"
        )
        self.ai_label.setAlignment(Qt.AlignCenter)

        # --- 画面 ---
        self.capture_widget = CaptureVideoWidget()

        # --- 布局 ---
        top = QHBoxLayout()
        top.addWidget(g1)
        top.addWidget(g2)
        top.addStretch(1)

        v = QVBoxLayout()
        v.addLayout(top)
        v.addWidget(self.ai_label)
        v.addWidget(self.capture_widget)
        self.setLayout(v)

        self.timer = QTimer()
        self.recognize_timer = QTimer()
        self.recognize_timer.timeout.connect(self.do_recognize)
        self.timer.timeout.connect(self._show_frame)
        self.load_time = 0
        self.load_count = 0
        self.thread = None

        self._last_frame = None  # 保存最后一帧用于识别

    def _on_esp32_ip(self, ip):
        self.esp32_ip = ip
        print(f"ESP32 IP detected: {ip}")

    def _send_ctrl(self, cmd):
        if self.esp32_ip is None:
            print("ESP32 IP not detected yet")
            return
        try:
            self.ctrl_sock.sendto(cmd.encode(), (self.esp32_ip, CTRL_PORT))
            print(f"Sent {cmd} to {self.esp32_ip}")
        except Exception as e:
            print(f"Send {cmd} failed: {e}")

    def camera_open_close(self):
        if self.camera_btn.text() == "启动显示":
            ip = self.combox.currentText()
            try:
                port = int(self.port_edit.text())
            except ValueError:
                QMessageBox.about(self, "错误", "端口必须是数字")
                return

            self.thread = CaptureThread(ip, port)
            self.thread.result_ready.connect(self.ai_label.setText)
            self.thread.esp32_ip_ready.connect(self._on_esp32_ip)
            self.thread.daemon = True
            self.thread.start()
            self.timer.start(66)  # ~15 FPS
            self.recognize_timer.start(500)
            self.camera_btn.setText("关闭显示")
            self.ai_label.setText("将数字放入绿色框内，点击「识别」")
        else:
            self.camera_btn.setText("启动显示")
            self.timer.stop()
            self.recognize_timer.stop()
            self.capture_widget.video_label.clear()
            self.thread.stop_run()
            self.ai_label.setText("已停止")

    def _show_frame(self):
        if CAPTURE_IMAGE_DATA:
            self._last_frame = CAPTURE_IMAGE_DATA
            self.capture_widget.video_label.setPixmap(CAPTURE_IMAGE_DATA)
        else:
            if time.time() - self.load_time >= 1:
                self.load_time = time.time()
                self.load_count += 1
                self.capture_widget.video_label.setText(
                    f"等待摄像头...{self.load_count}"
                )

    def do_recognize(self):
        """点击识别按钮"""
        if self.thread is None or self.thread.latest_frame is None:
            self.ai_label.setText("请先启动摄像头")
            return

        img = self.thread.latest_frame.copy()
        self.ai_label.setText("识别中...")
        self.ai_label.repaint()  # 立刻刷新 UI
        self.thread.recognize(img)



    def closeEvent(self, event):
        self.ctrl_sock.close()
        event.accept()


if __name__ == "__main__":
    app = QApplication(sys.argv)
    win = VideoWindow()
    win.show()
    app.exec()

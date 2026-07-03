# -*- coding: utf-8 -*-
"""ESP32-CAM 车牌识别 v4 - HyperLPR"""
import io, os, socket, time, sys
import cv2, numpy as np
from PySide6.QtCore import QThread, Signal, QTimer, Qt
from PySide6.QtGui import QImage, QPixmap
from PySide6.QtWidgets import (QApplication, QLabel, QPushButton,
    QVBoxLayout, QHBoxLayout, QWidget)
import hyperlpr

VIDEO_PORT = 9090

def recvall(sock, n):
    buf = bytearray(n); view = memoryview(buf)
    while view:
        got = sock.recv_into(view)
        if got == 0: raise ConnectionError()
        view = view[got:]
    return bytes(buf)

class CaptureThread(QThread):
    result_ready = Signal(str)
    def __init__(self):
        super().__init__()
        self.run_flag = True
        self.latest_frame = None
        self.recognize_flag = False
        print('HyperLPR ready')
    
    def run(self):
        sock = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
        sock.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
        sock.bind(('0.0.0.0', VIDEO_PORT)); sock.listen(1)
        print(f'Waiting ESP32-CAM :{VIDEO_PORT}...')
        conn, addr = sock.accept(); print(f'Connected: {addr}')
        
        while self.run_flag:
            try:
                header = recvall(conn, 4)
                size = int.from_bytes(header, 'big')
                data = recvall(conn, size)
                frame = cv2.imdecode(np.frombuffer(data, dtype=np.uint8), cv2.IMREAD_COLOR)
                if frame is None: continue
                self.latest_frame = frame.copy()
                
                if self.recognize_flag:
                    self.recognize_flag = False
                    result = hyperlpr.HyperLPR_plate_recognition(frame)
                    if result:
                        plate_text = result[0][0]
                        conf = result[0][1]
                        self.result_ready.emit(f'{plate_text} ({conf:.0%})')
                    else:
                        self.result_ready.emit('未检测到车牌')
            except (ConnectionError, OSError):
                print('Connection lost'); break
            except Exception as e:
                print(f'Error: {e}')
        conn.close(); sock.close()
    def stop(self): self.run_flag = False

class MainWindow(QWidget):
    def __init__(self):
        super().__init__()
        self.setWindowTitle('ESP32-CAM 车牌识别 (HyperLPR)')
        self.resize(600, 480)
        self.video_label = QLabel(); self.video_label.setMinimumSize(480, 320)
        self.video_label.setStyleSheet('background: black;'); self.video_label.setAlignment(Qt.AlignCenter)
        self.result_label = QLabel('等待识别...')
        self.result_label.setStyleSheet('font-size: 32px; font-weight: bold; color: #00aa00;'); self.result_label.setAlignment(Qt.AlignCenter)
        self.recog_btn = QPushButton('识别车牌'); self.recog_btn.setStyleSheet('font-size: 20px; padding: 12px;'); self.recog_btn.clicked.connect(self.on_recognize)
        self.auto_btn = QPushButton('连续识别'); self.auto_btn.setStyleSheet('font-size: 16px; padding: 8px;'); self.auto_btn.setCheckable(True)
        
        layout = QVBoxLayout(self); layout.addWidget(self.video_label, 1); layout.addWidget(self.result_label)
        bl = QHBoxLayout(); bl.addWidget(self.recog_btn); bl.addWidget(self.auto_btn); layout.addLayout(bl)
        
        self.thread = CaptureThread(); self.thread.result_ready.connect(self.on_result); self.thread.start()
        self.timer = QTimer(); self.timer.timeout.connect(self.update_frame); self.timer.start(33)
        self.auto_timer = QTimer(); self.auto_timer.timeout.connect(self.on_recognize)
        self.auto_btn.toggled.connect(lambda c: self.auto_timer.start(800) if c else self.auto_timer.stop())
    
    def update_frame(self):
        if self.thread.latest_frame is not None:
            frame = self.thread.latest_frame.copy()
            h, w, ch = frame.shape
            img = QImage(frame.data, w, h, w*ch, QImage.Format_BGR888)
            self.video_label.setPixmap(QPixmap.fromImage(img).scaled(self.video_label.size(), Qt.KeepAspectRatio, Qt.SmoothTransformation))
    
    def on_recognize(self):
        if self.thread.run_flag: self.thread.recognize_flag = True
    def on_result(self, text): self.result_label.setText(text)
    def closeEvent(self, event):
        self.thread.stop(); self.timer.stop(); self.auto_timer.stop(); self.thread.wait(2000); event.accept()

if __name__ == '__main__':
    app = QApplication(sys.argv); win = MainWindow(); win.show(); sys.exit(app.exec())

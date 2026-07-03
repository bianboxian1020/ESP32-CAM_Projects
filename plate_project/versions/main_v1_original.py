# -*- coding: utf-8 -*-
"""ESP32-CAM 车牌识别 v3 - 带标注功能"""
import io, os, socket, time, sys
import cv2, numpy as np
from PySide6.QtCore import QThread, Signal, QTimer, Qt
from PySide6.QtGui import QImage, QPixmap
from PySide6.QtWidgets import (QApplication, QLabel, QPushButton,
    QVBoxLayout, QHBoxLayout, QWidget, QLineEdit)
import torch, torch.nn as nn

VIDEO_PORT = 9090
DEBUG_DIR = 'debug_captures'
LABEL_FILE = 'labels.txt'

provinces = ['皖','沪','津','渝','冀','晋','蒙','辽','吉','黑','苏','浙','京','闽','赣','鲁','豫','鄂','湘','粤','桂','琼','川','贵','云','藏','陕','甘','青','宁','新']
letters = list('ABCDEFGHIJKLMNOPQRSTUVWXYZ')
digits = list('0123456789')
all_chars = provinces + letters + digits

class PlateCNN(nn.Module):
    def __init__(self):
        super().__init__()
        self.backbone = nn.Sequential(
            nn.Conv2d(1,32,3,padding=1), nn.BatchNorm2d(32), nn.ReLU(True), nn.MaxPool2d(2,2),
            nn.Conv2d(32,64,3,padding=1), nn.BatchNorm2d(64), nn.ReLU(True), nn.MaxPool2d(2,2),
            nn.Conv2d(64,128,3,padding=1), nn.BatchNorm2d(128), nn.ReLU(True), nn.MaxPool2d(2,2),
            nn.Conv2d(128,256,3,padding=1), nn.BatchNorm2d(256), nn.ReLU(True), nn.MaxPool2d(2,2),
            nn.Conv2d(256,256,3,padding=1), nn.BatchNorm2d(256), nn.ReLU(True),
            nn.AdaptiveAvgPool2d((1,1)),
        )
        self.heads = nn.ModuleList([nn.Linear(256, 67) for _ in range(7)])
    def forward(self, x):
        f = self.backbone(x).flatten(1)
        return torch.stack([h(f).argmax(1) for h in self.heads], dim=1)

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
        self.last_ts = ''
        from ultralytics import YOLO
        BASE = os.path.dirname(os.path.abspath(__file__))
        self.crnn = PlateCNN()
        self.crnn.load_state_dict(torch.load(os.path.join(BASE, '..', 'models', 'plate_crnn', 'best_ft.pt'), map_location='cpu', weights_only=True))
        self.crnn.eval()
        self.yolo = YOLO(os.path.join(BASE, '..', 'models', 'plate_detector', 'weights', 'best.pt'))
        os.makedirs(DEBUG_DIR, exist_ok=True)
        print('Models loaded')
    
    def recognize_plate(self, plate_img, ts):
        gray = cv2.cvtColor(plate_img, cv2.COLOR_BGR2GRAY)
        cv2.imwrite(f'{DEBUG_DIR}/{ts}_plate_raw.jpg', gray)
        gray = cv2.resize(gray, (256, 64)).astype(np.float32)/255.0
        gray = (gray - 0.5) / 0.5
        t = torch.from_numpy(gray).unsqueeze(0).unsqueeze(0)
        with torch.no_grad(): preds = self.crnn(t)[0]
        result = ''.join(all_chars[p.item()] for p in preds)
        if len(result) == 7: result = result[0] + result[1] + chr(183) + result[2:]
        return result
    
    def run(self):
        sock = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
        sock.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
        sock.bind(('0.0.0.0', VIDEO_PORT)); sock.listen(1)
        print(f'Waiting ESP32-CAM on :{VIDEO_PORT}...')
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
                    self.last_ts = time.strftime('%Y%m%d_%H%M%S')
                    ts = self.last_ts
                    cv2.imwrite(f'{DEBUG_DIR}/{ts}_raw.jpg', frame)
                    results = self.yolo(frame, verbose=False)
                    best_plate, best_box = None, None
                    for box in results[0].boxes:
                        x1,y1,x2,y2 = map(int, box.xyxy[0])
                        cv2.rectangle(frame, (x1,y1), (x2,y2), (0,255,0), 2)
                        crop = frame[y1:y2, x1:x2]
                        if crop.size > 0: best_plate, best_box = crop, (x1,y1,x2,y2)
                    if best_plate is not None:
                        plate_text = self.recognize_plate(best_plate, ts)
                        self.result_ready.emit(plate_text)
                        cv2.putText(frame, plate_text, (best_box[0], best_box[1]-10), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0,255,0), 2)
                        cv2.imwrite(f'{DEBUG_DIR}/{ts}_plate_crop.jpg', best_plate)
                    else: self.result_ready.emit('NO PLATE')
                    cv2.imwrite(f'{DEBUG_DIR}/{ts}_annotated.jpg', frame)
            except (ConnectionError, OSError): print('Connection lost'); break
            except Exception as e: print(f'Error: {e}')
        conn.close(); sock.close()
    def stop(self): self.run_flag = False

class MainWindow(QWidget):
    def __init__(self):
        super().__init__()
        self.setWindowTitle('ESP32-CAM 车牌识别 v3')
        self.resize(700, 650)
        self.video_label = QLabel(); self.video_label.setMinimumSize(480, 320)
        self.video_label.setStyleSheet('background: black;'); self.video_label.setAlignment(Qt.AlignCenter)
        self.result_label = QLabel('等待识别...')
        self.result_label.setStyleSheet('font-size: 28px; font-weight: bold; color: #00aa00;'); self.result_label.setAlignment(Qt.AlignCenter)
        self.recog_btn = QPushButton('识别车牌'); self.recog_btn.setStyleSheet('font-size: 18px; padding: 10px;'); self.recog_btn.clicked.connect(self.on_recognize)
        self.auto_btn = QPushButton('实时检测'); self.auto_btn.setStyleSheet('font-size: 16px; padding: 8px;'); self.auto_btn.setCheckable(True)
        self.label_input = QLineEdit(); self.label_input.setPlaceholderText('输入正确车牌，如: 陕A7369K')
        self.label_input.setStyleSheet('font-size: 18px; padding: 8px;'); self.label_input.returnPressed.connect(self.on_save_label)
        self.save_btn = QPushButton('确认标注'); self.save_btn.setStyleSheet('font-size: 16px; padding: 8px; background: #ff6600; color: white;'); self.save_btn.clicked.connect(self.on_save_label)
        self.count_label = QLabel('已标注: 0 条')
        
        layout = QVBoxLayout(self); layout.addWidget(self.video_label, 1); layout.addWidget(self.result_label)
        il = QHBoxLayout(); il.addWidget(QLabel('正确车牌:'), 0); il.addWidget(self.label_input, 1); il.addWidget(self.save_btn, 0)
        layout.addLayout(il); layout.addWidget(self.count_label)
        bl = QHBoxLayout(); bl.addWidget(self.recog_btn); bl.addWidget(self.auto_btn); layout.addLayout(bl)
        
        self.capture_thread = CaptureThread(); self.capture_thread.result_ready.connect(self.on_result); self.capture_thread.start()
        self.timer = QTimer(); self.timer.timeout.connect(self.update_frame); self.timer.start(33)
        self.auto_timer = QTimer(); self.auto_timer.timeout.connect(self.on_recognize)
        self.auto_btn.toggled.connect(lambda c: self.auto_timer.start(500) if c else self.auto_timer.stop())
        self.update_count()
    
    def update_count(self):
        if os.path.exists(LABEL_FILE):
            c = len([l for l in open(LABEL_FILE, encoding='utf-8').readlines() if l.strip()])
            self.count_label.setText(f'已标注: {c} 条')
    
    def update_frame(self):
        if self.capture_thread.latest_frame is not None:
            frame = self.capture_thread.latest_frame.copy()
            h, w, ch = frame.shape
            img = QImage(frame.data, w, h, w*ch, QImage.Format_BGR888)
            self.video_label.setPixmap(QPixmap.fromImage(img).scaled(self.video_label.size(), Qt.KeepAspectRatio, Qt.SmoothTransformation))
    
    def on_recognize(self):
        if self.capture_thread.run_flag: self.capture_thread.recognize_flag = True
    
    def on_result(self, text): self.result_label.setText(f'识别: {text}')
    
    def on_save_label(self):
        text = self.label_input.text().strip()
        if not text or len(text) < 6: self.result_label.setText('请输入完整车牌号！'); return
        with open(LABEL_FILE, 'a', encoding='utf-8') as f: f.write(f'{self.capture_thread.last_ts}\t{text}\n')
        self.label_input.clear(); self.update_count()
        self.result_label.setText(f'已保存: {text}')
    
    def closeEvent(self, event):
        self.capture_thread.stop(); self.timer.stop(); self.auto_timer.stop(); self.capture_thread.wait(2000); event.accept()

if __name__ == '__main__':
    app = QApplication(sys.argv); win = MainWindow(); win.show(); sys.exit(app.exec())



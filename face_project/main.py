import os, sys, io, socket
import cv2, numpy as np
from PIL import Image, ImageDraw, ImageFont
from face_engine import register_face, recognize_faces, get_known_names, delete_person, face_db, EMBEDDINGS_FILE
from PySide6.QtCore import QThread, Signal, QTimer, Qt
from PySide6.QtGui import QImage, QPixmap
from PySide6.QtWidgets import (QApplication, QLabel, QPushButton, QVBoxLayout, QHBoxLayout,
    QWidget, QLineEdit, QListWidget, QMessageBox, QGroupBox, QFileDialog)

VIDEO_PORT = 9090
FONT_PATH = r"D:\production\PythonProject\CAM\plate_project\reference\fonts\platech.ttf"

def cv2ImgAddText(img, text, left, top, color=(0,255,0), size=22):
    if isinstance(img, np.ndarray):
        img = Image.fromarray(cv2.cvtColor(img, cv2.COLOR_BGR2RGB))
    draw = ImageDraw.Draw(img)
    font = ImageFont.truetype(FONT_PATH, size, encoding="utf-8")
    draw.text((left, top), text, color, font=font)
    return cv2.cvtColor(np.asarray(img), cv2.COLOR_RGB2BGR)

def recvall(sock, n):
    buf = bytearray(n); view = memoryview(buf)
    while view:
        got = sock.recv_into(view)
        if got == 0: raise ConnectionError()
        view = view[got:]
    return bytes(buf)

class CaptureThread(QThread):
    faces_ready = Signal(list)
    frame_ready = Signal(object)
    def __init__(self):
        super().__init__()
        self.run_flag = True
        self.recognize_mode = True
        self.register_name = ""
        self.capture_register = False
        self.use_esp32 = False
        self.cap = None
        self._frame_count = 0
    def run(self):
        if self.use_esp32:
            self._run_esp32()
        else:
            self._run_webcam()
    def _run_webcam(self):
        self.cap = cv2.VideoCapture(0)
        if not self.cap.isOpened():
            print("Camera not found!")
            return
        print("Using laptop camera")
        while self.run_flag:
            ret, frame = self.cap.read()
            if not ret: continue
            self.frame_ready.emit(frame.copy())
            if self.capture_register and self.register_name:
                self.capture_register = False
                ok, msg = register_face(frame, self.register_name)
                print(f"Register: {msg}")
            elif self.recognize_mode and self._frame_count % 5 == 0:
                results = recognize_faces(frame, threshold=0.45)
                if results:
                    self.faces_ready.emit(results)
            self._frame_count += 1
            self.msleep(10)
        self.cap.release()
    def _run_esp32(self):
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
                self.frame_ready.emit(frame.copy())
                if self.capture_register and self.register_name:
                    self.capture_register = False
                    ok, msg = register_face(frame, self.register_name)
                    print(f"Register: {msg}")
                elif self.recognize_mode and self._frame_count % 5 == 0:
                    results = recognize_faces(frame, threshold=0.45)
                    if results:
                        self.faces_ready.emit(results)
                self._frame_count += 1
            except (ConnectionError, OSError):
                print('Connection lost'); break
            except Exception as e:
                print(f'Error: {e}')
        conn.close(); sock.close()
    def stop(self): self.run_flag = False
    def switch_to_esp32(self):
        self.run_flag = False
        self.wait(2000)
        self.run_flag = True
        self.use_esp32 = True
        self.start()

class MainWindow(QWidget):
    def __init__(self):
        super().__init__()
        self.setWindowTitle('ESP32-CAM \u4eba\u8138\u8bc6\u522b\u7cfb\u7edf')
        self.resize(1000, 650)
        self.last_results = []
        self.latest_frame = None

        # Video area
        self.video_label = QLabel()
        self.video_label.setMinimumSize(480, 320)
        self.video_label.setStyleSheet('background: black;')
        self.video_label.setAlignment(Qt.AlignCenter)

        # Status
        self.status_label = QLabel('\u7b49\u5f85\u8fde\u63a5...')
        self.status_label.setStyleSheet('font-size: 16px; color: #aaa;')
        self.status_label.setAlignment(Qt.AlignCenter)

        # Register group
        reg_group = QGroupBox('注册人脸 (先输名字→上传/拍照)')
        reg_layout = QVBoxLayout()
        self.name_input = QLineEdit()
        self.name_input.setPlaceholderText('输入姓名')
        self.name_input.setStyleSheet('font-size: 16px; padding: 6px;')
        reg_layout.addWidget(self.name_input)
        btn_row2 = QHBoxLayout()
        self.reg_btn = QPushButton('撮像注册')
        self.reg_btn.setStyleSheet('font-size: 15px; padding: 8px 12px;')
        self.reg_btn.clicked.connect(self.on_register)
        btn_row2.addWidget(self.reg_btn)
        self.upload_btn = QPushButton('上传照片注册')
        self.upload_btn.setStyleSheet('font-size: 15px; padding: 8px 12px;')
        self.upload_btn.clicked.connect(self.on_upload_register)
        btn_row2.addWidget(self.upload_btn)
        reg_layout.addLayout(btn_row2)
        reg_group.setLayout(reg_layout)

        # People list
        list_group = QGroupBox('\u5df2\u6ce8\u518c\u4eba\u5458')
        list_layout = QVBoxLayout()
        self.people_list = QListWidget()
        self.people_list.setStyleSheet('font-size: 14px;')
        self.delete_btn = QPushButton('\u5220\u9664\u9009\u4e2d')
        self.delete_btn.setStyleSheet('font-size: 14px; padding: 6px;')
        self.delete_btn.clicked.connect(self.on_delete)
        list_layout.addWidget(self.people_list)
        list_layout.addWidget(self.delete_btn)
        list_group.setLayout(list_layout)

        # Right panel
        right = QVBoxLayout()
        right.addWidget(reg_group)
        right.addWidget(list_group)
        right.addStretch()

        # Main layout
        main_layout = QHBoxLayout(self)
        left_layout = QVBoxLayout()
        left_layout.addWidget(self.video_label, 1)
        left_layout.addWidget(self.status_label)
        self.auto_btn = QPushButton('\u8fde\u7eed\u8bc6\u522b (\u5df2\u5f00\u542f)')
        self.auto_btn.setStyleSheet('font-size: 14px; padding: 8px;')
        self.auto_btn.setCheckable(True)
        self.auto_btn.setChecked(True)
        self.auto_btn.toggled.connect(self.on_toggle_auto)
        left_layout.addWidget(self.auto_btn)
        btn_row3 = QHBoxLayout()
        self.cam_label = QLabel('摄像头: 本地')
        self.cam_label.setStyleSheet('font-size: 13px; color: #aaa;')
        btn_row3.addWidget(self.cam_label)
        btn_row3.addStretch()
        self.switch_btn = QPushButton('切换 ESP32-CAM')
        self.switch_btn.setStyleSheet('font-size: 13px; padding: 6px 12px;')
        self.switch_btn.clicked.connect(self.on_switch_cam)
        btn_row3.addWidget(self.switch_btn)
        left_layout.addLayout(btn_row3)
        main_layout.addLayout(left_layout, 3)
        main_layout.addLayout(right, 1)

        # Thread
        self.thread = CaptureThread()
        self.thread.frame_ready.connect(self.on_frame)
        self.thread.faces_ready.connect(self.on_faces)
        self.thread.start()

        self.timer = QTimer()
        self.timer.timeout.connect(self.refresh_ui)
        self.timer.start(50)

    def on_frame(self, frame):
        self.latest_frame = frame

    def on_faces(self, results):
        self.last_results = results

    def refresh_ui(self):
        if self.latest_frame is None: return
        frame = self.latest_frame.copy()
        names_seen = set()
        for r in self.last_results:
            x1, y1, x2, y2 = r['rect']
            name = r['name']
            if name != 'Unknown':
                names_seen.add(name)
            color = (0, 255, 0) if name != 'Unknown' else (0, 0, 255)
            cv2.rectangle(frame, (x1, y1), (x2, y2), color, 2)
            frame = cv2ImgAddText(frame, name, x1, max(y1-28, 5), color, 22)
        h, w, ch = frame.shape
        img = QImage(frame.data, w, h, w*ch, QImage.Format_BGR888)
        self.video_label.setPixmap(QPixmap.fromImage(img).scaled(
            self.video_label.size(), Qt.KeepAspectRatio, Qt.SmoothTransformation))
        if names_seen:
            self.status_label.setText(f'\u8bc6\u522b\u5230: {", ".join(sorted(names_seen))}')
        elif self.last_results:
            self.status_label.setText('\u68c0\u6d4b\u5230\u4eba\u8138\u4f46\u672a\u8bc6\u522b')
        else:
            self.status_label.setText('\u76d1\u63a7\u4e2d...')
        current = {self.people_list.item(i).text() for i in range(self.people_list.count())}
        known = set(get_known_names())
        if current != known:
            self.people_list.clear()
            for name in sorted(known):
                self.people_list.addItem(name)

    def on_switch_cam(self):
        is_esp32 = self.thread.use_esp32
        if is_esp32:
            target = '本地摄像头'
        else:
            target = 'ESP32-CAM'
        reply = QMessageBox.question(self, '切换摄像头',
            f'切换到 {target}？',
            QMessageBox.Yes | QMessageBox.No)
        if reply == QMessageBox.Yes:
            self.thread.stop()
            self.thread.wait(3000)
            # Create new thread
            self.thread = CaptureThread()
            self.thread.use_esp32 = not is_esp32
            self.thread.frame_ready.connect(self.on_frame)
            self.thread.faces_ready.connect(self.on_faces)
            self.thread.start()
            if is_esp32:
                self.cam_label.setText('摄像头: 本地')
                self.switch_btn.setText('切换 ESP32-CAM')
            else:
                self.cam_label.setText('摄像头: ESP32-CAM')
                self.switch_btn.setText('切换本地摄像头')

    def on_register(self):
        name = self.name_input.text().strip()
        if not name:
            QMessageBox.warning(self, '\u63d0\u793a', '\u8bf7\u8f93\u5165\u59d3\u540d')
            return
        self.thread.recognize_mode = False
        self.thread.register_name = name
        self.thread.capture_register = True
        self.thread.recognize_mode = True
        self.status_label.setText(f'\u5df2\u6ce8\u518c: {name}')

    def on_toggle_auto(self, checked):
        self.thread.recognize_mode = checked
        self.auto_btn.setText('\u8fde\u7eed\u8bc6\u522b (\u5df2\u5f00\u542f)' if checked else '\u8fde\u7eed\u8bc6\u522b (\u5df2\u6682\u505c)')

    def on_upload_register(self):
        path, _ = QFileDialog.getOpenFileName(
            self, '选择照片', '', '图片 (*.jpg *.jpeg *.png *.bmp)')
        if not path: return
        name = self.name_input.text().strip()
        if not name:
            QMessageBox.warning(self, '提示', '请先输入姓名')
            return
        img = cv2.imread(path)
        if img is None:
            QMessageBox.warning(self, '提示', '无法读取图片')
            return
        ok, msg = register_face(img, name)
        if ok:
            self.status_label.setText(f'已注册: {name} (上传)')
            QMessageBox.information(self, '成功', msg)
        else:
            QMessageBox.warning(self, '失败', msg)

    def on_delete(self):
        item = self.people_list.currentItem()
        if not item:
            QMessageBox.warning(self, '提示', '请先选中要删除的人员')
            return
        name = item.text()
        reply = QMessageBox.question(self, '确认', f'确定删除 {name} ？',
            QMessageBox.Yes | QMessageBox.No)
        if reply == QMessageBox.Yes:
            ok = delete_person(name)
            if ok:
                self.people_list.clear()
                for n in sorted(get_known_names()):
                    self.people_list.addItem(n)
                self.status_label.setText(f'已删除: {name}')
            else:
                QMessageBox.warning(self, '失败', f'无法删除 {name}')


    def closeEvent(self, event):
        self.thread.stop()
        self.timer.stop()
        self.thread.wait(3000)
        event.accept()

if __name__ == '__main__':
    os.chdir(os.path.dirname(os.path.abspath(__file__)))
    app = QApplication(sys.argv)
    win = MainWindow()
    win.show()
    sys.exit(app.exec())
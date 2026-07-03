import io
import os
import socket
import sys
import time

import cv2
import numpy as np
from PIL import Image
from PySide6.QtCore import Qt, QThread, QTimer, Signal
from PySide6.QtGui import QImage, QPixmap
from PySide6.QtWidgets import (
    QApplication,
    QFileDialog,
    QGroupBox,
    QHBoxLayout,
    QLabel,
    QLineEdit,
    QListWidget,
    QMessageBox,
    QPushButton,
    QVBoxLayout,
    QWidget,
)


BASE_DIR = os.path.dirname(os.path.abspath(__file__))
DATA_DIR = os.path.join(BASE_DIR, "data")
FACE_DB_PATH = os.path.join(DATA_DIR, "face_db.npz")
VIDEO_PORT = 9090
FRAME_W, FRAME_H = 480, 320
FACE_SIZE = 128
RECOGNITION_INTERVAL = 0.5
RECOGNITION_THRESHOLD = 0.72


def recvall(sock, n):
    buf = bytearray(n)
    view = memoryview(buf)
    while view:
        got = sock.recv_into(view)
        if got == 0:
            raise ConnectionError("TCP disconnected")
        view = view[got:]
    return bytes(buf)


def ensure_data_dir():
    os.makedirs(DATA_DIR, exist_ok=True)


def load_face_detector():
    cascade_path = os.path.join(
        cv2.data.haarcascades, "haarcascade_frontalface_default.xml"
    )
    detector = cv2.CascadeClassifier(cascade_path)
    if detector.empty():
        raise RuntimeError("OpenCV face detector load failed")
    return detector


def detect_largest_face(detector, image_bgr):
    gray = cv2.cvtColor(image_bgr, cv2.COLOR_BGR2GRAY)
    gray = cv2.equalizeHist(gray)
    faces = detector.detectMultiScale(
        gray,
        scaleFactor=1.1,
        minNeighbors=5,
        minSize=(60, 60),
    )
    if len(faces) == 0:
        return None
    return max(faces, key=lambda face: face[2] * face[3])


def crop_face(image_bgr, face_rect):
    x, y, w, h = face_rect
    pad = int(max(w, h) * 0.18)
    x1 = max(x - pad, 0)
    y1 = max(y - pad, 0)
    x2 = min(x + w + pad, image_bgr.shape[1])
    y2 = min(y + h + pad, image_bgr.shape[0])
    return image_bgr[y1:y2, x1:x2]


def preprocess_face(face_bgr):
    gray = cv2.cvtColor(face_bgr, cv2.COLOR_BGR2GRAY)
    gray = cv2.equalizeHist(gray)
    return cv2.resize(gray, (FACE_SIZE, FACE_SIZE), interpolation=cv2.INTER_AREA)


def lbp_image(gray):
    center = gray[1:-1, 1:-1]
    code = np.zeros_like(center, dtype=np.uint8)
    neighbors = (
        gray[:-2, :-2],
        gray[:-2, 1:-1],
        gray[:-2, 2:],
        gray[1:-1, 2:],
        gray[2:, 2:],
        gray[2:, 1:-1],
        gray[2:, :-2],
        gray[1:-1, :-2],
    )
    for bit, neighbor in enumerate(neighbors):
        code |= ((neighbor >= center).astype(np.uint8) << bit)
    return code


def face_feature(face_bgr):
    gray = preprocess_face(face_bgr)
    lbp = lbp_image(gray)
    cells = 8
    cell_h = lbp.shape[0] // cells
    cell_w = lbp.shape[1] // cells
    features = []
    for row in range(cells):
        for col in range(cells):
            cell = lbp[
                row * cell_h : (row + 1) * cell_h,
                col * cell_w : (col + 1) * cell_w,
            ]
            hist, _ = np.histogram(cell, bins=256, range=(0, 256))
            hist = hist.astype(np.float32)
            hist /= hist.sum() + 1e-6
            features.append(hist)
    feature = np.concatenate(features).astype(np.float32)
    feature /= np.linalg.norm(feature) + 1e-6
    return feature


class FaceDatabase:
    def __init__(self):
        ensure_data_dir()
        self.names = []
        self.features = np.empty((0, 256 * 64), dtype=np.float32)
        self.load()

    def load(self):
        if not os.path.exists(FACE_DB_PATH):
            return
        data = np.load(FACE_DB_PATH, allow_pickle=True)
        self.names = data["names"].tolist()
        self.features = data["features"].astype(np.float32)

    def save(self):
        ensure_data_dir()
        np.savez(FACE_DB_PATH, names=np.array(self.names), features=self.features)

    def add(self, name, feature):
        self.names.append(name)
        self.features = np.vstack([self.features, feature.reshape(1, -1)])
        self.save()

    def clear(self):
        self.names = []
        self.features = np.empty((0, 256 * 64), dtype=np.float32)
        self.save()

    def recognize(self, feature):
        if not self.names:
            return "UNKNOWN", 0.0
        scores = self.features @ feature
        best_index = int(np.argmax(scores))
        best_score = float(scores[best_index])
        if best_score >= RECOGNITION_THRESHOLD:
            return self.names[best_index], best_score
        return "UNKNOWN", best_score


class Esp32StreamThread(QThread):
    frame_ready = Signal(object)
    status_ready = Signal(str)

    def __init__(self, listen_ip, listen_port):
        super().__init__()
        self.listen_ip = listen_ip
        self.listen_port = listen_port
        self.run_flag = True
        self.server_sock = None
        self.tcp_client = None

    def run(self):
        self.server_sock = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
        self.server_sock.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
        self.server_sock.bind((self.listen_ip, self.listen_port))
        self.server_sock.settimeout(1.0)
        self.server_sock.listen(1)
        self.status_ready.emit(f"Listening on {self.listen_ip}:{self.listen_port}")

        while self.run_flag:
            try:
                self.tcp_client, addr = self.server_sock.accept()
                self.tcp_client.settimeout(5.0)
                self.status_ready.emit(f"ESP32 connected: {addr[0]}")
            except socket.timeout:
                continue
            except OSError:
                break

            while self.run_flag:
                try:
                    header = recvall(self.tcp_client, 4)
                    frame_len = int.from_bytes(header, "big")
                    if frame_len <= 0 or frame_len > 200000:
                        continue
                    jpeg_data = recvall(self.tcp_client, frame_len)
                    image = Image.open(io.BytesIO(jpeg_data)).convert("RGB")
                    frame_rgb = np.asarray(image)
                    frame_bgr = cv2.cvtColor(frame_rgb, cv2.COLOR_RGB2BGR)
                    self.frame_ready.emit(frame_bgr)
                except (ConnectionError, OSError):
                    self.status_ready.emit("ESP32 disconnected")
                    try:
                        self.tcp_client.close()
                    except Exception:
                        pass
                    self.tcp_client = None
                    break

    def stop(self):
        self.run_flag = False
        try:
            if self.tcp_client:
                self.tcp_client.close()
            if self.server_sock:
                self.server_sock.close()
        except Exception:
            pass


class FaceEsp32Window(QWidget):
    def __init__(self):
        super().__init__()
        self.setWindowTitle("ESP32-CAM Face Recognition")
        self.resize(980, 720)

        self.detector = load_face_detector()
        self.database = FaceDatabase()
        self.stream_thread = None
        self.latest_frame = None
        self.latest_result = ("WAIT", 0.0)
        self.last_recognition_time = 0

        self.ip_edit = QLineEdit("0.0.0.0")
        self.port_edit = QLineEdit(str(VIDEO_PORT))
        self.name_edit = QLineEdit()
        self.name_edit.setPlaceholderText("Name")

        self.add_photo_btn = QPushButton("Add Face Photo")
        self.add_photo_btn.clicked.connect(self.add_face_photo)
        self.clear_btn = QPushButton("Clear DB")
        self.clear_btn.clicked.connect(self.clear_faces)
        self.camera_btn = QPushButton("Start ESP32 Stream")
        self.camera_btn.clicked.connect(self.toggle_stream)

        self.face_list = QListWidget()
        self.refresh_face_list()

        self.result_label = QLabel("Waiting")
        self.result_label.setAlignment(Qt.AlignCenter)
        self.result_label.setStyleSheet(
            "font-size: 34px; font-weight: bold; color: #1B5E20;"
            "background-color: #E8F5E9; border: 2px solid #66BB6A;"
            "border-radius: 8px; padding: 12px;"
        )

        self.video_label = QLabel("ESP32-CAM video")
        self.video_label.setAlignment(Qt.AlignCenter)
        self.video_label.setMinimumSize(720, 540)
        self.video_label.setStyleSheet("background-color: #111; color: white;")

        listen_box = QGroupBox("ESP32-CAM Stream")
        listen_layout = QHBoxLayout()
        listen_layout.addWidget(QLabel("IP"))
        listen_layout.addWidget(self.ip_edit)
        listen_layout.addWidget(QLabel("Port"))
        listen_layout.addWidget(self.port_edit)
        listen_layout.addWidget(self.camera_btn)
        listen_box.setLayout(listen_layout)

        enroll_box = QGroupBox("Face Enrollment")
        enroll_layout = QHBoxLayout()
        enroll_layout.addWidget(self.name_edit)
        enroll_layout.addWidget(self.add_photo_btn)
        enroll_layout.addWidget(self.clear_btn)
        enroll_box.setLayout(enroll_layout)

        side_layout = QVBoxLayout()
        side_layout.addWidget(listen_box)
        side_layout.addWidget(enroll_box)
        side_layout.addWidget(QLabel("Face DB"))
        side_layout.addWidget(self.face_list)

        main_layout = QHBoxLayout()
        main_layout.addWidget(self.video_label, 3)
        main_layout.addLayout(side_layout, 1)

        root_layout = QVBoxLayout()
        root_layout.addWidget(self.result_label)
        root_layout.addLayout(main_layout)
        self.setLayout(root_layout)

        self.ui_timer = QTimer()
        self.ui_timer.timeout.connect(self.update_display)

    def refresh_face_list(self):
        self.face_list.clear()
        for name in self.database.names:
            self.face_list.addItem(name)

    def add_face_photo(self):
        name = self.name_edit.text().strip()
        if not name:
            QMessageBox.warning(self, "Notice", "Please enter a name first.")
            return

        path, _ = QFileDialog.getOpenFileName(
            self,
            "Choose face photo",
            "",
            "Images (*.png *.jpg *.jpeg *.bmp)",
        )
        if not path:
            return

        data = np.fromfile(path, dtype=np.uint8)
        image = cv2.imdecode(data, cv2.IMREAD_COLOR)
        if image is None:
            QMessageBox.warning(self, "Error", "Image load failed.")
            return

        face_rect = detect_largest_face(self.detector, image)
        if face_rect is None:
            QMessageBox.warning(self, "Notice", "No face detected in this photo.")
            return

        face = crop_face(image, face_rect)
        self.database.add(name, face_feature(face))
        self.refresh_face_list()
        self.name_edit.clear()
        QMessageBox.information(self, "Done", f"Added: {name}")

    def clear_faces(self):
        self.database.clear()
        self.refresh_face_list()
        self.result_label.setText("Face DB cleared")

    def toggle_stream(self):
        if self.stream_thread is None:
            try:
                port = int(self.port_edit.text())
            except ValueError:
                QMessageBox.warning(self, "Error", "Port must be a number.")
                return
            self.stream_thread = Esp32StreamThread(self.ip_edit.text().strip(), port)
            self.stream_thread.frame_ready.connect(self.on_frame)
            self.stream_thread.status_ready.connect(self.result_label.setText)
            self.stream_thread.start()
            self.ui_timer.start(33)
            self.camera_btn.setText("Stop ESP32 Stream")
        else:
            self.ui_timer.stop()
            self.stream_thread.stop()
            self.stream_thread.wait(1000)
            self.stream_thread = None
            self.latest_frame = None
            self.camera_btn.setText("Start ESP32 Stream")
            self.video_label.clear()
            self.video_label.setText("ESP32-CAM video")
            self.result_label.setText("Stopped")

    def on_frame(self, frame_bgr):
        self.latest_frame = frame_bgr

    def update_display(self):
        if self.latest_frame is None:
            return

        frame = self.latest_frame.copy()
        face_rect = detect_largest_face(self.detector, frame)
        if face_rect is not None:
            x, y, w, h = face_rect
            now = time.time()
            if now - self.last_recognition_time >= RECOGNITION_INTERVAL:
                face = crop_face(frame, face_rect)
                feature = face_feature(face)
                self.latest_result = self.database.recognize(feature)
                self.last_recognition_time = now

            name, score = self.latest_result
            color = (0, 220, 0) if name != "UNKNOWN" else (0, 180, 255)
            cv2.rectangle(frame, (x, y), (x + w, y + h), color, 2)
            cv2.putText(
                frame,
                f"{name} {score:.2f}",
                (x, max(y - 10, 24)),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.75,
                color,
                2,
            )
            self.result_label.setText(f"{name}    score {score:.2f}")
        else:
            self.result_label.setText("No face detected")

        rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        h, w, ch = rgb.shape
        image = QImage(rgb.data, w, h, ch * w, QImage.Format_RGB888)
        pixmap = QPixmap.fromImage(image).scaled(
            self.video_label.size(), Qt.KeepAspectRatio, Qt.SmoothTransformation
        )
        self.video_label.setPixmap(pixmap)

    def closeEvent(self, event):
        if self.stream_thread is not None:
            self.stream_thread.stop()
            self.stream_thread.wait(1000)
        event.accept()


if __name__ == "__main__":
    app = QApplication(sys.argv)
    window = FaceEsp32Window()
    window.show()
    sys.exit(app.exec())

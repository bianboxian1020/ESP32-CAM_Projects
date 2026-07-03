# -*- coding: utf-8 -*-

"""ESP32-CAM 实时车牌识别 - YOLOv5+CRNN"""

import sys, os, io, socket, time, copy

import cv2, numpy as np, torch

from PIL import Image, ImageDraw, ImageFont

BASE_DIR = os.path.dirname(os.path.abspath(__file__))


sys.path.insert(0, os.path.join(BASE_DIR, "reference"))

from models.experimental import attempt_load

from utils.datasets import letterbox

from utils.general import check_img_size, non_max_suppression_face, scale_coords

from plate_recognition.plate_rec import get_plate_result, init_model

from plate_recognition.double_plate_split_merge import get_split_merge

from PySide6.QtCore import QThread, Signal, QTimer, Qt

from PySide6.QtGui import QImage, QPixmap

from PySide6.QtWidgets import (QApplication, QLabel, QPushButton, QVBoxLayout, QHBoxLayout, QWidget)



VIDEO_PORT = 9090

DETECT_MODEL = os.path.join(BASE_DIR, "models", "plate_detect.pt")

REC_MODEL = os.path.join(BASE_DIR, "models", "plate_rec_color.pth")

FONT_PATH = os.path.join(BASE_DIR, "reference", "fonts", "platech.ttf")

IMG_SIZE = 640

CONF_THRES = 0.3

IOU_THRES = 0.5



def cv2ImgAddText(img, text, left, top, textColor=(0,255,0), textSize=22):

    if isinstance(img, np.ndarray):

        img = Image.fromarray(cv2.cvtColor(img, cv2.COLOR_BGR2RGB))

    draw = ImageDraw.Draw(img)

    font = ImageFont.truetype(FONT_PATH, textSize, encoding="utf-8")

    draw.text((left, top), text, textColor, font=font)

    return cv2.cvtColor(np.asarray(img), cv2.COLOR_RGB2BGR)



def recvall(sock, n):

    buf = bytearray(n); view = memoryview(buf)

    while view:

        got = sock.recv_into(view)

        if got == 0: raise ConnectionError()

        view = view[got:]

    return bytes(buf)







def four_point_transform(image, pts):

    rect = pts.astype('float32')

    (tl, tr, br, bl) = rect

    widthA = np.sqrt(((br[0]-bl[0])**2)+((br[1]-bl[1])**2))

    widthB = np.sqrt(((tr[0]-tl[0])**2)+((tr[1]-tl[1])**2))

    maxWidth = max(int(widthA), int(widthB))

    heightA = np.sqrt(((tr[0]-br[0])**2)+((tr[1]-br[1])**2))

    heightB = np.sqrt(((tl[0]-bl[0])**2)+((tl[1]-bl[1])**2))

    maxHeight = max(int(heightA), int(heightB))

    dst_pts = np.array([[0,0],[maxWidth-1,0],[maxWidth-1,maxHeight-1],[0,maxHeight-1]], dtype="float32")

    M = cv2.getPerspectiveTransform(rect, dst_pts)

    return cv2.warpPerspective(image, M, (maxWidth, maxHeight))



def scale_coords_landmarks(img1_shape, coords, img0_shape, ratio_pad=None):

    if ratio_pad is None:

        gain = min(img1_shape[0]/img0_shape[0], img1_shape[1]/img0_shape[1])

        pad = (img1_shape[1]-img0_shape[1]*gain)/2, (img1_shape[0]-img0_shape[0]*gain)/2

    else:

        gain = ratio_pad[0][0]; pad = ratio_pad[1]

    coords[:,[0,2,4,6]] -= pad[0]

    coords[:,[1,3,5,7]] -= pad[1]

    coords[:,:8] /= gain

    for k in range(8): coords[:,k].clamp_(0, img0_shape[1 if k%2==0 else 0])

    return coords



def detect_plate(detect_model, rec_model, orgimg, device, img_size=640, is_color=True):

    dict_list = []

    img0 = copy.deepcopy(orgimg)

    h0, w0 = orgimg.shape[:2]

    r = img_size / max(h0, w0)

    if r != 1:

        interp = cv2.INTER_AREA if r < 1 else cv2.INTER_LINEAR

        img0 = cv2.resize(img0, (int(w0*r), int(h0*r)), interpolation=interp)

    imgsz = check_img_size(img_size, s=detect_model.stride.max())

    img = letterbox(img0, new_shape=imgsz)[0]

    img = img[:,:,::-1].transpose(2,0,1).copy()

    img = torch.from_numpy(img).to(device).float() / 255.0

    if img.ndimension() == 3: img = img.unsqueeze(0)

    pred = detect_model(img)[0]

    pred = non_max_suppression_face(pred, CONF_THRES, IOU_THRES)

    for i, det in enumerate(pred):

        if len(det):

            det[:,:4] = scale_coords(img.shape[2:], det[:,:4], orgimg.shape).round()

            det[:,5:13] = scale_coords_landmarks(img.shape[2:], det[:,5:13], orgimg.shape).round()

            for j in range(det.size()[0]):

                xyxy = det[j,:4].view(-1).tolist()

                conf = det[j,4].cpu().numpy()

                landmarks = det[j,5:13].view(-1).tolist()

                class_num = int(det[j,13].cpu().numpy())

                landmarks_np = np.zeros((4,2))

                for k in range(4):

                    landmarks_np[k] = np.array([landmarks[2*k], landmarks[2*k+1]])

                roi_img = four_point_transform(orgimg, landmarks_np)

                if class_num:

                    roi_img = get_split_merge(roi_img)

                if is_color:

                    plate_no, rec_prob, plate_color, color_conf = get_plate_result(roi_img, device, rec_model, is_color=True)

                else:

                    plate_no, rec_prob = get_plate_result(roi_img, device, rec_model, is_color=False)

                    plate_color = ""; color_conf = 0

                dict_list.append({

                    'rect': [int(xyxy[0]),int(xyxy[1]),int(xyxy[2]),int(xyxy[3])],

                    'plate_no': plate_no, 'rec_conf': rec_prob,

                    'plate_color': plate_color, 'color_conf': color_conf,

                    'detect_conf': float(conf), 'landmarks': landmarks_np.tolist(),

                })

    return dict_list



class CaptureThread(QThread):

    result_ready = Signal(list)

    def __init__(self):

        super().__init__()

        self.run_flag = True

        self.latest_frame = None

        self.recognize_flag = False

        self.detect_model = None

        self.rec_model = None

    def run(self):

        device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')

        print(f'Loading models ({device})...')

        self.detect_model = attempt_load(DETECT_MODEL, map_location=device)

        self.detect_model.eval()

        self.rec_model = init_model(device, REC_MODEL, is_color=True)

        print('OK')

        sock = socket.socket(socket.AF_INET, socket.SOCK_STREAM)

        sock.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)

        sock.bind(('0.0.0.0', VIDEO_PORT)); sock.listen(1)

        print(f'Waiting ESP32-CAM on port {VIDEO_PORT}...')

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

                    results = detect_plate(self.detect_model, self.rec_model, frame, device, IMG_SIZE, is_color=True)

                    self.result_ready.emit(results)

            except (ConnectionError, OSError):

                print('Connection lost'); break

            except Exception as e:

                print(f'Error: {e}')

        conn.close(); sock.close()

    def stop(self): self.run_flag = False



class MainWindow(QWidget):

    def __init__(self):

        super().__init__()

        self.setWindowTitle('ESP32-CAM 车牌识别系统')

        self.resize(900, 650)

        self.video_label = QLabel(); self.video_label.setMinimumSize(480, 320)

        self.video_label.setStyleSheet('background: black;'); self.video_label.setAlignment(Qt.AlignCenter)

        self.result_label = QLabel('等待识别...')

        self.result_label.setStyleSheet('font-size: 28px; font-weight: bold; color: #00cc00; padding: 8px;')

        self.result_label.setAlignment(Qt.AlignCenter)

        self.recog_btn = QPushButton('📷 识别车牌')

        self.recog_btn.setStyleSheet('font-size: 18px; padding: 12px 24px;')

        self.recog_btn.clicked.connect(self.on_recognize)

        self.auto_btn = QPushButton('🔄 连续识别')

        self.auto_btn.setStyleSheet('font-size: 16px; padding: 10px 16px;')

        self.auto_btn.setCheckable(True)

        layout = QVBoxLayout(self)

        layout.addWidget(self.video_label, 1)

        layout.addWidget(self.result_label)

        bl = QHBoxLayout(); bl.addWidget(self.recog_btn); bl.addWidget(self.auto_btn)

        layout.addLayout(bl)

        self.thread = CaptureThread(); self.thread.result_ready.connect(self.on_result); self.thread.start()

        self.timer = QTimer(); self.timer.timeout.connect(self.update_frame); self.timer.start(33)

        self.auto_timer = QTimer(); self.auto_timer.timeout.connect(self.on_recognize)

        self.auto_btn.toggled.connect(lambda c: self.auto_timer.start(1200) if c else self.auto_timer.stop())

        self.last_results = []

    def update_frame(self):

        if self.thread.latest_frame is not None:

            frame = self.thread.latest_frame.copy()

            for r in self.last_results:

                x1,y1,x2,y2 = r['rect']

                cv2.rectangle(frame, (x1,y1), (x2,y2), (0,255,0), 2)

                label = f'{r["plate_no"]}'

                if label:

                    frame = cv2ImgAddText(frame, label, x1, max(y1-28, 5), (0,255,0), 22)

            h,w,ch = frame.shape

            img = QImage(frame.data, w, h, w*ch, QImage.Format_BGR888)

            self.video_label.setPixmap(QPixmap.fromImage(img).scaled(self.video_label.size(), Qt.KeepAspectRatio, Qt.SmoothTransformation))

    def on_recognize(self):

        if self.thread.run_flag: self.thread.recognize_flag = True

    def on_result(self, results):

        self.last_results = results

        if results:

            lines = []

            for r in results:

                plate = r['plate_no']

                color = r.get('plate_color', '')

                conf = r.get('detect_conf', 0)

                lines.append(f'{plate}  [{color}]  置信度{conf:.0%}')

            self.result_label.setText('\n'.join(lines))

        else:

            self.result_label.setText('未检测到车牌')

    def closeEvent(self, event):

        self.thread.stop(); self.timer.stop(); self.auto_timer.stop()

        self.thread.wait(3000); event.accept()



if __name__ == '__main__':

    app = QApplication(sys.argv); win = MainWindow(); win.show(); sys.exit(app.exec())


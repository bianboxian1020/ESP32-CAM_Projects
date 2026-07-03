import gc
import socket
import network
import camera
import time
import uselect
from machine import Pin

# ==== WiFi 配置 ====
# 注意：如果手机热点或路由器信息变化，需要修改这里。
WIFI_SSID = "边伯贤的iPhone17promax"
WIFI_PWD = "11223344"

# ==== 上位机连接配置 ====
# PC_IP 必须是电脑在当前网络中的真实 IP，不能写 0.0.0.0。
# 上位机程序可以监听 0.0.0.0，但 ESP32-CAM 必须连接具体电脑 IP。
PC_IP = "172.20.10.3"
VIDEO_PORT = 9090
CTRL_PORT = 9091

# ==== 硬件配置 ====
FLASH_PIN_NUM = 4

flash = Pin(FLASH_PIN_NUM, Pin.OUT)
flash.off()
gc.collect()

# ==== 连接 WiFi ====
wlan = network.WLAN(network.STA_IF)
wlan.active(False)
time.sleep(0.5)
wlan.active(True)

if not wlan.isconnected():
    print("Connecting WiFi...")
    wlan.connect(WIFI_SSID, WIFI_PWD)
    for _ in range(20):
        if wlan.isconnected():
            break
        time.sleep(1)

if not wlan.isconnected():
    print("WiFi FAIL")
    while True:
        time.sleep(1)

print("WiFi IP:", wlan.ifconfig()[0])
gc.collect()

# ==== 摄像头初始化 ====
try:
    camera.deinit()
except Exception:
    pass
gc.collect()

try:
    camera.init(0, format=camera.JPEG)
except Exception as e:
    print("Camera init error:", e)
    camera.init(0, format=camera.JPEG)  # retry once
camera.flip(1)                         # 上下翻转
camera.mirror(0)                       # 不左右镜像
camera.framesize(camera.FRAME_HVGA)    # 480x320，兼顾清晰度和传输压力
camera.quality(8)                      # JPEG 画质，数值越低画质越好
camera.brightness(1)                   # 亮度略提高
camera.contrast(1)                     # 对比度略提高
gc.collect()

# ==== UDP 控制端口 ====
# 用于接收上位机控制命令，例如 LIGHT_ON / LIGHT_OFF。
ctrl = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
ctrl.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
ctrl.bind(("0.0.0.0", CTRL_PORT))
ctrl.setblocking(False)

poller = uselect.poll()
poller.register(ctrl, uselect.POLLIN)

# ==== TCP 视频流主循环 ====
sock = None
fid = 0

while True:
    try:
        # 处理上位机 UDP 控制命令
        for s, _ in poller.ipoll(0):
            cmd = s.recvfrom(32)[0].decode().strip()
            if cmd == "LIGHT_ON":
                flash.on()
            elif cmd == "LIGHT_OFF":
                flash.off()

        # 如果未连接上位机，则尝试重连
        if sock is None:
            try:
                sock = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
                sock.settimeout(3)
                sock.connect((PC_IP, VIDEO_PORT))
                sock.settimeout(None)
                print("TCP connected")
            except Exception:
                if sock:
                    sock.close()
                sock = None
                time.sleep(0.5)
                continue

        # 采集 JPEG 图像并发送：4字节长度 + JPEG数据
        buf = camera.capture()
        size = len(buf)
        sock.sendall(size.to_bytes(4, "big"))

        pos = 0
        while pos < size:
            sock.sendall(buf[pos:pos + 1024])
            pos += 1024

        fid += 1
        if fid % 50 == 0:
            gc.collect()

        del buf
        time.sleep(0.05)                # 稳定帧间隔，减少画面异常

    except OSError:
        try:
            sock.close()
        except Exception:
            pass
        sock = None
        gc.collect()
        time.sleep(0.5)

    except Exception as e:
        print("ERR:", e)
        try:
            sock.close()
        except Exception:
            pass
        sock = None
        gc.collect()
        time.sleep(0.5)

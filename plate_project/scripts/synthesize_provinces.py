# -*- coding: utf-8 -*-
import cv2, numpy as np, os, random
from pathlib import Path
from PIL import Image, ImageDraw, ImageFont

PROV_MAP = {
    'wan': '\u7696', 'hu': '\u6caa', 'jin1': '\u6d25', 'yu1': '\u6e1d', 'ji1': '\u5180',
    'jin2': '\u664b', 'meng': '\u8499', 'liao': '\u8fbd', 'ji2': '\u5409', 'hei': '\u9ed1',
    'su': '\u82cf', 'zhe': '\u6d59', 'jing': '\u4eac', 'min': '\u95fd', 'gan': '\u8d63',
    'lu': '\u9c81', 'yu2': '\u8c6b', 'e': '\u9102', 'xiang': '\u6e58', 'yue': '\u7ca4',
    'gui': '\u6842', 'qiong': '\u743c', 'chuan': '\u5ddd', 'gui2': '\u8d35', 'yun': '\u4e91',
    'zang': '\u85cf', 'shan': '\u9655', 'gan2': '\u7518', 'qing': '\u9752', 'ning': '\u5b81', 'xin': '\u65b0'
}
OUT_DIR = Path(r'D:\production\PythonProject\CAM\plate_project\data\chars')
FONT_DIR = Path(r'C:\Windows\Fonts')
FONTS = ['simkai.ttf', 'simhei.ttf', 'simsun.ttc', 'msyh.ttc']
SAMPLES_PER_CHAR = 500
IMG_SIZE = (32, 40)

def add_noise(img):
    noise = np.random.normal(0, 8, img.shape).astype(np.uint8)
    return cv2.add(img, noise)

def apply_augmentation(img):
    h, w = img.shape[:2]
    angle = random.uniform(-5, 5)
    M = cv2.getRotationMatrix2D((w/2, h/2), angle, 1.0)
    img = cv2.warpAffine(img, M, (w, h), borderValue=255)
    if random.random() > 0.5:
        k = random.choice([3, 5])
        img = cv2.GaussianBlur(img, (k, k), 0)
    alpha = random.uniform(0.7, 1.3)
    beta = random.randint(-20, 20)
    img = cv2.convertScaleAbs(img, alpha=alpha, beta=beta)
    if random.random() > 0.3:
        img = add_noise(img)
    if random.random() > 0.7:
        kernel = np.ones((2,2), np.uint8)
        if random.random() > 0.5:
            img = cv2.erode(img, kernel, iterations=1)
        else:
            img = cv2.dilate(img, kernel, iterations=1)
    return img

print('Synthesizing province characters...')
for key, ch_char in PROV_MAP.items():
    cls = f'province_{key}'
    out_path = OUT_DIR / cls
    existing = len(list(out_path.glob('*.png')))
    needed = max(0, SAMPLES_PER_CHAR - existing)
    if needed == 0:
        print(f'  {key}: already {existing}, skip')
        continue
    print(f'  {key}: generating {needed} samples...')
    for i in range(needed):
        font_name = random.choice(FONTS)
        try:
            font = ImageFont.truetype(str(FONT_DIR / font_name), random.randint(24, 36))
        except:
            font = ImageFont.truetype(str(FONT_DIR / FONTS[0]), 30)
        img = Image.new('L', (60, 60), 255)
        draw = ImageDraw.Draw(img)
        ox = random.randint(4, 14)
        oy = random.randint(4, 10)
        draw.text((ox, oy), ch_char, font=font, fill=0)
        cv_img = np.array(img)
        cv_img = cv2.resize(cv_img, IMG_SIZE)
        cv_img = apply_augmentation(cv_img)
        cv2.imwrite(str(out_path / f'syn_{i:05d}.png'), cv_img)

print('Done!')
for key in PROV_MAP:
    cls = f'province_{key}'
    cnt = len(list((OUT_DIR / cls).glob('*.png')))
    print(f'  {key}: {cnt} samples')
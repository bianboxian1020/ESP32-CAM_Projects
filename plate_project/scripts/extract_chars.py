# -*- coding: utf-8 -*-
import cv2, numpy as np, os
from pathlib import Path

PROVINCES = ['wan','hu','jin1','yu1','ji1','jin2','meng','liao','ji2','hei','su','zhe','jing','min','gan','lu','yu2','e','xiang','yue','gui','qiong','chuan','gui2','yun','zang','shan','gan2','qing','ning','xin']
LETTERS = [c for c in 'ABCDEFGHJKLMNPQRSTUVWXYZ']
DIGITS = [str(i) for i in range(10)]
ALPHANUM = DIGITS + LETTERS

OUT_DIR = Path(r'D:\production\PythonProject\CAM\plate_project\data\chars')
SRC_DIR = Path(r'D:\production\PythonProject\CAM\plate_project\data\downloads\CCPD2019\CCPD2019\ccpd_base')
MAX_PER_CLASS = 2000

def get_class_dir(char):
    if char in PROVINCES: return f'province_{char}'
    elif char in LETTERS: return f'letter_{char}'
    else: return f'digit_{char}'

for p in PROVINCES: (OUT_DIR / f'province_{p}').mkdir(parents=True, exist_ok=True)
for l in LETTERS: (OUT_DIR / f'letter_{l}').mkdir(parents=True, exist_ok=True)
for d in DIGITS: (OUT_DIR / f'digit_{d}').mkdir(parents=True, exist_ok=True)

def parse_filename(fname):
    stem = fname.rsplit('.', 1)[0]
    parts = stem.split('-')
    if len(parts) < 5: return None, None
    char_parts = [int(x) for x in parts[4].split('_')]
    if len(char_parts) != 7: return None, None
    chars = [PROVINCES[char_parts[0]]]
    chars.append(LETTERS[char_parts[1]])
    for i in char_parts[2:]: chars.append(ALPHANUM[i])
    verts = []
    for pair in parts[3].split('_'):
        x, y = pair.split('&')
        verts.append([int(x), int(y)])
    return chars, np.array(verts, dtype=np.float32)

def warp_plate(img, src_pts, dst_w=280, dst_h=80):
    dst_pts = np.float32([[0, 0], [dst_w, 0], [dst_w, dst_h], [0, dst_h]])
    M = cv2.getPerspectiveTransform(src_pts, dst_pts)
    return cv2.warpPerspective(img, M, (dst_w, dst_h))

def segment_chars(warped, n_chars=7):
    h, w = warped.shape[:2]
    ratios = [0.08, 0.19, 0.31, 0.42, 0.54, 0.66, 0.78]
    segments = []
    for i in range(n_chars):
        x1 = int(w * ratios[i]) - 2
        x2 = int(w * (ratios[i] + 0.11)) + 2 if i < 6 else w
        x1, x2 = max(0, x1), min(w, x2)
        segments.append(warped[0:h, x1:x2])
    return segments

print('Extracting chars from CCPD...')
files = list(SRC_DIR.glob('*.jpg'))
print(f'Total: {len(files)} images')

total_saved = 0
class_counts = {}

for idx, fpath in enumerate(files):
    if idx % 5000 == 0: print(f'Progress: {idx}/{len(files)}, saved: {total_saved}')
    chars, verts = parse_filename(fpath.name)
    if chars is None: continue
    all_full = all(class_counts.get(get_class_dir(c), 0) >= MAX_PER_CLASS for c in chars)
    if all_full:
        print(f'All classes reached {MAX_PER_CLASS}, stopping at {idx}')
        break
    img = cv2.imread(str(fpath))
    if img is None: continue
    try: warped = warp_plate(img, verts)
    except: continue
    try: segments = segment_chars(warped)
    except: continue
    if len(segments) != 7: continue
    for chi, (char, seg) in enumerate(zip(chars, segments)):
        cls = get_class_dir(char)
        cnt = class_counts.get(cls, 0)
        if cnt >= MAX_PER_CLASS: continue
        if seg.size == 0: continue
        seg = cv2.resize(seg, (32, 40))
        cv2.imwrite(str(OUT_DIR / cls / f'{cnt:05d}.png'), seg)
        class_counts[cls] = cnt + 1
        total_saved += 1

print(f'\nDone! Total saved: {total_saved}')
for cls, cnt in sorted(class_counts.items()):
    print(f'  {cls}: {cnt}')
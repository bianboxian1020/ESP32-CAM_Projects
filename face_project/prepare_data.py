import os, pickle, numpy as np, cv2, dlib
from pathlib import Path

BASE = Path(r"D:\production\PythonProject\CAM\face_project")
DATA_DIR = BASE / "data" / "train"
MODEL_DIR = BASE / "models"
EMBEDDINGS_OUT = MODEL_DIR / "train_embeddings.npz"

detector = dlib.get_frontal_face_detector()
sp = dlib.shape_predictor(str(MODEL_DIR / "shape_predictor_68_face_landmarks.dat"))
facerec = dlib.face_recognition_model_v1(str(MODEL_DIR / "dlib_face_recognition_resnet_model_v1.dat"))

def cv_imread(path):
    """Read image with Chinese path support"""
    data = np.fromfile(str(path), dtype=np.uint8)
    return cv2.imdecode(data, cv2.IMREAD_COLOR)

X, y, names = [], [], []

for person_dir in sorted(DATA_DIR.iterdir()):
    if not person_dir.is_dir(): continue
    name = person_dir.name
    photos = list(person_dir.glob("*.jpg")) + list(person_dir.glob("*.jpeg")) + list(person_dir.glob("*.png"))
    if not photos:
        print(f"  {name}: no photos found")
        continue
    count = 0
    for photo in photos:
        img = cv_imread(str(photo))
        if img is None:
            print(f"  {name}/{photo.name}: cannot read, skipping")
            continue
        img_rgb = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
        faces = detector(img_rgb, 1)
        if len(faces) == 0:
            print(f"  {name}/{photo.name}: no face detected, skipping")
            continue
        face = max(faces, key=lambda f: (f.right()-f.left())*(f.bottom()-f.top()))
        shape = sp(img_rgb, face)
        emb = np.array(facerec.compute_face_descriptor(img_rgb, shape))
        X.append(emb)
        y.append(name)
        count += 1
    print(f"  {name}: {count} faces extracted")

if len(X) == 0:
    print("\nNo faces found!")
    exit()

X = np.array(X)
unique_names = sorted(set(y))
name_to_idx = {n: i for i, n in enumerate(unique_names)}
y_idx = np.array([name_to_idx[n] for n in y])
np.savez(str(EMBEDDINGS_OUT), X=X, y=y_idx, names=unique_names)
print(f"\nSaved: {len(X)} embeddings, {len(unique_names)} people -> {EMBEDDINGS_OUT}")
print(f"Classes: {unique_names}")
import os, json, pickle
import cv2, numpy as np
import dlib

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
MODEL_DIR = os.path.join(BASE_DIR, "models")
EMBEDDINGS_FILE = os.path.join(MODEL_DIR, "face_embeddings.pkl")
SHAPE_PREDICTOR = os.path.join(MODEL_DIR, "shape_predictor_68_face_landmarks.dat")
FACE_REC_MODEL = os.path.join(MODEL_DIR, "dlib_face_recognition_resnet_model_v1.dat")

# Load dlib models
detector = dlib.get_frontal_face_detector()
sp = dlib.shape_predictor(SHAPE_PREDICTOR)
facerec = dlib.face_recognition_model_v1(FACE_REC_MODEL)

# Load existing embeddings
if os.path.exists(EMBEDDINGS_FILE):
    with open(EMBEDDINGS_FILE, 'rb') as f:
        face_db = pickle.load(f)  # {name: [embeddings_list]}
    print(f"Loaded {sum(len(v) for v in face_db.values())} faces from {len(face_db)} people")
else:
    face_db = {}

def get_embedding(img_rgb, face_rect):
    shape = sp(img_rgb, face_rect)
    return np.array(facerec.compute_face_descriptor(img_rgb, shape))

def register_face(img_bgr, name, max_samples=5):
    img_rgb = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2RGB)
    faces = detector(img_rgb, 2)  # more accurate
    if len(faces) == 0:
        return False, "No face detected"
    if len(faces) > 1:
        return False, f"Detected {len(faces)} faces, please show only one"
    emb = get_embedding(img_rgb, faces[0])
    if name not in face_db:
        face_db[name] = []
    face_db[name].append(emb)
    if len(face_db[name]) > max_samples:
        face_db[name] = face_db[name][-max_samples:]
    with open(EMBEDDINGS_FILE, 'wb') as f:
        pickle.dump(face_db, f)
    return True, f"Registered {name} ({len(face_db[name])} samples)"

CLASSIFIER_FILE = os.path.join(MODEL_DIR, "face_classifier.pkl")
NN_MODEL_FILE = os.path.join(MODEL_DIR, "face_nn_classifier.pt")

# Lazy load NN model
_nn_model = None
_nn_names = None
_nn_mean = None
_nn_std = None

def _load_nn_model():
    global _nn_model, _nn_names, _nn_mean, _nn_std
    if _nn_model is not None:
        return True
    if not os.path.exists(NN_MODEL_FILE):
        return False
    import torch
    ckpt = torch.load(NN_MODEL_FILE, map_location='cpu', weights_only=False)
    _nn_names = ckpt['names']
    _nn_mean = ckpt['mean']
    _nn_std = ckpt['std']
    from train_nn import FaceClassifier
    _nn_model = FaceClassifier(128, len(_nn_names))
    _nn_model.load_state_dict(ckpt['model_state'])
    _nn_model.eval()
    return True

def recognize_faces(img_bgr, threshold=0.45):
    img_rgb = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2RGB)
    faces = detector(img_rgb, 2)  # more accurate
    results = []
    use_nn = _load_nn_model()
    clf = None
    if not use_nn and os.path.exists(CLASSIFIER_FILE) and len(face_db) >= 2:
        import joblib
        clf = joblib.load(CLASSIFIER_FILE)
    for face in faces:
        x1, y1, x2, y2 = face.left(), face.top(), face.right(), face.bottom()
        emb = get_embedding(img_rgb, face)
        best_name = "Unknown"
        best_score = 0
        # Try NN first
        if use_nn:
            import torch
            x = (emb - _nn_mean) / (_nn_std + 1e-8)
            x = torch.FloatTensor(x).unsqueeze(0)
            with torch.no_grad():
                logits = _nn_model(x)
                probs = torch.softmax(logits, dim=-1)[0]
                val, idx = probs.max(0)
                if val >= 0.55:
                    best_name = _nn_names[idx.item()]
                    best_score = float(val)
        # Try SVM second
        elif clf is not None:
            emb_2d = emb.reshape(1, -1)
            probs = clf.predict_proba(emb_2d)[0]
            idx = np.argmax(probs)
            if probs[idx] >= 0.55:
                best_name = clf.classes_[idx]
                best_score = float(probs[idx])
        # Fallback to distance
        if best_name == "Unknown":
            best_dist = 999
            for name, embs in face_db.items():
                for e in embs:
                    dist = np.linalg.norm(emb - e)
                    if dist < best_dist:
                        best_dist = dist
                        best_name = name
            if best_dist > threshold:
                best_name = "Unknown"
            best_score = float(1 - min(best_dist / threshold, 1))
        results.append({
            'rect': [x1, y1, x2, y2],
            'name': best_name,
            'distance': float(best_score),
        })
    return results

def get_known_names():
    names = set(face_db.keys())
    # Also include NN model names
    ALL_NAMES_FILE = os.path.join(MODEL_DIR, "all_names.json")
    if os.path.exists(ALL_NAMES_FILE):
        import json
        with open(ALL_NAMES_FILE, 'r', encoding='utf-8') as f:
            names.update(json.load(f))
    return sorted(names)

def delete_person(name):
    if name in face_db:
        del face_db[name]
        with open(EMBEDDINGS_FILE, 'wb') as f:
            pickle.dump(face_db, f)
        return True
    return False

print("Face recognition engine ready")
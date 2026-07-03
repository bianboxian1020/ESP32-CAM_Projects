# -*- coding: utf-8 -*-
"""Train a face classifier on registered embeddings"""
import os, pickle, json
import numpy as np
from sklearn.svm import SVC
from sklearn.preprocessing import LabelEncoder
import joblib

MODEL_DIR = r"D:\production\PythonProject\CAM\face_project\models"
EMBEDDINGS_FILE = os.path.join(MODEL_DIR, "face_embeddings.pkl")
CLASSIFIER_FILE = os.path.join(MODEL_DIR, "face_classifier.pkl")

def train_classifier():
    if not os.path.exists(EMBEDDINGS_FILE):
        print("No embeddings found. Please register faces first.")
        return False

    with open(EMBEDDINGS_FILE, 'rb') as f:
        face_db = pickle.load(f)

    if len(face_db) < 2:
        print(f"Only {len(face_db)} person(s) registered, need at least 2 for training.")
        return False

    X, y = [], []
    for name, embs in face_db.items():
        for emb in embs:
            X.append(emb)
            y.append(name)

    X = np.array(X)
    y = np.array(y)

    print(f"Training data: {len(X)} samples, {len(set(y))} classes")
    for cls in sorted(set(y)):
        print(f"  {cls}: {(y == cls).sum()} samples")

    # Train SVM classifier with probability
    clf = SVC(kernel='linear', probability=True, C=1.0)
    clf.fit(X, y)

    # Evaluate on training data
    preds = clf.predict(X)
    acc = (preds == y).mean()
    print(f"\nTraining accuracy: {acc:.2%}")

    # Save classifier
    joblib.dump(clf, CLASSIFIER_FILE)
    print(f"Classifier saved to {CLASSIFIER_FILE}")
    return True

def predict_with_classifier(embeddings):
    """Use trained classifier for better recognition"""
    if not os.path.exists(CLASSIFIER_FILE):
        return None, 0

    clf = joblib.load(CLASSIFIER_FILE)
    probs = clf.predict_proba(embeddings)
    max_idx = np.argmax(probs.max(axis=0))
    best_class = clf.classes_[max_idx]
    best_prob = probs[:, max_idx].max()

    if best_prob < 0.5:
        return "Unknown", best_prob
    return best_class, best_prob

if __name__ == '__main__':
    train_classifier()
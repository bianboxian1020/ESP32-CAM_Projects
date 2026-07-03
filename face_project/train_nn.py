# -*- coding: utf-8 -*-
"""Train a neural network classifier on face embeddings"""
import numpy as np, torch, torch.nn as nn, torch.optim as optim
from torch.utils.data import Dataset, DataLoader, random_split
from pathlib import Path
from sklearn.metrics import classification_report

BASE = Path(r"D:\production\PythonProject\CAM\face_project")
MODEL_DIR = BASE / "models"
EMBEDDINGS_FILE = MODEL_DIR / "train_embeddings.npz"
MODEL_OUT = MODEL_DIR / "face_nn_classifier.pt"

class FaceClassifier(nn.Module):
    def __init__(self, input_dim, num_classes):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(input_dim, 256), nn.BatchNorm1d(256), nn.ReLU(), nn.Dropout(0.3),
            nn.Linear(256, 128), nn.BatchNorm1d(128), nn.ReLU(), nn.Dropout(0.2),
            nn.Linear(128, 64), nn.BatchNorm1d(64), nn.ReLU(),
            nn.Linear(64, num_classes),
        )
    def forward(self, x): return self.net(x)

if __name__ == '__main__':
    data = np.load(str(EMBEDDINGS_FILE))
    X = data['X']; y = data['y']; names = data['names']
    print(f"Loaded: {len(X)} embeddings, {len(names)} people")
    mean, std = X.mean(axis=0), X.std(axis=0)
    X = (X - mean) / (std + 1e-8)
    num_classes = len(names); input_dim = X.shape[1]
    indices = np.random.permutation(len(X))
    split = int(len(X) * 0.8)
    train_idx, val_idx = indices[:split], indices[split:]

    class FaceDataset(Dataset):
        def __init__(self, X, y, idx):
            self.X = torch.FloatTensor(X[idx]); self.y = torch.LongTensor(y[idx])
        def __len__(self): return len(self.y)
        def __getitem__(self, i): return self.X[i], self.y[i]

    train_ds = FaceDataset(X, y, train_idx); val_ds = FaceDataset(X, y, val_idx)
    train_loader = DataLoader(train_ds, batch_size=8, shuffle=True)
    val_loader = DataLoader(val_ds, batch_size=8)

    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    model = FaceClassifier(input_dim, num_classes).to(device)
    criterion = nn.CrossEntropyLoss()
    optimizer = optim.Adam(model.parameters(), lr=0.001)
    scheduler = optim.lr_scheduler.ReduceLROnPlateau(optimizer, patience=10, factor=0.5)

    best_acc = 0
    for epoch in range(100):
        model.train()
        tl, tc, tt = 0, 0, 0
        for xb, yb in train_loader:
            xb, yb = xb.to(device), yb.to(device)
            optimizer.zero_grad()
            loss = criterion(model(xb), yb); loss.backward(); optimizer.step()
            tl += loss.item(); tc += model(xb).max(1)[1].eq(yb).sum().item(); tt += len(yb)
        model.eval()
        vl, vc, vt = 0, 0, 0
        with torch.no_grad():
            for xb, yb in val_loader:
                xb, yb = xb.to(device), yb.to(device)
                loss = criterion(model(xb), yb)
                vl += loss.item(); vc += model(xb).max(1)[1].eq(yb).sum().item(); vt += len(yb)
        ta, va = tc/tt, vc/vt
        scheduler.step(vl)
        if epoch % 10 == 0: print(f"E{epoch:3d} | Train: {ta:.3f} Val: {va:.3f}")
        if va > best_acc:
            best_acc = va
            torch.save({'model_state': model.state_dict(), 'names': names, 'mean': mean, 'std': std}, str(MODEL_OUT))
    print(f"\nBest val acc: {best_acc:.3f}")
    print(f"Model saved to {MODEL_OUT}")
# 在你的手写图片上重新训练 CNN（从头开始，基于 MNIST）
# 输出 my_cnn.h5 —— 专为你的摄像头笔迹优化
import os
import numpy as np
import tensorflow as tf
from tensorflow.keras import layers

# ─── 1. 加载 MNIST ───
(x_tr, y_tr), (x_te, y_te) = tf.keras.datasets.mnist.load_data()
x_tr = x_tr.reshape(-1, 28, 28, 1).astype("float32") / 255.0
x_te = x_te.reshape(-1, 28, 28, 1).astype("float32") / 255.0
y_tr_oh = tf.keras.utils.to_categorical(y_tr, 10)
y_te_oh = tf.keras.utils.to_categorical(y_te, 10)

# ─── 2. 加载你的自定义笔画 ───
MY_DIR = os.path.join(os.path.dirname(__file__) or ".", "my_digits")
x_custom, y_custom = [], []
for label in range(10):
    folder = os.path.join(MY_DIR, str(label))
    if not os.path.isdir(folder):
        continue
    for fname in os.listdir(folder):
        if fname.lower().endswith((".png", ".jpg")):
            img = tf.keras.utils.load_img(
                os.path.join(folder, fname),
                color_mode="grayscale",
                target_size=(28, 28),
            )
            x_custom.append(tf.keras.utils.img_to_array(img))
            y_custom.append(label)

has_custom = len(x_custom) > 0
if has_custom:
    x_custom = np.array(x_custom).astype("float32") / 255.0
    y_custom_oh = tf.keras.utils.to_categorical(y_custom, 10)
    print(f"自定义数据: {len(x_custom)} 张")

# ─── 3. 构建 CNN ───
model = tf.keras.Sequential(
    [
        layers.Conv2D(32, (3, 3), activation="relu", input_shape=(28, 28, 1)),
        layers.MaxPooling2D((2, 2)),
        layers.Conv2D(64, (3, 3), activation="relu"),
        layers.MaxPooling2D((2, 2)),
        layers.Conv2D(64, (3, 3), activation="relu"),
        layers.Flatten(),
        layers.Dropout(0.3),
        layers.Dense(64, activation="relu"),
        layers.Dense(10, activation="softmax"),
    ]
)
model.compile(optimizer="adam", loss="categorical_crossentropy", metrics=["accuracy"])

# ─── 4. 训练（MNIST + 自定义数据混合） ───
model.fit(x_tr, y_tr_oh, epochs=5, batch_size=128, validation_split=0.1, verbose=1)

if has_custom:
    # 自定义数据微调
    model.fit(x_custom, y_custom_oh, epochs=15, batch_size=8, verbose=1)

# ─── 5. 评测 ───
loss, acc = model.evaluate(x_te, y_te_oh, verbose=0)
print(f"\nMNIST 测试集准确率: {acc:.2%}")

if has_custom:
    loss2, acc2 = model.evaluate(x_custom, y_custom_oh, verbose=0)
    print(f"自定义数据准确率: {acc2:.2%}")

# ─── 6. 保存 ───
out = os.path.join(os.path.dirname(__file__) or ".", "cnn_mnist.h5")
model.save(out)
print(f"模型已保存: {out}")

# 更准的手写数字识别模型 — 数据增强 CNN
import numpy as np
import tensorflow as tf
from tensorflow.keras import datasets, layers

# 1. 加载数据
(x_train, y_train), (x_test, y_test) = datasets.mnist.load_data()
x_train = x_train.reshape(-1, 28, 28, 1).astype("float32") / 255.0
x_test = x_test.reshape(-1, 28, 28, 1).astype("float32") / 255.0
y_train_oh = tf.keras.utils.to_categorical(y_train, 10)
y_test_oh = tf.keras.utils.to_categorical(y_test, 10)

# 2. 数据增强：模拟真实摄像头场景（旋转、缩放、平移）
augment = tf.keras.Sequential(
    [
        layers.RandomRotation(0.08),
        layers.RandomZoom(0.15),
        layers.RandomTranslation(0.1, 0.1),
    ]
)

train_ds = (
    tf.data.Dataset.from_tensor_slices((x_train, y_train_oh))
    .shuffle(60000)
    .batch(128)
    .map(lambda x, y: (augment(x, training=True), y))
    .prefetch(tf.data.AUTOTUNE)
)

# 3. 构建 CNN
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

model.compile(
    optimizer="adam",
    loss="categorical_crossentropy",
    metrics=["accuracy"],
)

# 4. 训练
model.fit(train_ds, epochs=8, validation_data=(x_test, y_test_oh), verbose=1)

# 5. 评测
loss, acc = model.evaluate(x_test, y_test_oh, verbose=0)
print(f"\n增强 CNN 测试集准确率: {acc:.2%}")

# 6. 保存
import os

out = os.path.join(os.path.dirname(__file__) or ".", "cnn_mnist.h5")
model.save(out)
print(f"模型已保存: {out}")

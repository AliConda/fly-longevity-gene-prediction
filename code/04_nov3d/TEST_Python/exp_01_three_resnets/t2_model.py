"""
t2_model.py  (TEST_Python, exp_01)  - Amir's design: 3 small ResNets -> merge -> classifier

  x pair (maps 0,1: x from - end, x from + end)  -> ResNet A -> 128 numbers
  y pair (maps 2,3)                               -> ResNet B -> 128 numbers
  z pair (maps 4,5)                               -> ResNet C -> 128 numbers
  join 384 -> dropout -> dense 64 -> dropout -> 1 (sigmoid = "ageing gene" score)

Each ResNet (own weights, trained from scratch, no pretrained weights, 2 input channels):
  conv 3x3 16 stride 2 -> block 16 -> block 32 (stride 2) -> block 64 (stride 2) -> block 128 (stride 2)
  -> average over the picture -> 128 numbers.
  block = conv 3x3 -> BN -> ReLU -> conv 3x3 -> BN, + shortcut (1x1 conv when the size changes), ReLU.

Input pixels: hit -> depth / 512 (0 = touches the wall, about 0.5 = middle of cube); miss -> -1.
No augmentation (no flips / rotations), on purpose for this first run.

Run to print the network only (nothing trained):
  %run "F:/Fly Longevity Gene Prediction/Nov3D/TEST_Python/exp_01_three_resnets/code/t2_model.py"
"""
import numpy as np
import tensorflow as tf
from tensorflow.keras import layers, Model

IMG = 128          # must match t1
WIDTHS = (16, 32, 64, 128)
DROPOUT = 0.5
HEAD = 64


def res_block(x, filters, stride):
    s = x
    x = layers.Conv2D(filters, 3, strides=stride, padding="same", use_bias=False)(x)
    x = layers.BatchNormalization()(x)
    x = layers.Activation("relu")(x)
    x = layers.Conv2D(filters, 3, padding="same", use_bias=False)(x)
    x = layers.BatchNormalization()(x)
    if stride != 1 or s.shape[-1] != filters:
        s = layers.Conv2D(filters, 1, strides=stride, use_bias=False)(s)
        s = layers.BatchNormalization()(s)
    return layers.Activation("relu")(layers.Add()([x, s]))


def resnet_branch(inp, name):
    x = layers.Conv2D(WIDTHS[0], 3, strides=2, padding="same", use_bias=False, name=f"{name}_stem")(inp)
    x = layers.BatchNormalization()(x)
    x = layers.Activation("relu")(x)
    for i, w in enumerate(WIDTHS):
        x = res_block(x, w, 1 if i == 0 else 2)
    return layers.GlobalAveragePooling2D(name=f"{name}_features")(x)


def build_model(img=IMG):
    ins = [layers.Input((img, img, 2), name=f"{a}_pair") for a in "xyz"]
    feats = [resnet_branch(i, f"resnet_{a}") for i, a in zip(ins, "xyz")]
    h = layers.Concatenate(name="merge")(feats)
    h = layers.Dropout(DROPOUT)(h)
    h = layers.Dense(HEAD, activation="relu")(h)
    h = layers.Dropout(DROPOUT)(h)
    out = layers.Dense(1, activation="sigmoid", name="score")(h)
    return Model(ins, out, name="three_resnets")


def to_inputs(batch):
    """(b, 6, IMG, IMG) int16 depth maps -> list of 3 float32 arrays (b, IMG, IMG, 2)"""
    x = np.where(batch >= 0, batch.astype(np.float32) / 512.0, -1.0).astype(np.float32)
    x = x.transpose(0, 2, 3, 1)                              # channels last
    return [x[..., 0:2], x[..., 2:4], x[..., 4:6]]


if __name__ == "__main__":
    m = build_model()
    m.summary(line_length=110)
    print(f"\nTrainable numbers (weights): {m.count_params():,}")
    fake = np.random.randint(-1, 400, size=(4, 6, IMG, IMG)).astype(np.int16)
    print("Test forward pass on 4 fake proteins ->", m.predict(to_inputs(fake), verbose=0).ravel().round(3))

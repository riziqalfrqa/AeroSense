"""Shared Keras architecture for Colab training and Flask inference."""
from tensorflow import keras

BACKBONES = {
    "mobilenet_v3_small": keras.applications.MobileNetV3Small,
    "efficientnet_b0": keras.applications.EfficientNetB0,
}


def build_head(width, strength):
    return keras.Sequential([
        keras.Input(shape=(width,)),
        keras.layers.BatchNormalization(),
        keras.layers.Dropout(0.5),
        keras.layers.Dense(11, kernel_regularizer=keras.regularizers.L2(strength)),
    ], name="classifier")


def combine(base, head, name):
    image = keras.Input(shape=(224, 224, 3), name="image")
    return keras.Model(image, head(base(image, training=False)), name=name)

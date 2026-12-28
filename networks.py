"""Shared Keras architecture for Colab training and Flask inference."""
from tensorflow import keras

BACKBONES = {
    "mobilenet_v3_small": keras.applications.MobileNetV3Small,
    "efficientnet_b0": keras.applications.EfficientNetB0,
}


def build_model(name, weights=None):
    base = BACKBONES[name](include_top=False, weights=weights,
                           input_shape=(224, 224, 3), pooling="avg")
    base.trainable = False
    head = keras.Sequential([
        keras.Input(shape=(base.output_shape[-1],)),
        keras.layers.BatchNormalization(),
        keras.layers.Dropout(0.35),
        keras.layers.Dense(11),
    ], name="classifier")
    image = keras.Input(shape=(224, 224, 3), name="image")
    model = keras.Model(image, head(base(image, training=False)), name=name)
    return model, base, head

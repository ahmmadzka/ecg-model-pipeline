"""Empat arsitektur yang dibandingkan: ResNet18-1D, MobileNetV2-1D, LSTM, dan GRU."""
from tensorflow import keras

L = keras.layers

MODELS = {
    "resnet": dict(description="ResNet18-1D", parameters=3855043),
    "mobilenet": dict(description="MobileNetV2-1D, alpha 0,35", parameters=398019),
    "lstm": dict(description="LSTM 2 x 256, average dan max pooling", parameters=791043),
    "gru": dict(description="GRU 2 x 208, frame 8 sampel", parameters=398115),
}


def _residual_block(x, filters, stride, name):
    shortcut = x
    x = L.Conv1D(filters, 3, strides=stride, padding="same", use_bias=False, name=name + "_conv1")(x)
    x = L.BatchNormalization(name=name + "_bn1")(x)
    x = L.ReLU(name=name + "_relu1")(x)
    x = L.Conv1D(filters, 3, padding="same", use_bias=False, name=name + "_conv2")(x)
    x = L.BatchNormalization(name=name + "_bn2")(x)
    if stride != 1 or shortcut.shape[-1] != filters:  # projection agar dimensi shortcut sesuai
        shortcut = L.Conv1D(filters, 1, strides=stride, use_bias=False, name=name + "_proj")(shortcut)
        shortcut = L.BatchNormalization(name=name + "_proj_bn")(shortcut)
    return L.ReLU(name=name + "_out")(L.Add()([x, shortcut]))


def build_resnet():
    inputs = keras.Input((None, 1))
    x = L.Conv1D(64, 7, strides=2, padding="same", use_bias=False, name="stem_conv")(inputs)
    x = L.BatchNormalization(name="stem_bn")(x)
    x = L.ReLU()(x)
    x = L.MaxPool1D(3, strides=2, padding="same")(x)
    for stage, filters in enumerate((64, 128, 256, 512)):
        for block in range(2):
            stride = 2 if stage > 0 and block == 0 else 1
            x = _residual_block(x, filters, stride, f"s{stage + 1}_b{block + 1}")
    x = L.GlobalAveragePooling1D()(x)
    x = L.Dropout(0.2)(x)
    return keras.Model(inputs, L.Dense(3, activation="softmax", name="probabilities")(x), name="ResNet18_1D")


def _inverted_residual(x, expansion, channels, stride, name):
    in_channels, shortcut = x.shape[-1], x
    if expansion != 1:  # expansion
        x = L.Conv1D(in_channels * expansion, 1, use_bias=False, name=name + "_expand")(x)
        x = L.BatchNormalization(name=name + "_expand_bn")(x)
        x = L.ReLU(max_value=6)(x)
    # depthwise convolution
    x = L.DepthwiseConv1D(3, strides=stride, padding="same", use_bias=False, name=name + "_depthwise")(x)
    x = L.BatchNormalization(name=name + "_dw_bn")(x)
    x = L.ReLU(max_value=6)(x)
    x = L.Conv1D(channels, 1, use_bias=False, name=name + "_project")(x)  # linear projection
    x = L.BatchNormalization(name=name + "_project_bn")(x)
    return L.Add()([shortcut, x]) if stride == 1 and in_channels == channels else x


def build_mobilenet(alpha=0.35):
    def scaled(n):  # width multiplier, dibulatkan ke kelipatan 8
        target = n * alpha
        rounded = max(8, int(target + 4) // 8 * 8)
        return rounded + 8 if rounded < 0.9 * target else rounded

    inputs = keras.Input((None, 1))
    x = L.Conv1D(scaled(32), 3, strides=2, padding="same", use_bias=False)(inputs)
    x = L.BatchNormalization()(x)
    x = L.ReLU(max_value=6)(x)
    # (expansion, channels, jumlah block, stride block pertama)
    layout = ((1, 16, 1, 1), (6, 24, 2, 2), (6, 32, 3, 2), (6, 64, 4, 2), (6, 96, 3, 1), (6, 160, 3, 2), (6, 320, 1, 1))
    index = 0
    for expansion, channels, repeats, stride in layout:
        for i in range(repeats):
            index += 1
            x = _inverted_residual(x, expansion, scaled(channels), stride if i == 0 else 1, f"ir{index}")
    x = L.Conv1D(1280, 1, use_bias=False)(x)
    x = L.BatchNormalization()(x)
    x = L.ReLU(max_value=6)(x)
    x = L.GlobalAveragePooling1D()(x)
    x = L.Dropout(0.2)(x)
    return keras.Model(inputs, L.Dense(3, activation="softmax", name="probabilities")(x), name="MobileNetV2_1D")


def build_recurrent(kind):
    """LSTM membaca 1.000 time step; GRU membaca 125 frame yang masing-masing berisi 8 sampel."""
    if kind == "gru":
        layer, units = L.GRU, 208
        inputs = keras.Input((1000, 1))
        x = L.Reshape((125, 8), name="sample_frames")(inputs)
    else:
        layer, units = L.LSTM, 256
        inputs = keras.Input((None, 1))
        x = inputs
    x = layer(units, return_sequences=True, dropout=0.0, name=f"{kind}1")(x)
    x = layer(units, return_sequences=True, dropout=0.2, name=f"{kind}2")(x)
    average = L.GlobalAveragePooling1D(name="temporal_average")(x)
    maximum = L.GlobalMaxPooling1D(name="temporal_maximum")(x)
    x = L.Concatenate(name="temporal_average_and_maximum")([average, maximum])
    x = L.Dropout(0.2)(x)
    return keras.Model(inputs, L.Dense(3, activation="softmax", name="probabilities")(x), name=kind)


def build_model(architecture, seed):
    """Bangun model dengan initial weight yang ditentukan oleh seed."""
    keras.backend.clear_session()
    keras.utils.set_random_seed(seed)
    if architecture == "resnet":
        return build_resnet()
    if architecture == "mobilenet":
        return build_mobilenet()
    if architecture in ("lstm", "gru"):
        return build_recurrent(architecture)
    raise ValueError("architecture harus salah satu dari " + ", ".join(MODELS))

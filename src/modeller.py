"""Keras modelleri. Deneylerde sadece fonksiyon argümanlarını değiştirin."""
from tensorflow import keras
from tensorflow.keras import layers, regularizers

from . import config as C


def _optimizer(name: str, lr: float, clipnorm: float | None = None):
    kw = {"clipnorm": clipnorm} if clipnorm is not None else {}
    if name == "adam":
        return keras.optimizers.Adam(lr, **kw)
    if name == "sgd":
        return keras.optimizers.SGD(lr, momentum=0.9, **kw)
    if name == "rmsprop":
        return keras.optimizers.RMSprop(lr, **kw)
    raise ValueError(name)


def _compile(m, optimizer, lr, clipnorm: float | None = None):
    m.compile(optimizer=_optimizer(optimizer, lr, clipnorm=clipnorm),
              loss="sparse_categorical_crossentropy", metrics=["accuracy"])
    return m


def build_mlp(n_features: int, n_layers: int = 3, units: int = 128, act: str = "relu",
              dropout: float = 0.3, l2: float = 1e-4, batchnorm: bool = True,
              noise: float = 0.0, optimizer: str = "adam", lr: float = 1e-3,
              n_classes: int = C.N_CLASSES):
    """Tam bağlı ağ: [GaussianNoise?] → [Dense → BatchNorm → aktivasyon → Dropout] × n_layers → Softmax."""
    m = keras.Sequential([layers.Input((n_features,))], name="mlp")
    if noise:
        m.add(layers.GaussianNoise(noise))
    for _ in range(n_layers):
        m.add(layers.Dense(units, kernel_initializer="he_normal",
                           kernel_regularizer=regularizers.l2(l2) if l2 else None))
        if batchnorm:
            m.add(layers.BatchNormalization())
        m.add(layers.Activation(act))
        if dropout:
            m.add(layers.Dropout(dropout))
    m.add(layers.Dense(n_classes, activation="softmax"))
    return _compile(m, optimizer, lr)


def build_cnn1d(n_features: int, window: int = 33, filters=(64, 128), kernel: int = 5,
                act: str = "relu", dropout: float = 0.3, l2: float = 1e-4,
                pooling: str = "gap", noise: float = 0.0,
                optimizer: str = "adam", lr: float = 1e-3, n_classes: int = C.N_CLASSES):
    """Derinlik penceresi üzerinde 1D-CNN: [Conv1D → BatchNorm → aktivasyon → MaxPool?] × len(filters)
    → (GlobalAveragePooling1D veya Flatten) → Dropout → Dense → Softmax.
    window=1 desteklenir (uzunluk < 2 ise MaxPooling1D atlanır)."""
    reg = regularizers.l2(l2) if l2 else None
    m = keras.Sequential([layers.Input((window, n_features))], name="cnn1d")
    if noise:
        m.add(layers.GaussianNoise(noise))
    cur = window
    for f in filters:
        m.add(layers.Conv1D(f, kernel, padding="same", kernel_initializer="he_normal",
                            kernel_regularizer=reg))
        m.add(layers.BatchNormalization())
        m.add(layers.Activation(act))
        if cur >= 2:
            m.add(layers.MaxPooling1D(2))
            cur //= 2
    if pooling == "gap":
        m.add(layers.GlobalAveragePooling1D())
    elif pooling == "flatten":
        m.add(layers.Flatten())
    else:
        raise ValueError('pooling "gap" veya "flatten" olmalı')
    if dropout:
        m.add(layers.Dropout(dropout))
    m.add(layers.Dense(64, activation=act, kernel_regularizer=reg))
    m.add(layers.Dense(n_classes, activation="softmax"))
    return _compile(m, optimizer, lr)


def build_cnn_birnn(n_features: int, window: int = 17, conv_filters: int = 64, kernel: int = 5,
                    rnn: str = "gru", rnn_units: int = 64, act: str = "relu",
                    dropout: float = 0.3, l2: float = 1e-4, noise: float = 0.0,
                    optimizer: str = "adam", lr: float = 1e-3, clipnorm: float = 1.0,
                    n_classes: int = C.N_CLASSES):
    """Hafta 10 hibrit mimari: Conv1D → BatchNorm → Activation → MaxPool(2) →
    Bidirectional(GRU veya LSTM) → Dropout → Dense → Softmax.
    Kuyu logunu derinlik boyunca hem yukarıdan aşağıya hem aşağıdan yukarıya okur."""
    reg = regularizers.l2(l2) if l2 else None
    rnn_cls = {"gru": layers.GRU, "lstm": layers.LSTM}.get(rnn.lower())
    if rnn_cls is None:
        raise ValueError('rnn "gru" veya "lstm" olmalı')

    m = keras.Sequential([layers.Input((window, n_features))], name=f"cnn_bi{rnn.lower()}")
    if noise:
        m.add(layers.GaussianNoise(noise))
    m.add(layers.Conv1D(conv_filters, kernel, padding="same", kernel_initializer="he_normal",
                        kernel_regularizer=reg))
    m.add(layers.BatchNormalization())
    m.add(layers.Activation(act))
    if window >= 2:
        m.add(layers.MaxPooling1D(2))
    m.add(layers.Bidirectional(rnn_cls(rnn_units, kernel_regularizer=reg)))
    if dropout:
        m.add(layers.Dropout(dropout))
    m.add(layers.Dense(64, activation=act, kernel_regularizer=reg))
    m.add(layers.Dense(n_classes, activation="softmax"))
    return _compile(m, optimizer, lr, clipnorm=clipnorm)

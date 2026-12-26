"""The networks from the notebooks, with padding masked out."""
import warnings

import keras
from keras import layers

from .text import PAD

# build_model passes the mask to every layer itself, so this warning does not apply.
warnings.filterwarnings("ignore", message="Layer .* was passed an input with a mask")

CELLS = {
    "LSTM": lambda **options: layers.LSTM(64, **options),
    "BiLSTM": lambda **options: layers.Bidirectional(layers.LSTM(64, **options)),
    "GRU": lambda **options: layers.GRU(64, **options),
}
DESIGNS = ("stacked", "single")


def build_model(cell, design, embeddings, classes):
    """Build a stacked model with attention, or a single layer on frozen embeddings."""
    recurrent = CELLS[cell]
    words = layers.Input(shape=(None,), dtype="int32")
    # The mask goes to each layer by hand because Keras drops it after an LSTM or GRU.
    is_word = words != PAD
    x = layers.Embedding(
        *embeddings.shape,
        embeddings_initializer=keras.initializers.Constant(embeddings),
        trainable=design == "stacked",
    )(words)
    if design == "stacked":
        x = recurrent(return_sequences=True)(x, mask=is_word)
        x = recurrent(return_sequences=True)(x, mask=is_word)
        attended = layers.Attention(use_scale=True)([x, x], mask=[is_word, is_word])
        x = layers.GlobalAveragePooling1D()(
            layers.Concatenate()([x, attended]), mask=is_word
        )
        x = layers.Dropout(0.3 if cell == "LSTM" else 0.5)(x)
    else:
        x = layers.Dropout(0.5)(recurrent()(x, mask=is_word))
    return keras.Model(words, layers.Dense(classes, activation="softmax")(x))

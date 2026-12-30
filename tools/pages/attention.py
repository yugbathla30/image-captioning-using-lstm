import keras
from keras import ops


class BahdanauAttention(keras.layers.Layer):
    def __init__(self, units):
        super().__init__()
        self.photo = keras.layers.Dense(units)
        self.state = keras.layers.Dense(units)
        self.score = keras.layers.Dense(1)

    def call(self, regions, state):
        # regions: (batch, regions, channels), state: (batch, units of the LSTM)
        mixed = ops.tanh(self.photo(regions) + self.state(state)[:, None])
        weights = ops.softmax(self.score(mixed), axis=1)
        return ops.sum(weights * regions, axis=1), weights[..., 0]

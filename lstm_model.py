
from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import Embedding, LSTM, Dense

def build_lstm(vocab_size, max_len):

    model = Sequential()

    model.add(Embedding(vocab_size,128,input_length=max_len))

    model.add(LSTM(128))

    model.add(Dense(3,activation='softmax'))

    model.compile(
        loss='sparse_categorical_crossentropy',
        optimizer='adam',
        metrics=['accuracy']
    )

    return model

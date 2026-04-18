from tensorflow.keras.layers import Add, Dense, Dropout, Embedding, Input, LSTM, RepeatVector
from tensorflow.keras.models import Model
from tensorflow.keras.optimizers import Adam


def build_captioning_model(vocab_size, max_len, embedding_dim=256, lstm_units=256, feature_dim=2048):
    image_input = Input(shape=(feature_dim,), name="image_input")
    image_features = Dense(lstm_units, activation="relu", name="image_projection")(image_input)
    image_features = RepeatVector(max_len, name="image_repeat")(image_features)

    text_input = Input(shape=(max_len,), name="text_input")
    text_features = Embedding(vocab_size, embedding_dim, mask_zero=True, name="token_embedding")(text_input)
    text_features = Dropout(0.3, name="embedding_dropout")(text_features)
    text_features = LSTM(lstm_units, return_sequences=True, name="caption_lstm")(text_features)

    merged = Add(name="merge_image_text")([image_features, text_features])
    merged = Dropout(0.5, name="merge_dropout")(merged)
    merged = Dense(lstm_units, activation="relu", name="hidden_projection")(merged)
    output = Dense(vocab_size, activation="softmax", name="word_distribution")(merged)

    model = Model(inputs=[image_input, text_input], outputs=output)
    model.compile(optimizer=Adam(learning_rate=0.001), loss="sparse_categorical_crossentropy")
    return model

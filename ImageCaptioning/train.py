import math

import numpy as np
from tensorflow.keras.callbacks import EarlyStopping, ModelCheckpoint
from tensorflow.keras.preprocessing.sequence import pad_sequences

import preprocess
from model import build_captioning_model
from utils import BEST_MODEL_PATH, FEATURES_PATH, FINAL_MODEL_PATH, CAPTIONS_PATH, TOKENIZER_PATH, load_obj


def build_training_samples(captions_dict, tokenizer):
    samples = []
    for image_name, caption_list in captions_dict.items():
        for caption in caption_list:
            sequence = tokenizer.texts_to_sequences([caption])[0]
            if len(sequence) < 2:
                continue
            samples.append((image_name, sequence))
    return samples


def data_generator(image_features, samples, max_len, batch_size=32):
    while True:
        np.random.shuffle(samples)
        for index in range(0, len(samples), batch_size):
            batch_samples = samples[index : index + batch_size]
            batch_images = []
            batch_inputs = []
            batch_targets = []

            for image_name, sequence in batch_samples:
                if image_name not in image_features:
                    continue

                input_sequence = sequence[:-1]
                target_sequence = sequence[1:]
                input_sequence = pad_sequences([input_sequence], maxlen=max_len, padding="post")[0]
                target_sequence = pad_sequences([target_sequence], maxlen=max_len, padding="post")[0]

                batch_images.append(image_features[image_name])
                batch_inputs.append(input_sequence)
                batch_targets.append(target_sequence)

            if not batch_images:
                continue

            yield [np.asarray(batch_images), np.asarray(batch_inputs)], np.asarray(batch_targets)


def train_model():
    print("Loading preprocessed data...")
    tokenizer = load_obj(TOKENIZER_PATH)
    captions = load_obj(CAPTIONS_PATH)
    image_features = load_obj(FEATURES_PATH)
    vocab_size = int(np.load(preprocess.VOCAB_SIZE_PATH, allow_pickle=True).item())
    max_len = int(np.load(preprocess.MAX_LEN_PATH, allow_pickle=True).item())

    samples = build_training_samples(captions, tokenizer)
    if not samples:
        raise ValueError("No training samples were created. Check the captions file and tokenizer.")

    print(f"Vocabulary size: {vocab_size}")
    print(f"Maximum caption length: {max_len}")
    print(f"Training samples: {len(samples)}")
    print(f"Available image features: {len(image_features)}")

    model = build_captioning_model(vocab_size=vocab_size, max_len=max_len)
    model.summary()

    batch_size = 64
    steps_per_epoch = max(1, math.ceil(len(samples) / batch_size))
    generator = data_generator(image_features, samples, max_len, batch_size=batch_size)

    checkpoint = ModelCheckpoint(BEST_MODEL_PATH, monitor="loss", save_best_only=True, verbose=1)
    early_stop = EarlyStopping(monitor="loss", patience=3, restore_best_weights=True, verbose=1)

    print("Starting training...")
    model.fit(generator, steps_per_epoch=steps_per_epoch, epochs=20, callbacks=[checkpoint, early_stop], verbose=1)

    model.save(FINAL_MODEL_PATH)
    print(f"Training completed. Final model saved to {FINAL_MODEL_PATH}")


if __name__ == "__main__":
    train_model()

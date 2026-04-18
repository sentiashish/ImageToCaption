import argparse
import os

import numpy as np
from tensorflow.keras.applications.inception_v3 import InceptionV3, preprocess_input
from tensorflow.keras.models import Model, load_model
from tensorflow.keras.preprocessing.image import img_to_array, load_img
from tensorflow.keras.preprocessing.sequence import pad_sequences

from utils import BEST_MODEL_PATH, FINAL_MODEL_PATH, MAX_LEN_PATH, TOKENIZER_PATH, load_obj


def extract_single_image_features(image_path):
    base_model = InceptionV3(weights="imagenet", include_top=False, pooling="avg")
    model = Model(inputs=base_model.input, outputs=base_model.output)

    image = load_img(image_path, target_size=(299, 299))
    image = img_to_array(image)
    image = np.expand_dims(image, axis=0)
    image = preprocess_input(image)
    features = model.predict(image, verbose=0)
    return features[0]


def generate_caption(model, tokenizer, image_features, max_len):
    index_to_word = tokenizer.index_word
    start_token = tokenizer.word_index.get("startseq")
    end_token = tokenizer.word_index.get("endseq")

    if start_token is None or end_token is None:
        raise ValueError("Tokenizer is missing startseq/endseq tokens.")

    generated_tokens = [start_token]
    for _ in range(max_len - 1):
        padded_sequence = pad_sequences([generated_tokens], maxlen=max_len, padding="post")
        predictions = model.predict([np.asarray([image_features]), padded_sequence], verbose=0)
        next_token_probabilities = predictions[0, len(generated_tokens) - 1]
        next_token = int(np.argmax(next_token_probabilities))

        if next_token == end_token or next_token == 0:
            break
        generated_tokens.append(next_token)

    caption_words = []
    for token in generated_tokens[1:]:
        word = index_to_word.get(token, "")
        if word and word not in {"startseq", "endseq", "<unk>"}:
            caption_words.append(word)
    return " ".join(caption_words).strip()


def resolve_model_path(model_path=None):
    if model_path:
        return model_path
    if os.path.exists(BEST_MODEL_PATH):
        return BEST_MODEL_PATH
    return FINAL_MODEL_PATH


def main():
    parser = argparse.ArgumentParser(description="Generate a caption for an image")
    parser.add_argument("--image", required=True, help="Path to the input image")
    parser.add_argument("--model", default=None, help="Optional path to a saved Keras model")
    parser.add_argument("--max-len", type=int, default=None, help="Optional override for caption length")
    arguments = parser.parse_args()

    if not os.path.exists(arguments.image):
        raise FileNotFoundError(f"Image not found: {arguments.image}")

    model_path = resolve_model_path(arguments.model)
    if not os.path.exists(model_path):
        raise FileNotFoundError(f"Trained model not found: {model_path}")

    print("Loading model and tokenizer...")
    model = load_model(model_path)
    tokenizer = load_obj(TOKENIZER_PATH)

    max_len = arguments.max_len
    if max_len is None:
        try:
            max_len = int(np.load(MAX_LEN_PATH, allow_pickle=True).item())
        except Exception:
            max_len = 40

    print("Extracting image features...")
    image_features = extract_single_image_features(arguments.image)

    print("Generating caption...")
    caption = generate_caption(model, tokenizer, image_features, max_len=max_len)

    print("\n" + "=" * 50)
    print(f"Image: {arguments.image}")
    print(f"Generated Caption: {caption}")
    print("=" * 50)


if __name__ == "__main__":
    main()

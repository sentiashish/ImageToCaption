import argparse
import os
import re

import numpy as np
from tqdm import tqdm
from tensorflow.keras.applications.inception_v3 import InceptionV3, preprocess_input
from tensorflow.keras.models import Model
from tensorflow.keras.preprocessing.image import img_to_array, load_img
from tensorflow.keras.preprocessing.sequence import pad_sequences
from tensorflow.keras.preprocessing.text import Tokenizer

from utils import (
    CAPTIONS_FILE,
    CAPTIONS_PATH,
    FEATURES_PATH,
    IMAGES_DIR,
    MAX_LEN_PATH,
    TOKENIZER_PATH,
    VOCAB_SIZE_PATH,
    create_dirs,
    load_obj,
    resolve_captions_file,
    save_obj,
)

MAX_VOCAB_SIZE = 5000
MAX_CAPTION_LEN = 40


def clean_caption(caption):
    caption = caption.lower()
    caption = re.sub(r"[^a-z\s]", "", caption)
    caption = re.sub(r"\s+", " ", caption).strip()
    return f"startseq {caption} endseq"


def load_captions(caption_file):
    captions = {}
    with open(caption_file, "r", encoding="utf-8") as file_handle:
        for line in file_handle:
            line = line.strip()
            if not line:
                continue
            parts = line.split("\t")
            if len(parts) < 2:
                continue
            image_name = parts[0].split("#")[0]
            caption = clean_caption(parts[1])
            captions.setdefault(image_name, []).append(caption)
    return captions


def build_tokenizer(captions, max_vocab=MAX_VOCAB_SIZE):
    all_captions = [caption for caption_list in captions.values() for caption in caption_list]
    tokenizer = Tokenizer(num_words=max_vocab, oov_token="<unk>")
    tokenizer.fit_on_texts(all_captions)
    return tokenizer


def get_max_caption_len(captions):
    max_len = 0
    for caption_list in captions.values():
        for caption in caption_list:
            max_len = max(max_len, len(caption.split()))
    return min(max_len, MAX_CAPTION_LEN)


def extract_image_features(img_dir, image_names, batch_size=32):
    base_model = InceptionV3(weights="imagenet", include_top=False, pooling="avg")
    model = Model(inputs=base_model.input, outputs=base_model.output)

    features = {}
    for index in tqdm(range(0, len(image_names), batch_size), desc="Extracting features"):
        batch_names = image_names[index : index + batch_size]
        batch_images = []
        valid_names = []

        for image_name in batch_names:
            image_path = os.path.join(img_dir, image_name)
            if not os.path.exists(image_path):
                continue
            image = load_img(image_path, target_size=(299, 299))
            image = img_to_array(image)
            image = preprocess_input(image)
            batch_images.append(image)
            valid_names.append(image_name)

        if not batch_images:
            continue

        batch_images = np.asarray(batch_images)
        batch_features = model.predict(batch_images, verbose=0)
        for image_name, feature_vector in zip(valid_names, batch_features):
            features[image_name] = feature_vector

    return features


def prepare_data(force=False):
    create_dirs()

    if not force and all(
        os.path.exists(path)
        for path in [TOKENIZER_PATH, FEATURES_PATH, CAPTIONS_PATH, VOCAB_SIZE_PATH, MAX_LEN_PATH]
    ):
        tokenizer = load_obj(TOKENIZER_PATH)
        features = load_obj(FEATURES_PATH)
        captions = load_obj(CAPTIONS_PATH)
        vocab_size = int(np.load(VOCAB_SIZE_PATH, allow_pickle=True).item())
        max_len = int(np.load(MAX_LEN_PATH, allow_pickle=True).item())
        return captions, tokenizer, features, vocab_size, max_len

    captions_file = resolve_captions_file()
    if not os.path.exists(captions_file):
        raise FileNotFoundError(
            f"Caption file not found at {CAPTIONS_FILE} or {os.path.join(os.path.dirname(CAPTIONS_FILE), 'Flickr8k.token.txt')}. Place captions.txt in the expected folder."
        )

    print("Loading captions...")
    captions = load_captions(captions_file)
    print(f"Found {len(captions)} images with captions.")

    print("Building tokenizer...")
    tokenizer = build_tokenizer(captions)
    vocab_size = len(tokenizer.word_index) + 1
    max_len = get_max_caption_len(captions)

    print(f"Vocabulary size: {vocab_size}")
    print(f"Maximum caption length: {max_len}")

    image_names = list(captions.keys())
    print("Extracting image features...")
    features = extract_image_features(IMAGES_DIR, image_names)
    print(f"Extracted features for {len(features)} images.")

    save_obj(tokenizer, TOKENIZER_PATH)
    save_obj(features, FEATURES_PATH)
    save_obj(captions, CAPTIONS_PATH)
    np.save(VOCAB_SIZE_PATH, np.array(vocab_size))
    np.save(MAX_LEN_PATH, np.array(max_len))

    print("Preprocessing completed.")
    return captions, tokenizer, features, vocab_size, max_len


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Preprocess Flickr8k captions and image features")
    parser.add_argument("--force", action="store_true", help="Rebuild cached preprocessing artifacts")
    arguments = parser.parse_args()
    prepare_data(force=arguments.force)

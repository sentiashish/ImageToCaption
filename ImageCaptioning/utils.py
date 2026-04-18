import os
import pickle


ROOT_DIR = os.path.dirname(os.path.abspath(__file__))
DATA_DIR = os.path.join(ROOT_DIR, "data")
MODELS_DIR = os.path.join(ROOT_DIR, "models")
FEATURES_DIR = os.path.join(ROOT_DIR, "features")
FLICKR8K_DIR = os.path.join(DATA_DIR, "Flickr8k")
IMAGES_DIR = os.path.join(FLICKR8K_DIR, "Flickr8k_Dataset")
CAPTIONS_FILE = os.path.join(FLICKR8K_DIR, "Flickr8k_text", "captions.txt")
LEGACY_CAPTIONS_FILE = os.path.join(FLICKR8K_DIR, "Flickr8k_text", "Flickr8k.token.txt")
TOKENIZER_PATH = os.path.join(MODELS_DIR, "tokenizer.pkl")
FEATURES_PATH = os.path.join(FEATURES_DIR, "image_features.pkl")
CAPTIONS_PATH = os.path.join(FEATURES_DIR, "captions.pkl")
VOCAB_SIZE_PATH = os.path.join(FEATURES_DIR, "vocab_size.npy")
MAX_LEN_PATH = os.path.join(FEATURES_DIR, "max_caption_len.npy")
BEST_MODEL_PATH = os.path.join(MODELS_DIR, "best_model.keras")
FINAL_MODEL_PATH = os.path.join(MODELS_DIR, "final_model.keras")


def save_obj(obj, path):
    with open(path, "wb") as file_handle:
        pickle.dump(obj, file_handle)


def load_obj(path):
    with open(path, "rb") as file_handle:
        return pickle.load(file_handle)


def create_dirs():
    os.makedirs(MODELS_DIR, exist_ok=True)
    os.makedirs(FEATURES_DIR, exist_ok=True)
    os.makedirs(IMAGES_DIR, exist_ok=True)
    os.makedirs(os.path.dirname(CAPTIONS_FILE), exist_ok=True)


def resolve_captions_file():
    if os.path.exists(CAPTIONS_FILE):
        return CAPTIONS_FILE
    if os.path.exists(LEGACY_CAPTIONS_FILE):
        return LEGACY_CAPTIONS_FILE
    return CAPTIONS_FILE

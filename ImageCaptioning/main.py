import os
import subprocess
import sys


ROOT_DIR = os.path.dirname(os.path.abspath(__file__))
SAMPLE_IMAGE = os.path.join(ROOT_DIR, "data", "Flickr8k", "Flickr8k_Dataset", "1000268201_693b08cb0e.jpg")


def run_command(command):
    print(f"Running: {' '.join(command)}")
    subprocess.run(command, cwd=ROOT_DIR, check=True)


if __name__ == "__main__":
    print("===== IMAGE CAPTIONING PROJECT =====")
    python_executable = sys.executable

    print("\n[1/3] Preprocessing data...")
    run_command([python_executable, "preprocess.py"])

    print("\n[2/3] Training model...")
    run_command([python_executable, "train.py"])

    print("\n[3/3] Testing on a sample image...")
    if os.path.exists(SAMPLE_IMAGE):
        run_command([python_executable, "predict.py", "--image", SAMPLE_IMAGE])
    else:
        print("Sample image not found. Run prediction manually with your own image path.")

    print("\n===== PROJECT FINISHED =====")

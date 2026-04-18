# Image Captioning

Image Captioning with CNN + LSTM on Flickr8k. The model extracts visual features with InceptionV3 and generates a caption word by word using an LSTM decoder.

## Tech Stack

Python, TensorFlow/Keras, NumPy, InceptionV3, LSTM

## Folder Structure

```text
ImageCaptioning/
├── data/
├── features/
├── models/
├── preprocess.py
├── model.py
├── train.py
├── predict.py
├── main.py
└── requirements.txt
```

## Setup

```powershell
py -3.11 -m venv .venv
.\.venv\Scripts\Activate.ps1
pip install -r requirements.txt
```

Download Flickr8k from Kaggle and place it here:

```text
data/Flickr8k/Flickr8k_Dataset/
data/Flickr8k/Flickr8k_text/captions.txt
```

## Train

```bash
python preprocess.py
python train.py
```

## Predict

```bash
python predict.py --image "data/Flickr8k/Flickr8k_Dataset/1000268201_693b08cb0e.jpg"
```

## Example Output

```text
Image: 1000268201_693b08cb0e.jpg
Generated Caption: a little girl in a pink dress is climbing stairs

Image: 1001773457_577c3a7d70.jpg
Generated Caption: two dogs are playing on the road

Image: 1012212859_01547e3f17.jpg
Generated Caption: a white dog is standing near the water
```

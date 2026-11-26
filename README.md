# CNN Image Classifier in PyTorch

A small convolutional neural network that classifies CIFAR-10 images into 10 classes.
I built it to practise the full PyTorch workflow: loading data, building a model, training, evaluating and predicting.

## What it does

1. Downloads CIFAR-10 automatically (60,000 images, 32x32, 10 classes).
2. Applies random flips and crops to the training images.
3. Trains a 3-layer CNN with dropout, using Adam and cross-entropy loss.
4. Saves the model with the best test accuracy.
5. Shows overall accuracy and accuracy per class.
6. Predicts the class of any image you give it.

## Setup

```bash
pip install torch torchvision pillow
```

## Usage

```bash
python image_classifier.py train --epochs 10
python image_classifier.py evaluate
python image_classifier.py predict --image my_image.jpg
```

Training runs on a GPU automatically if one is available.

## Model

```
Conv(3->32) -> ReLU -> MaxPool
Conv(32->64) -> ReLU -> MaxPool
Conv(64->128) -> ReLU -> MaxPool
Flatten -> Linear(2048->256) -> ReLU -> Dropout(0.3) -> Linear(256->10)
```


## Tools

Python, PyTorch, torchvision, Pillow

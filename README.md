# CelebMatch

A neural network that predicts which celebrity you look like from a photo. The project trains a convolutional network on a dataset of ~105 actors and actresses and returns the predicted class with a confidence score.

## Features

- Train a model on your own dataset in `ImageFolder` format
- Save the best weights by validation accuracy (`best_model.pth`)
- Run inference on a single image with celebrity name and confidence output

## Project structure

```
CelebMatch/
├── data/                  # Dataset (not in git): one folder per celebrity
├── src/
│   ├── dataset.py         # Data loading, augmentations, train/val split
│   ├── models.py          # CelbNet architecture
│   ├── train.py           # Training loop
│   └── inference.py       # Image prediction
├── test_images/           # Sample images for testing
├── best_model.pth         # Best model weights (not in git)
└── requirements.txt
```

## Requirements

- Python 3.10+
- PyTorch and torchvision
- ~2 GB free disk space (more with the dataset)

A GPU is recommended for training; inference also runs on CPU.

## Installation

```bash
git clone <repo-url>
cd CelebMatch

python -m venv .venv
source .venv/bin/activate   # Windows: .venv\Scripts\activate

pip install -r requirements.txt
```

## Data preparation

The dataset lives in `data/` and follows the [ImageFolder](https://pytorch.org/vision/stable/generated/torchvision.datasets.ImageFolder.html) layout: one subdirectory per class, images inside each folder.

```
data/
├── Zendaya/
│   ├── photo1.jpg
│   └── photo2.jpg
├── Zac Efron/
│   └── ...
└── ...
```

Any format supported by PIL works (JPEG, PNG, etc.). Folder names become class labels.

Current dataset: **105 classes**, **~17,500 images** (~410 MB).

## Training

From the project root:

```bash
cd src
python train.py
```

Default hyperparameters:

| Parameter      | Value   |
|----------------|---------|
| Epochs         | 10      |
| Batch size     | 16      |
| Learning rate  | 1e-4    |
| Image size     | 128×128|
| Val split      | 20%     |

The best weights are saved to `best_model.pth` in the project root (relative to the working directory when the script is run).

To change hyperparameters, edit the `train()` call at the bottom of `train.py` or import the function in your own script.

## Inference

```bash
cd src
python inference.py
```

By default, the script looks for `test_images/test4.jpg`. Example output:

```
Result: You look like Zendaya | confidence: 87.32%
```

Programmatic usage:

```python
from inference import predict

name, confidence = predict(
    image_path="test_images/test.jpg",
    model_path="best_model.pth",
    data_dir="./data",
)
print(name, confidence)
```

`data_dir` is required to rebuild the class list in the same order as during training.

## Model architecture

`CelbNet` is a compact CNN:

1. Three blocks of `Conv2d → BatchNorm → ReLU → MaxPool` (64 → 128 → 256 channels)
2. `AdaptiveAvgPool2d(1×1)`
3. Classifier: `Linear(256→128) → ReLU → Dropout(0.5) → Linear(128→num_classes)`

Input: `3×128×128` tensor with ImageNet normalization.

## Notes

- `data/` and `*.pth` files are excluded from git — keep them locally or distribute separately.
- Train/val split is random by image index, without per-class stratification.
- `random_state=42` is fixed in `dataset.py` for reproducibility.
- `opencv-python` and `matplotlib` are listed in `requirements.txt` but are not used in the current code.

## License

Add a license before publishing the repository.

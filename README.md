# VisionFlow

**A modular computer vision library for image preprocessing, augmentation, and customizable model training — built with NumPy, OpenCV, and TensorFlow.**

> Built as part of **Hello FOSS**, the open-source mentorship programme by **WnCC, IIT Bombay**.

---

## What It Does

VisionFlow is a plug-and-play pipeline for image classification. Point it at a folder of labelled images, configure preprocessing and training in a single dict, and get back a trained model with a full evaluation report — in under 20 lines of code.

```
labelled images/          →   VisionFlow pipeline   →   trained model
    cats/                                                accuracy report
    dogs/                                                confusion matrix
    ...                                                  predictions CSV
```

---

## Features

| Module | What it does |
|--------|-------------|
| **Preprocessing** | Normalize, grayscale, resize, median filter, Gaussian blur, threshold (5 modes), histogram equalization, CLAHE |
| **Augmentation** | Horizontal/vertical flips, rotation, brightness, contrast, Gaussian noise, salt & pepper |
| **Models** | Custom CNN from scratch, or transfer learning with MobileNetV2, ResNet50, EfficientNetB0, VGG16 |
| **Trainer** | Adam optimizer, ModelCheckpoint, EarlyStopping, TensorBoard logging, MixUp regularization |
| **Postprocessing** | Accuracy, per-class precision/recall/F1, confusion matrix plot, predictions CSV, annotated image export |
| **Pipeline** | End-to-end orchestration — dataset creation → training → evaluation in one call |

---

## Quickstart

**Install dependencies:**
```bash
pip install tensorflow numpy opencv-python scipy matplotlib seaborn pandas tensorboard
```

**Organize your images:**
```
my_dataset/
    cats/   img001.jpg  img002.jpg  ...
    dogs/   img001.jpg  img002.jpg  ...
```

**Train:**
```python
from visionflow.pipeline import ClassificationPipeline
from visionflow.preprocessing import Preprocessor
from visionflow.postprocessing import Postprocessor

preprocessor = Preprocessor(config={
    "resize": {"height": 128, "width": 128},
    "histogram_equalize": True,
    "flip_horizontal": True,
    "normalize": True,
})

postprocessor = Postprocessor(config={
    "accuracy": True,
    "classification_report": True,
    "confusion_matrix": True,
    "save_csv": "results/predictions.csv",
})

pipeline = ClassificationPipeline(config={
    "data_path": "my_dataset/",
    "model_name": "MobileNetV2",   # or "simple_cnn", "ResNet50", "EfficientNetB0"
    "epochs": 10,
    "batch_size": 32,
    "learning_rate": 0.001,
    "checkpoint_path": "checkpoints/best_model.keras",
    "preprocessor": preprocessor,
    "postprocessor": postprocessor,
})

pipeline.run()
```

**Run the demo** (no real images needed — generates synthetic data):
```bash
python demo.py
```

---

## Preprocessing API

```python
from visionflow.preprocessing import (
    normalize_img,       # [0,255] uint8  →  [0,1] float32
    grayscale,           # RGB → single channel (weighted average)
    resize,              # nearest-neighbour resize via np.ix_
    median_filter,       # noise removal using sliding_window_view
    Gaussian_blur,       # Gaussian kernel convolution via scipy
    threshold,           # binary / binary_inv / trunc / tozero / tozero_inv
    adaptive_threshold,  # local mean thresholding per pixel
    histogram_equalize,  # CDF-based contrast enhancement
    clahe,               # clip-limited adaptive histogram equalization
)
```

## Augmentation API

```python
from visionflow import augmentation

augmentation.flip_horizontal(img)
augmentation.flip_vertical(img)
augmentation.rotate_image(img, angle=45)
augmentation.adjust_brightness(img, value=50)
augmentation.adjust_contrast(img, factor=1.5)
augmentation.add_gaussian_noise(img, sigma=25)
augmentation.add_salt_pepper(img, prob=0.02)
```

---

## Advanced: MixUp Training

MixUp (Zhang et al., 2018) trains on convex combinations of image pairs and their soft labels, acting as a strong regularizer.

```python
pipeline = ClassificationPipeline(config={
    ...
    "use_mixup": True,
    "mixup_alpha": 0.4,   # Beta distribution parameter — higher = more mixing
})
```

---

## CI/CD

Every push and pull request runs the GitHub Actions workflow in [`.github/workflows/ci.yml`](.github/workflows/ci.yml):

- **Lint** — Ruff checks for undefined names, unused imports
- **Test** — pytest on Python 3.10 and 3.11
- **Build** — `python -m build` + `twine check` to validate the package

---

## Project Structure

```
visionflow/
├── __init__.py          ← public API
├── preprocessing.py     ← image cleaning & enhancement
├── augmentation.py      ← data augmentation utilities
├── models.py            ← CNN builder + transfer learning
├── trainer.py           ← training loop, callbacks, MixUp
├── pipeline.py          ← end-to-end ClassificationPipeline
└── postprocessing.py    ← metrics, plots, CSV export

demo.py                  ← self-contained runnable demo
.github/workflows/ci.yml ← CI/CD pipeline
pyproject.toml           ← package metadata & dependencies
```

---

## License

[MIT](LICENSE)

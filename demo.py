"""
VisionFlow Demo
===============
A self-contained, runnable walkthrough of VisionFlow's capabilities.

What this script shows:
  1.  Preprocessing  — normalize, grayscale, median filter, Gaussian blur
  2.  Thresholding   — binary, adaptive
  3.  Histogram equalization & CLAHE
  4.  Augmentation   — flip, rotate, brightness/contrast, noise
  5.  Pipeline       — end-to-end training on synthetic data (simple_cnn)
  6.  Postprocessing — accuracy, classification report, confusion matrix

Run:
    python demo.py

Requirements:
    pip install tensorflow numpy opencv-python scipy matplotlib seaborn pandas
"""

import numpy as np
import matplotlib
matplotlib.use("Agg")          # headless – saves PNGs instead of opening windows
import matplotlib.pyplot as plt
import os, shutil

# ── Import VisionFlow modules ────────────────────────────────────────────────
from visionflow.preprocessing import (
    normalize_img, grayscale, median_filter, Gaussian_blur,
    threshold, adaptive_threshold,
    histogram_equalize, clahe,
)
from visionflow import augmentation
from visionflow.postprocessing import (
    compute_accuracy, classification_report, plot_confusion_matrix,
)


# ── Helper: Save a comparison grid ──────────────────────────────────────────
def save_grid(title, images_and_titles, filename):
    n = len(images_and_titles)
    fig, axes = plt.subplots(1, n, figsize=(4 * n, 4))
    if n == 1:
        axes = [axes]
    for ax, (img, label) in zip(axes, images_and_titles):
        display = img.astype(np.uint8) if img.dtype != np.float32 else img
        ax.imshow(display if display.ndim == 3 else display, cmap="gray" if display.ndim == 2 else None)
        ax.set_title(label, fontsize=9)
        ax.axis("off")
    fig.suptitle(title, fontsize=12, fontweight="bold")
    plt.tight_layout()
    out_path = os.path.join("demo_outputs", filename)
    plt.savefig(out_path, dpi=100)
    plt.close(fig)
    print(f"   ✓ Saved {out_path}")


os.makedirs("demo_outputs", exist_ok=True)

# ════════════════════════════════════════════════════════════════════════════
# 1.  SYNTHETIC IMAGE  (gradient + circle so operations are visible)
# ════════════════════════════════════════════════════════════════════════════
print("\n── 1. Creating synthetic test image ──────────────────────────────────")
H, W = 128, 128
img = np.zeros((H, W, 3), dtype=np.uint8)

# Horizontal gradient (R channel)
img[:, :, 0] = np.tile(np.linspace(0, 255, W, dtype=np.uint8), (H, 1))
# Vertical gradient (G channel)
img[:, :, 1] = np.tile(np.linspace(0, 255, H, dtype=np.uint8).reshape(-1, 1), (1, W))
# White circle (B channel)
cy, cx = H // 2, W // 2
Y, X = np.ogrid[:H, :W]
mask = (X - cx) ** 2 + (Y - cy) ** 2 <= (min(H, W) // 4) ** 2
img[mask, 2] = 255

print("   Synthetic image shape:", img.shape, "dtype:", img.dtype)


# ════════════════════════════════════════════════════════════════════════════
# 2.  PREPROCESSING
# ════════════════════════════════════════════════════════════════════════════
print("\n── 2. Preprocessing ──────────────────────────────────────────────────")

norm  = normalize_img(img)
gray  = grayscale(img)
med   = median_filter(img, ksize=5)
gauss = Gaussian_blur(img, sigma=2.0, ksize=5)

print(f"   normalize_img : min={norm.min():.3f}  max={norm.max():.3f}  (expect 0–1)")
print(f"   grayscale     : shape={gray.shape}  dtype={gray.dtype}")
print(f"   median_filter : shape={med.shape}")
print(f"   Gaussian_blur : shape={gauss.shape}")

save_grid(
    "Preprocessing Operations",
    [
        (img,  "Original"),
        (norm, "Normalized [0–1]"),
        (gray, "Grayscale"),
        (med,  "Median Filter k=5"),
        (gauss,"Gaussian Blur σ=2"),
    ],
    "1_preprocessing.png",
)


# ════════════════════════════════════════════════════════════════════════════
# 3.  THRESHOLDING
# ════════════════════════════════════════════════════════════════════════════
print("\n── 3. Thresholding ───────────────────────────────────────────────────")

gray_uint8 = gray  # already uint8 from grayscale()

bin_thresh  = threshold(gray_uint8, thresh=127, mode="binary")
bin_inv     = threshold(gray_uint8, thresh=127, mode="binary_inv")
tozero      = threshold(gray_uint8, thresh=127, mode="tozero")
adapt_thresh = adaptive_threshold(gray_uint8, block_size=15, C=5)

print(f"   binary threshold  : unique values = {np.unique(bin_thresh)}")
print(f"   binary_inv        : unique values = {np.unique(bin_inv)}")
print(f"   adaptive threshold: unique values = {np.unique(adapt_thresh)}")

save_grid(
    "Thresholding Methods",
    [
        (gray_uint8,  "Grayscale"),
        (bin_thresh,  "Binary (t=127)"),
        (bin_inv,     "Binary Inv (t=127)"),
        (tozero,      "ToZero (t=127)"),
        (adapt_thresh,"Adaptive (block=15)"),
    ],
    "2_thresholding.png",
)


# ════════════════════════════════════════════════════════════════════════════
# 4.  HISTOGRAM EQUALIZATION & CLAHE
# ════════════════════════════════════════════════════════════════════════════
print("\n── 4. Histogram Equalization ─────────────────────────────────────────")

# Intentionally dark image to make equalization visible
dark = (img.astype(np.float32) * 0.3).astype(np.uint8)
equalized = histogram_equalize(dark)
clahe_out  = clahe(dark, clip_limit=2.0, tile_grid_size=(4, 4))

print(f"   dark image   : mean pixel = {dark.mean():.1f}")
print(f"   equalized    : mean pixel = {equalized.mean():.1f}  (should be higher/more spread)")
print(f"   CLAHE        : mean pixel = {clahe_out.mean():.1f}")

save_grid(
    "Histogram Equalization",
    [
        (dark,       "Dark Input"),
        (equalized,  "Histogram Equalize"),
        (clahe_out,  "CLAHE"),
    ],
    "3_hist_equalization.png",
)

# Plot histogram before/after
fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(10, 3))
ax1.hist(dark.flatten(), bins=64, color="steelblue", alpha=0.8)
ax1.set_title("Histogram: Dark Input"); ax1.set_xlabel("Pixel value")
ax2.hist(equalized.flatten(), bins=64, color="tomato", alpha=0.8)
ax2.set_title("Histogram: After Equalization"); ax2.set_xlabel("Pixel value")
plt.tight_layout()
plt.savefig("demo_outputs/3b_histograms.png", dpi=100)
plt.close()
print("   ✓ Saved demo_outputs/3b_histograms.png")


# ════════════════════════════════════════════════════════════════════════════
# 5.  AUGMENTATION
# ════════════════════════════════════════════════════════════════════════════
print("\n── 5. Data Augmentation ──────────────────────────────────────────────")

h_flip    = augmentation.flip_horizontal(img)
v_flip    = augmentation.flip_vertical(img)
bright    = augmentation.adjust_brightness(img, value=60)
contrast  = augmentation.adjust_contrast(img, factor=1.5)
noise_g   = augmentation.add_gaussian_noise(img, sigma=20)
noise_sp  = augmentation.add_salt_pepper(img, prob=0.03)

print(f"   flip_horizontal   : shape={h_flip.shape}")
print(f"   adjust_brightness : mean before={img.mean():.1f}  after={bright.mean():.1f}")
print(f"   adjust_contrast   : std before={img.std():.1f}    after={contrast.std():.1f}")

save_grid(
    "Data Augmentation",
    [
        (img,       "Original"),
        (h_flip,    "H-Flip"),
        (v_flip,    "V-Flip"),
        (bright,    "Brightness +60"),
        (contrast,  "Contrast ×1.5"),
        (noise_g,   "Gaussian Noise"),
        (noise_sp,  "Salt & Pepper"),
    ],
    "4_augmentation.png",
)


# ════════════════════════════════════════════════════════════════════════════
# 6.  END-TO-END PIPELINE  (synthetic dataset, no real images needed)
# ════════════════════════════════════════════════════════════════════════════
print("\n── 6. End-to-End Pipeline (synthetic data) ───────────────────────────")

try:
    import tensorflow as tf
    from visionflow.pipeline import ClassificationPipeline
    from visionflow.preprocessing import Preprocessor
    from visionflow.postprocessing import Postprocessor

    # Build a tiny synthetic dataset: 2 classes (cats / dogs), 40 images each
    DUMMY_PATH = "demo_data"
    for cls in ["cats", "dogs"]:
        os.makedirs(os.path.join(DUMMY_PATH, cls), exist_ok=True)
    for i in range(40):
        tf.keras.utils.save_img(
            f"{DUMMY_PATH}/cats/cat_{i:03d}.jpg",
            (np.random.rand(64, 64, 3) * 255).astype(np.uint8),
        )
        tf.keras.utils.save_img(
            f"{DUMMY_PATH}/dogs/dog_{i:03d}.jpg",
            (np.random.rand(64, 64, 3) * 255).astype(np.uint8),
        )

    preprocessor = Preprocessor(config={
        "resize": {"height": 64, "width": 64},
        "histogram_equalize": True,
        "flip_horizontal": True,
        "normalize": True,
    })

    postprocessor = Postprocessor(config={
        "accuracy": True,
        "classification_report": True,
        "confusion_matrix": True,
        "save_csv": "demo_outputs/predictions.csv",
    })

    experiment = {
        "data_path": DUMMY_PATH,
        "model_name": "simple_cnn",
        "epochs": 3,
        "batch_size": 8,
        "learning_rate": 0.001,
        "checkpoint_path": "demo_outputs/checkpoints/best_model.keras",
        "tensorboard_log_dir": "demo_outputs/logs",
        "preprocessor": preprocessor,
        "postprocessor": postprocessor,
    }

    pipeline = ClassificationPipeline(config=experiment)
    history = pipeline.run()

    # Plot training curves
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(10, 4))
    ax1.plot(history.history["accuracy"], label="Train")
    ax1.plot(history.history["val_accuracy"], label="Val")
    ax1.set_title("Accuracy"); ax1.legend(); ax1.set_xlabel("Epoch")
    ax2.plot(history.history["loss"], label="Train")
    ax2.plot(history.history["val_loss"], label="Val")
    ax2.set_title("Loss"); ax2.legend(); ax2.set_xlabel("Epoch")
    plt.tight_layout()
    plt.savefig("demo_outputs/5_training_curves.png", dpi=100)
    plt.close()
    print("   ✓ Saved demo_outputs/5_training_curves.png")

    # Clean up synthetic data
    shutil.rmtree(DUMMY_PATH, ignore_errors=True)

except ImportError:
    print("   ⚠  TensorFlow not installed – skipping pipeline demo.")
    print("      Install with:  pip install tensorflow")


# ════════════════════════════════════════════════════════════════════════════
# DONE
# ════════════════════════════════════════════════════════════════════════════
print("\n══════════════════════════════════════════════════════════════════════")
print("  Demo complete!  All outputs saved to → demo_outputs/")
print("  Files generated:")
for f in sorted(os.listdir("demo_outputs")):
    print(f"    • {f}")
print("══════════════════════════════════════════════════════════════════════\n")

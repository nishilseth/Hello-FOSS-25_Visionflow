import tensorflow as tf
import cv2
import numpy as np
import os
from . import augmentation


def load_image(path):
    img = cv2.imread(path)
    # OpenCV loads in BGR, convert to RGB for consistency with other libraries
    img = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
    return img

def resize(img, new_height, new_width):
    # This is very slow, needs to be optimized
    resized_image = np.zeros((new_height, new_width, img.shape[2]), dtype=img.dtype)
    original_height, original_width = img.shape[:2]
    height_ratio = original_height / new_height
    width_ratio = original_width / new_width
    #coordinate grids for all pixels
    i_coord = np.arange(new_height) #[0, 1, ..., new_height - 1]
    j_coord = np.arange(new_width)

    x = (i_coord * height_ratio).astype(int)
    y = (j_coord * width_ratio).astype(int)

    resized_image = img[np.ix_(x, y)] # np.ix_ fits by indexing into the grid
    return resized_image

def grayscale(img):
    #Need to optimize
    height, width = img.shape[:2]
    gray_img = np.zeros((height, width), dtype=np.float32)

    # think of the constants as weights in a NN then,
    weights = np.array([0.2989, 0.5870, 0.1140])
    gray_img = np.dot(img, weights)
    return gray_img.astype(img.dtype)

def normalize_img(img):
    img = img.astype(np.float32)
    return img / 255.0


# ---------------------------------------------------------------------------
# Thresholding
# ---------------------------------------------------------------------------

def threshold(img, thresh: int = 127, max_val: int = 255, mode: str = "binary"):
    """
    Apply a fixed threshold to a grayscale (H×W) or RGB (H×W×3) image.

    Parameters
    ----------
    img      : NumPy array — uint8 grayscale or RGB
    thresh   : pixel value cut-off (0-255)
    max_val  : value assigned to pixels that pass the threshold
    mode     : one of
               "binary"      – pixels > thresh → max_val, else 0
               "binary_inv"  – pixels > thresh → 0,       else max_val
               "trunc"       – pixels > thresh → thresh,  else unchanged
               "tozero"      – pixels > thresh → unchanged, else 0
               "tozero_inv"  – pixels > thresh → 0,       else unchanged

    Returns
    -------
    Thresholded image with the same shape and dtype as *img*.
    """
    img_arr = np.array(img, dtype=np.float32)

    if mode == "binary":
        out = np.where(img_arr > thresh, max_val, 0)
    elif mode == "binary_inv":
        out = np.where(img_arr > thresh, 0, max_val)
    elif mode == "trunc":
        out = np.where(img_arr > thresh, thresh, img_arr)
    elif mode == "tozero":
        out = np.where(img_arr > thresh, img_arr, 0)
    elif mode == "tozero_inv":
        out = np.where(img_arr > thresh, 0, img_arr)
    else:
        raise ValueError(
            f"Unknown threshold mode '{mode}'. "
            "Choose from: binary, binary_inv, trunc, tozero, tozero_inv."
        )

    return out.astype(img.dtype)


def adaptive_threshold(img, block_size: int = 11, C: int = 2, mode: str = "binary"):
    """
    Adaptive thresholding: threshold is computed per pixel as the local mean
    of its (block_size × block_size) neighbourhood minus constant *C*.

    Works on grayscale images (H×W).  For RGB input the luminance channel
    (weighted average) is used and the result is returned as a 2-D mask.

    Parameters
    ----------
    img        : NumPy uint8 array — grayscale (H×W) or RGB (H×W×3)
    block_size : odd integer — size of the local neighbourhood
    C          : constant subtracted from the local mean
    mode       : "binary" or "binary_inv"

    Returns
    -------
    uint8 binary image (H×W).
    """
    if block_size % 2 == 0 or block_size < 3:
        raise ValueError("block_size must be an odd integer ≥ 3.")

    # Convert RGB to grayscale if necessary
    if img.ndim == 3:
        gray = grayscale(img)
    else:
        gray = img.astype(np.float32)

    pad = block_size // 2
    padded = np.pad(gray, pad, mode="reflect")

    from numpy.lib.stride_tricks import sliding_window_view
    windows = sliding_window_view(padded, (block_size, block_size))   # (H, W, k, k)
    local_mean = windows.mean(axis=(-2, -1))

    local_thresh = local_mean - C

    if mode == "binary":
        out = np.where(gray > local_thresh, 255, 0)
    elif mode == "binary_inv":
        out = np.where(gray > local_thresh, 0, 255)
    else:
        raise ValueError("mode must be 'binary' or 'binary_inv'.")

    return out.astype(np.uint8)


# ---------------------------------------------------------------------------
# Histogram Equalization
# ---------------------------------------------------------------------------

def histogram_equalize(img):
    """
    Histogram equalization – redistributes pixel intensities so that the
    output image uses the full [0, 255] range more uniformly.  This enhances
    contrast, especially in images that are over- or under-exposed.

    Works channel-by-channel for RGB images so colour balance is preserved.

    Parameters
    ----------
    img : NumPy uint8 array — grayscale (H×W) or RGB (H×W×3)

    Returns
    -------
    Equalized image with the same shape and dtype.
    """
    img_arr = np.array(img, dtype=np.uint8)

    def _equalize_channel(channel):
        # 1. Compute the normalised histogram (pdf)
        hist, _ = np.histogram(channel.flatten(), bins=256, range=(0, 256))
        pdf = hist / hist.sum()

        # 2. Cumulative distribution function (cdf)
        cdf = np.cumsum(pdf)

        # 3. Map original intensities → equalized intensities
        # Scale CDF to [0, 255] and round to nearest integer
        lut = np.round(cdf * 255).astype(np.uint8)
        return lut[channel]

    if img_arr.ndim == 2:
        return _equalize_channel(img_arr)
    else:
        equalized = np.zeros_like(img_arr)
        for c in range(img_arr.shape[2]):
            equalized[:, :, c] = _equalize_channel(img_arr[:, :, c])
        return equalized


def clahe(img, clip_limit: float = 2.0, tile_grid_size: tuple = (8, 8)):
    """
    Contrast Limited Adaptive Histogram Equalization (CLAHE).

    Unlike global histogram equalization, CLAHE operates on small tiles of
    the image and clips the histogram at *clip_limit* to avoid amplifying
    noise.  The redistribution of clipped pixels is spread uniformly.

    Works on grayscale images; for RGB the equalization is applied to each
    channel independently.

    Parameters
    ----------
    img            : NumPy uint8 array — grayscale (H×W) or RGB (H×W×3)
    clip_limit     : contrast-limiting threshold (higher → more contrast)
    tile_grid_size : (rows, cols) number of tiles to divide image into

    Returns
    -------
    CLAHE-enhanced image with the same shape and dtype.
    """
    img_arr = np.array(img, dtype=np.uint8)
    tile_rows, tile_cols = tile_grid_size

    def _clahe_channel(ch):
        H, W = ch.shape
        # Pad so the image divides evenly into tiles
        pad_h = (-H) % tile_rows
        pad_w = (-W) % tile_cols
        padded = np.pad(ch, ((0, pad_h), (0, pad_w)), mode="reflect")
        PH, PW = padded.shape

        tile_h = PH // tile_rows
        tile_w = PW // tile_cols

        # Build a LUT for each tile
        luts = np.zeros((tile_rows, tile_cols, 256), dtype=np.uint8)
        for r in range(tile_rows):
            for c in range(tile_cols):
                tile = padded[r * tile_h:(r + 1) * tile_h,
                              c * tile_w:(c + 1) * tile_w]
                hist, _ = np.histogram(tile.flatten(), bins=256, range=(0, 256))

                # Clip & redistribute excess
                excess = np.sum(np.maximum(hist - clip_limit * tile.size / 256, 0))
                hist = np.minimum(hist, clip_limit * tile.size / 256)
                hist += excess / 256

                cdf = np.cumsum(hist / hist.sum())
                luts[r, c] = np.round(cdf * 255).astype(np.uint8)

        # Apply and interpolate between neighbouring tile LUTs (bilinear)
        out = np.zeros_like(padded, dtype=np.uint8)
        for r in range(tile_rows):
            for c in range(tile_cols):
                r0, r1 = r * tile_h, (r + 1) * tile_h
                c0, c1 = c * tile_w, (c + 1) * tile_w
                tile_pixels = padded[r0:r1, c0:c1]
                out[r0:r1, c0:c1] = luts[r, c][tile_pixels]

        return out[:H, :W]

    if img_arr.ndim == 2:
        return _clahe_channel(img_arr)
    else:
        result = np.zeros_like(img_arr)
        for c in range(img_arr.shape[2]):
            result[:, :, c] = _clahe_channel(img_arr[:, :, c])
        return result

#taking median of its surrounding k*k box and updating
def median_filter(img, ksize=3):
    pad = ksize // 2
    #Only takes rgb images
    #border edge cases are not handled
    #for the border cases issue_2, mode symmetric can be used instead of reflect 
    padded_img = np.pad(img, [(pad, pad), (pad, pad), (0, 0)], mode='symmetric')
    '''
    Now its a CNN related problem where we look into strides.
    like a window sliding across all the dim, extract the subsets 
    '''
    from numpy.lib.stride_tricks import sliding_window_view as win_view
    windows = win_view(padded_img, (ksize, ksize), axis=(0, 1))
    out = np.median(windows, axis=(3, 4))
    return out.astype(img.dtype)

#creating gaussian kernel
def Gaussian_kernel(ksize, sigma):
    ax = np.linspace(-(ksize // 2), ksize // 2, ksize)
    xx, yy = np.meshgrid(ax, ax)
    kernel = np.exp(-(xx**2 + yy**2) / (2 * sigma**2))
    return kernel / np.sum(kernel)

#
def Gaussian_blur(img, sigma, ksize = 3):
    #Only takes rgb images
    
    kernel = Gaussian_kernel(ksize, sigma)
    pad = ksize // 2
    # standard problem can be handeled using scipy for convolution
    #issue_2 the opencv's reflect doesn't take edges while scipy's mode = reflect takes the whole thing so...
    padded_img = np.pad(img, [(pad, pad), (pad, pad), (0, 0)], mode = 'reflect')
    from scipy.ndimage import convolve
    out = np.zeros_like(img, dtype=np.float32)
    for c in range(img.shape[2]):
        #convolve our padded_image then crop it to original size
        convolved = convolve(padded_img[:, :, c], kernel, mode = 'constant', cval = 0)
        #extract centre region i.e. remove padding 
        out[:, :, c] = convolved[pad: -pad, pad: -pad]
    return out.astype(img.dtype)



class Preprocessor:
    # Let a user preprocess with custom configurations given by them
    def __init__(self, config: dict):
        self.config = config

    def process(self, image_path_tensor):
        image_path = image_path_tensor.numpy().decode('utf-8')
        img = load_image(image_path)

        if "resize" in self.config:
            params = self.config["resize"]
            img = resize(img, new_height=params["height"], new_width=params["width"])

        if self.config.get("flip_horizontal", False) and np.random.rand() > 0.5:
            img = augmentation.flip_horizontal(img)

        if "adjust_brightness" in self.config:
            params = self.config["adjust_brightness"]
            value = np.random.randint(-params.get("value", 30), params.get("value", 30))
            img = augmentation.adjust_brightness(img, value=value)

        if "median_filter" in self.config:
            params = self.config["median_filter"]
            img = median_filter(img, ksize=params.get("ksize", 3))

        if "gaussian_blur" in self.config:
            params = self.config["gaussian_blur"]
            img = Gaussian_blur(img, ksize=params.get("ksize", 3), sigma=params.get("sigma", 1.0))

        if self.config.get("grayscale", False):
            img = grayscale(img)
            img = np.stack([img]*3, axis=-1)

        if "threshold" in self.config:
            params = self.config["threshold"]
            img = threshold(
                img,
                thresh=params.get("thresh", 127),
                max_val=params.get("max_val", 255),
                mode=params.get("mode", "binary"),
            )
            # Keep shape (H, W, 3) so the pipeline stays consistent
            if img.ndim == 2:
                img = np.stack([img] * 3, axis=-1)

        if self.config.get("histogram_equalize", False):
            img = histogram_equalize(img)

        if self.config.get("clahe", False):
            params = self.config["clahe"] if isinstance(self.config["clahe"], dict) else {}
            img = clahe(
                img,
                clip_limit=params.get("clip_limit", 2.0),
                tile_grid_size=tuple(params.get("tile_grid_size", [8, 8])),
            )

        if self.config.get("normalize", False):
            img = normalize_img(img)

        return img.astype(np.float32)

#Create a dataset from a directory path with images already placed in folders. Eg- directory has 2 folders cats and dogs with images of each.
def create_dataset_from_directory(data_path: str, batch_size: int, preprocessor: Preprocessor):
    class_names = sorted([d for d in os.listdir(data_path) if os.path.isdir(os.path.join(data_path, d))])
    class_map = {name: i for i, name in enumerate(class_names)}

    filepaths = []
    labels = []
    for class_name in class_names:
        class_dir = os.path.join(data_path, class_name)
        for filename in os.listdir(class_dir):
            filepaths.append(os.path.join(class_dir, filename))
            labels.append(class_map[class_name])

    dataset = tf.data.Dataset.from_tensor_slices((filepaths, labels))
    dataset = dataset.shuffle(buffer_size=len(filepaths))

    def apply_custom_preprocessing(path, label):
        img_h = preprocessor.config["resize"]["height"]
        img_w = preprocessor.config["resize"]["width"]

        image = tf.py_function(func=preprocessor.process, inp=[path], Tout=tf.float32)

        image.set_shape((img_h, img_w, 3))
        return image, label

    dataset = dataset.map(apply_custom_preprocessing, num_parallel_calls=tf.data.AUTOTUNE)

    dataset = dataset.batch(batch_size)
    dataset = dataset.prefetch(buffer_size=tf.data.AUTOTUNE)

    print(f"Dataset created using preprocessor.")
    return dataset

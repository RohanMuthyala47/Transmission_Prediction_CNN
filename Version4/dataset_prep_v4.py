import os
import cv2
import numpy as np
from pathlib import Path
from tqdm import tqdm   # ✅ for progress bar visualization


# ------------------------------------------------------------
# Step 1: Compute Dark Channel
# ------------------------------------------------------------
def get_dark_channel(img, patch_size=15):
    """
    Compute the dark channel of an image (used in atmospheric light estimation).

    Args:
        img (ndarray): Input hazy RGB image, float32 in [0, 1].
        patch_size (int): Size of the local patch used for morphological erosion.
                          Larger patch_size captures bigger haze regions.

    Returns:
        dark_channel (ndarray): Grayscale image of the same height/width as input,
                                containing the dark channel values.
    """
    # Take minimum across RGB channels → highlight the darkest pixels per location
    min_channel = np.min(img, axis=2)

    # Use morphological erosion (min filter) with a square kernel
    kernel = cv2.getStructuringElement(cv2.MORPH_RECT, (patch_size, patch_size))
    dark_channel = cv2.erode(min_channel, kernel)

    return dark_channel


# ------------------------------------------------------------
# Step 2: Estimate Atmospheric Light
# ------------------------------------------------------------
def estimate_atmospheric_light(img, dark_channel, top_percent=0.001):
    """
    Estimate the global atmospheric light (A) using the Dark Channel Prior.

    Algorithm:
      1. Find the brightest pixels in the dark channel.
      2. Among those, pick the pixel in the hazy image with the highest intensity.
      3. That pixel is assumed to represent atmospheric light.

    Args:
        img (ndarray): Hazy RGB image, float32 in [0, 1].
        dark_channel (ndarray): Precomputed dark channel of the hazy image.
        top_percent (float): Fraction of brightest pixels in the dark channel to consider.

    Returns:
        A (ndarray): Estimated atmospheric light as a 3-element RGB vector.
    """
    H, W = dark_channel.shape
    num_pixels = H * W
    num_top = max(int(num_pixels * top_percent), 1)

    # Flatten dark channel and get indices of top brightest pixels
    flat_indices = np.argsort(dark_channel.ravel())[::-1]
    top_indices = flat_indices[:num_top]

    # Among these candidates, select the hazy pixel with maximum intensity
    brightest = None
    max_intensity = -1
    for idx in top_indices:
        y, x = divmod(idx, W)
        intensity = img[y, x].sum()  # sum of RGB values
        if intensity > max_intensity:
            max_intensity = intensity
            brightest = img[y, x]

    return brightest.astype(np.float32)


# ------------------------------------------------------------
# Step 3: Compute Transmission Map
# ------------------------------------------------------------
def compute_transmission(hazy, gt, A):
    """
    Compute the transmission map using the formula:
        t(x) = (I(x) - A) / (J(x) - A)

    Args:
        hazy (ndarray): Hazy image (H, W, 3), float32 in [0, 1].
        gt (ndarray): Ground-truth clear image (H, W, 3), float32 in [0, 1].
        A (ndarray): Atmospheric light (3,).

    Returns:
        t (ndarray): Transmission map (H, W), values clipped to [0, 1].
    """
    eps = 1e-6  # small value to prevent division by zero

    # Apply formula channel-wise
    num = hazy - A
    den = gt - A
    t = num / (den + eps)

    # Transmission is usually treated as grayscale → take mean across channels
    t = np.mean(t, axis=2)

    # Clip to valid range
    t = np.clip(t, 0, 1)

    return t


# ------------------------------------------------------------
# Step 4: Process Full Dataset
# ------------------------------------------------------------
def process_dataset(hazy_dir, gt_dir, out_dir, patch_size=15):
    """
    Process a dataset directory and compute transmission maps for each image pair.

    Args:
        hazy_dir (str): Path to hazy images directory.
        gt_dir (str): Path to ground-truth (clear) images directory.
        out_dir (str): Path where transmission maps will be saved.
        patch_size (int): Patch size for dark channel computation.
    """
    os.makedirs(out_dir, exist_ok=True)  # Create output directory if missing
    hazy_files = sorted(Path(hazy_dir).glob("*.*"))  # Get all hazy image files

    # tqdm provides a nice progress bar while processing
    for hazy_path in tqdm(hazy_files, desc=f"Processing {hazy_dir}"):
        fname = hazy_path.name
        gt_path = Path(gt_dir) / fname

        # Skip if ground-truth file is missing
        if not gt_path.exists():
            print(f"Skipping {fname}: no GT found")
            continue

        # Load hazy and GT images (BGR → RGB, then normalize to [0, 1])
        hazy = cv2.imread(str(hazy_path))[:, :, ::-1] / 255.0
        gt = cv2.imread(str(gt_path))[:, :, ::-1] / 255.0

        # Step 1: Dark channel
        dark_channel = get_dark_channel(hazy, patch_size=patch_size)

        # Step 2: Atmospheric light estimation
        A = estimate_atmospheric_light(hazy, dark_channel)

        # Step 3: Transmission computation
        t_map = compute_transmission(hazy, gt, A)

        # Save transmission map as grayscale PNG
        out_path = Path(out_dir) / fname
        cv2.imwrite(str(out_path), (t_map * 255).astype(np.uint8))


# ------------------------------------------------------------
# Step 5: Main Script
# ------------------------------------------------------------
if __name__ == "__main__":
    train_hazy = r"C:\Users\Rohan\Downloads\archive\RESIDE-6K\training\hazy"
    train_gt = r"C:\Users\Rohan\Downloads\archive\RESIDE-6K\training\ground_truth"
    test_hazy = r"C:\Users\Rohan\Downloads\archive\RESIDE-6K\testing\hazy"
    test_gt = r"C:\Users\Rohan\Downloads\archive\RESIDE-6K\testing\ground_truth"

    out_train = r"C:\Users\Rohan\Downloads\archive\RESIDE-6K\training\transmission"
    out_test = r"C:\Users\Rohan\Downloads\archive\RESIDE-6K\testing\transmission"

    # Generate transmission maps for training and testing sets
    process_dataset(train_hazy, train_gt, out_train, patch_size=15)
    process_dataset(test_hazy, test_gt, out_test, patch_size=15)

    print("✅ Transmission maps generated with atmospheric light estimation.")

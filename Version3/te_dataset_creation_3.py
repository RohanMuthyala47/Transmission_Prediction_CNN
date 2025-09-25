import os
import cv2
import numpy as np
from tqdm import tqdm

# ================= Functions =================

def get_dark_channel(img, patch_size):
    min_channel = np.min(img, axis=2)
    kernel = cv2.getStructuringElement(cv2.MORPH_RECT, (patch_size, patch_size))
    dark_channel = cv2.erode(min_channel, kernel)
    return dark_channel

def estimate_atmospheric_light(img, dark_channel):
    num_pixels = dark_channel.size
    top_pixels = int(0.001 * num_pixels)

    flat_dark = dark_channel.ravel()
    flat_img = img.reshape((-1, 3))

    indices = np.argsort(flat_dark)[-top_pixels:]
    A = np.max(flat_img[indices], axis=0)
    return A

def guided_filter(I, p, r, eps):
    mean_I = cv2.boxFilter(I, ddepth=-1, ksize=(r, r))
    mean_p = cv2.boxFilter(p, ddepth=-1, ksize=(r, r))
    corr_I = cv2.boxFilter(I * I, ddepth=-1, ksize=(r, r))
    corr_Ip = cv2.boxFilter(I * p, ddepth=-1, ksize=(r, r))

    var_I = corr_I - mean_I * mean_I
    cov_Ip = corr_Ip - mean_I * mean_p

    a = cov_Ip / (var_I + eps)
    b = mean_p - a * mean_I

    mean_a = cv2.boxFilter(a, ddepth=-1, ksize=(r, r))
    mean_b = cv2.boxFilter(b, ddepth=-1, ksize=(r, r))

    return mean_a * I + mean_b

def compute_transmission_map(hazy_img, patch_size=35, omega=0.9, t0=0.1, r=61, eps=0.001):
    dark_channel = get_dark_channel(hazy_img, patch_size)
    A = estimate_atmospheric_light(hazy_img, dark_channel)

    raw_transmission = 1 - omega * dark_channel
    gray_img = cv2.cvtColor((hazy_img*255).astype(np.uint8), cv2.COLOR_RGB2GRAY) / 255.0
    refined_transmission = guided_filter(gray_img, raw_transmission, r, eps)

    refined_transmission = np.maximum(refined_transmission, t0)
    return refined_transmission


# ================= Dataset Processing =================

def process_dataset(hazy_dir, save_dir):
    os.makedirs(save_dir, exist_ok=True)
    hazy_files = [f for f in os.listdir(hazy_dir) if f.lower().endswith(('.jpg', '.png', '.jpeg'))]

    for fname in tqdm(hazy_files, desc=f"Processing {hazy_dir}"):
        img_path = os.path.join(hazy_dir, fname)

        hazy_img = cv2.imread(img_path)
        if hazy_img is None:
            continue
        hazy_img = cv2.cvtColor(hazy_img, cv2.COLOR_BGR2RGB).astype(np.float32) / 255.0

        transmission_map = compute_transmission_map(hazy_img)

        # Save as grayscale PNG
        save_path = os.path.join(save_dir, os.path.splitext(fname)[0] + "_tmap.png")
        cv2.imwrite(save_path, (transmission_map * 255).astype(np.uint8))


# ================= Main =================

if __name__ == "__main__":
    # Update paths to your dataset
    train_hazy_dir = r"C:\Users\Rohan\Downloads\archive\RESIDE-6K\training\hazy"
    test_hazy_dir  = r"C:\Users\Rohan\Downloads\archive\RESIDE-6K\testing\hazy"

    train_save_dir = r"C:\Users\Rohan\Downloads\archive\RESIDE-6K\training\transmission"
    test_save_dir  = r"C:\Users\Rohan\Downloads\archive\RESIDE-6K\testing\transmission"

    process_dataset(train_hazy_dir, train_save_dir)
    process_dataset(test_hazy_dir, test_save_dir)

    print("✅ Transmission maps saved successfully!")

import os
import cv2
import numpy as np
from tqdm import tqdm
import imageio.v2 as imageio  # to save float PNGs

# --------------------------
# Your functions (unchanged)
# --------------------------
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

def dehaze_image(hazy_img, patch_size=5, omega=0.9375, t0=0.1, r=5, eps=0.003):
    dark_channel = get_dark_channel(hazy_img, patch_size)
    A = estimate_atmospheric_light(hazy_img, dark_channel)

    raw_transmission = 1 - omega * dark_channel
    gray_img = cv2.cvtColor((hazy_img*255).astype(np.uint8), cv2.COLOR_RGB2GRAY) / 255.0
    refined_transmission = guided_filter(gray_img, raw_transmission, r, eps)

    refined_transmission = np.maximum(refined_transmission, t0)

    dehazed_img = (hazy_img - A) / refined_transmission[..., None] + A
    dehazed_img = np.clip(dehazed_img, 0, 1)

    return dehazed_img, refined_transmission

# --------------------------
# Dataset processing
# --------------------------
def process_dataset(input_dir, output_dir):
    os.makedirs(output_dir, exist_ok=True)
    image_files = [f for f in os.listdir(input_dir) if f.lower().endswith(('.jpg', '.png', '.jpeg'))]

    for img_file in tqdm(image_files, desc=f"Processing {os.path.basename(input_dir)}"):
        img_path = os.path.join(input_dir, img_file)
        hazy_img = cv2.imread(img_path)
        if hazy_img is None:
            continue

        hazy_img = cv2.cvtColor(hazy_img, cv2.COLOR_BGR2RGB)
        hazy_img = hazy_img.astype(np.float32) / 255.0

        _, transmission_map = dehaze_image(hazy_img)

        # Save transmission map exactly as in plt.imshow (float32, grayscale PNG)
        out_path = os.path.join(output_dir, os.path.splitext(img_file)[0] + "_transmission.png")
        imageio.imwrite(out_path, (transmission_map * 255).astype(np.uint8))  # lossless PNG

# --------------------------
# Main script
# --------------------------
if __name__ == "__main__":
    train_hazy_dir = r"C:\Users\Rohan\Downloads\archive\RESIDE-6K\training\hazy"
    test_hazy_dir = r"C:\Users\Rohan\Downloads\archive\RESIDE-6K\testing\hazy"

    train_output_dir = r"C:\Users\Rohan\Downloads\archive\RESIDE-6K\Transmission\training"
    test_output_dir = r"C:\Users\Rohan\Downloads\archive\RESIDE-6K\Transmission\testing"

    process_dataset(train_hazy_dir, train_output_dir)
    process_dataset(test_hazy_dir, test_output_dir)

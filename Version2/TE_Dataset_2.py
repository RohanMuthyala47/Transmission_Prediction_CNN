import cv2
import numpy as np
import os
from tqdm import tqdm


# ---------- Dark Channel Prior Functions ----------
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

def compute_transmission(hazy_img, patch_size=25, omega=0.9, t0=0.1, r=61, eps=0.001):
    dark_channel = get_dark_channel(hazy_img, patch_size)
    A = estimate_atmospheric_light(hazy_img, dark_channel)

    raw_transmission = 1 - omega * dark_channel
    gray_img = cv2.cvtColor((hazy_img * 255).astype(np.uint8), cv2.COLOR_RGB2GRAY) / 255.0
    refined_transmission = guided_filter(gray_img, raw_transmission, r, eps)

    refined_transmission = np.maximum(refined_transmission, t0)
    return refined_transmission


# ---------- Batch Processing ----------
input_folder = r"C:\Users\Rohan\Downloads\archive\RESIDE-6K\training\hazy"
output_folder = r"C:\Users\Rohan\Downloads\archive\RESIDE-6K\training\transmission"
os.makedirs(output_folder, exist_ok=True)

# Process all images in dataset
for filename in tqdm(os.listdir(input_folder)):
    if filename.lower().endswith(('.jpg', '.jpeg', '.png', '.bmp')):
        filepath = os.path.join(input_folder, filename)

        hazy_img = cv2.imread(filepath)
        hazy_img = cv2.cvtColor(hazy_img, cv2.COLOR_BGR2RGB)
        hazy_img = hazy_img.astype(np.float32) / 255.0

        transmission_map = compute_transmission(hazy_img, patch_size=61)

        # Save transmission map as grayscale uint8
        out_path = os.path.join(output_folder, f"{os.path.splitext(filename)[0]}_transmission.jpg")
        cv2.imwrite(out_path, (transmission_map * 255).astype(np.uint8))

print("✅ Transmission maps computed and saved successfully!")

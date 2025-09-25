import cv2
import numpy as np
import matplotlib.pyplot as plt

# -----------------------------
# Dark Channel and Guided Filter
# -----------------------------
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

# -----------------------------
# Simple formula: t = (I-A)/(J-A)
# -----------------------------
def transmission_simple(hazy_img, gt_img, A):
    I = hazy_img.astype(np.float32)
    J = gt_img.astype(np.float32)
    # Compute t = (I-A)/(J-A), clamp sky regions
    t = np.where(np.abs(J - A) < 1e-7, 0, (I - A) / (J - A + 1e-6))
    t = np.clip(t, 0, 1)
    t_map = np.mean(t, axis=2)
    return t_map

# -----------------------------
# Dehaze using transmission map
# -----------------------------
def dehaze_image(hazy_img, trans_map, A, t0=0.1):
    J = (hazy_img - A) / np.maximum(trans_map[..., None], t0) + A
    J = np.clip(J, 0, 1)
    return J

# -----------------------------
# Load Images
# -----------------------------
hazy_path = r"C:\Users\Rohan\Downloads\archive\RESIDE-6K\training\hazy\2.jpg"
gt_path   = r"C:\Users\Rohan\Downloads\archive\RESIDE-6K\training\ground_truth\2.jpg"

hazy_img = cv2.imread(hazy_path)
hazy_img = cv2.cvtColor(hazy_img, cv2.COLOR_BGR2RGB)
hazy_img = hazy_img.astype(np.float32) / 255.0

gt_img = cv2.imread(gt_path)
gt_img = cv2.cvtColor(gt_img, cv2.COLOR_BGR2RGB)
gt_img = gt_img.astype(np.float32) / 255.0

# -----------------------------
# Compute Transmissions
# -----------------------------
trans_simple_map = transmission_simple(hazy_img, gt_img,
                                      A=np.max(hazy_img, axis=(0,1)))  # Use max of hazy for A

# -----------------------------
# Dehazed image using simple transmission
# -----------------------------
dehazed_img = dehaze_image(hazy_img, trans_simple_map,
                           A=np.max(hazy_img, axis=(0,1)))

# -----------------------------
# Display 5 results
# -----------------------------
plt.figure(figsize=(20,6))

plt.subplot(1,5,1)
plt.imshow(hazy_img)
plt.title("Hazy Image")
plt.axis('off')

plt.subplot(1,5,2)
plt.imshow(gt_img)
plt.title("GT Image")
plt.axis('off')

plt.subplot(1,5,3)
plt.imshow(trans_simple_map, cmap='gray')
plt.title("Transmission (I-A)/(J-A)")
plt.axis('off')

plt.subplot(1,5,4)
plt.imshow(dehazed_img)
plt.title("Dehazed Image (I-A)/(J-A)")
plt.axis('off')

plt.show()

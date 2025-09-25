#!/usr/bin/env python3
"""
tinytransnet_dehazing.py

Complete dehazing pipeline using trained TinyTransNet model:
1. Load trained model from .pth file
2. Predict transmission map using sliding window inference
3. Estimate atmospheric light
4. Apply dehazing using atmospheric scattering model inversion
5. Save dehazed results

Modified for direct PyCharm execution - edit the DEHAZING_CONFIG section below with your paths.
"""

import os
import numpy as np
from PIL import Image, ImageEnhance
import torch
import torch.nn as nn
from glob import glob
import cv2
from tqdm import tqdm
from argparse import Namespace
import argparse

# ===================================================================
# ✅ DEHAZING CONFIG (edit this section only for PyCharm direct run)
# ===================================================================
DEHAZING_CONFIG = Namespace(
    model_path=r"C:\Users\Rohan\PycharmProjects\Transmission_CNN_Accelerator\Version6\out\best_tiny_transnet.pth",
    input_dir=r"C:\Users\Rohan\PycharmProjects\Transmission_CNN_Accelerator\hazy_images",
    output_dir=r"C:\Users\Rohan\PycharmProjects\Transmission_CNN_Accelerator\results",
    input_image=r"C:\Users\Rohan\Documents\Images\forest_road.jpeg",
    save_intermediate=True,
    extensions="png,jpg,jpeg,bmp,tiff"
)
#r"C:\Users\Rohan\Downloads\archive\RESIDE-6K\training\hazy\64.jpg"
#"C:\Users\Rohan\Documents\Images\mountain.jpg"

# Model configuration (must match training)
PATCH = 5
HALF = PATCH // 2
DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")


# ==============================================================
# 🔹 TinyTransNet Model
# ==============================================================
class TinyTransNet(nn.Module):
    """Tiny transmission network - must match training architecture exactly"""
    def __init__(self):
        super().__init__()
        self.conv1 = nn.Conv2d(3, 12, kernel_size=3, padding=1, bias=True)
        self.conv2 = nn.Conv2d(12, 6, kernel_size=3, padding=1, bias=True)
        self.conv3 = nn.Conv2d(6, 6, kernel_size=3, padding=1, bias=True)
        self.conv4 = nn.Conv2d(6, 1, kernel_size=1, padding=0, bias=True)
        self.act = nn.ReLU(inplace=True)

    def forward(self, x):
        x = self.act(self.conv1(x))
        x = self.act(self.conv2(x))
        x = self.act(self.conv3(x))
        x = self.conv4(x)  # (B,1,5,5)
        return x[:, :, HALF, HALF].squeeze(1)  # center pixel


# ==============================================================
# 🔹 Sliding Window Transmission Prediction
# ==============================================================
def sliding_predict_transmission(model, hazy_img, device=DEVICE, batch_size=512):
    model.eval()
    img_array = np.array(hazy_img).astype(np.float32) / 255.0
    h, w = img_array.shape[:2]

    transmission_map = np.zeros((h, w), dtype=np.float32)
    count_map = np.zeros((h, w), dtype=np.int32)

    coords = [(x, y) for y in range(HALF, h - HALF) for x in range(HALF, w - HALF)]
    patches, batch_coords = [], []

    for x, y in tqdm(coords, desc="Extracting patches"):
        patch = img_array[y-HALF:y+HALF+1, x-HALF:x+HALF+1, :]
        patch = np.transpose(patch, (2, 0, 1))  # (3,5,5)
        patches.append(patch)
        batch_coords.append((x, y))

        if len(patches) >= batch_size:
            batch_tensor = torch.from_numpy(np.stack(patches)).float().to(device)
            with torch.no_grad():
                predictions = model(batch_tensor).cpu().numpy()
            for (px, py), pred in zip(batch_coords, predictions):
                transmission_map[py, px] = np.clip(pred, 0.0, 1.0)
                count_map[py, px] += 1
            patches, batch_coords = [], []

    if patches:
        batch_tensor = torch.from_numpy(np.stack(patches)).float().to(device)
        with torch.no_grad():
            predictions = model(batch_tensor).cpu().numpy()
        for (px, py), pred in zip(batch_coords, predictions):
            transmission_map[py, px] = np.clip(pred, 0.0, 1.0)
            count_map[py, px] += 1

    fill_border_regions(transmission_map, count_map)
    return transmission_map


def fill_border_regions(transmission_map, count_map):
    h, w = transmission_map.shape
    unfilled = (count_map == 0)
    if not unfilled.any():
        return
    for y in range(h):
        for x in range(w):
            if unfilled[y, x]:
                min_dist, best_val = float('inf'), 0.5
                search_radius = min(max(h, w), 50)
                for r in range(1, search_radius):
                    found = False
                    for dy in range(-r, r+1):
                        for dx in range(-r, r+1):
                            ny, nx = y + dy, x + dx
                            if (0 <= ny < h and 0 <= nx < w and count_map[ny, nx] > 0):
                                dist = abs(dy) + abs(dx)
                                if dist < min_dist:
                                    min_dist = dist
                                    best_val = transmission_map[ny, nx]
                                    found = True
                    if found:
                        break
                transmission_map[y, x] = best_val


# ==============================================================
# 🔹 Atmospheric Light Estimation
# ==============================================================
def estimate_atmospheric_light(hazy_img, transmission_map, percentile=99.9):
    img_array = np.array(hazy_img).astype(np.float32) / 255.0
    h, w = img_array.shape[:2]
    low_trans_threshold = np.percentile(transmission_map, 10)
    low_trans_mask = transmission_map <= low_trans_threshold
    if not low_trans_mask.any():
        low_trans_mask = np.ones_like(transmission_map, dtype=bool)

    gray = np.mean(img_array, axis=2)
    masked_intensity = gray[low_trans_mask]
    intensity_threshold = np.percentile(masked_intensity, percentile)
    bright_mask = (gray >= intensity_threshold) & low_trans_mask
    if not bright_mask.any():
        intensity_threshold = np.percentile(gray, percentile)
        bright_mask = gray >= intensity_threshold

    atmospheric_light = np.mean(img_array[bright_mask], axis=0)
    atmospheric_light = np.clip(atmospheric_light, 0.3, 1.0)
    return atmospheric_light


# ==============================================================
# 🔹 Dehazing Function
# ==============================================================
def dehaze_image(hazy_img, transmission_map, atmospheric_light, t_min=0.1):
    hazy_array = np.array(hazy_img).astype(np.float32) / 255.0
    transmission_map = np.maximum(transmission_map, t_min)
    atmospheric_light = atmospheric_light.reshape(1, 1, 3)
    transmission_map = transmission_map[:, :, np.newaxis]

    dehazed = (hazy_array - atmospheric_light) / transmission_map + atmospheric_light
    dehazed = np.clip(dehazed, 0.0, 1.0)

    dehazed_img = Image.fromarray((dehazed * 255.0).astype(np.uint8))
    dehazed_img = ImageEnhance.Contrast(dehazed_img).enhance(1.1)
    dehazed_img = ImageEnhance.Color(dehazed_img).enhance(1.1)
    return dehazed_img


# ==============================================================
# 🔹 Processing Pipeline
# ==============================================================
def process_image(model, image_path, output_dir, save_intermediate=True):
    hazy_img = Image.open(image_path).convert('RGB')
    base_name = os.path.splitext(os.path.basename(image_path))[0]

    print(f"Processing {image_path}...")
    transmission_map = sliding_predict_transmission(model, hazy_img)
    atmospheric_light = estimate_atmospheric_light(hazy_img, transmission_map)
    print(f"Atmospheric light (RGB): {atmospheric_light}")
    dehazed_img = dehaze_image(hazy_img, transmission_map, atmospheric_light)

    os.makedirs(output_dir, exist_ok=True)
    dehazed_path = os.path.join(output_dir, f"{base_name}_dehazed.png")
    dehazed_img.save(dehazed_path, quality=95)
    print(f"Saved dehazed image: {dehazed_path}")

    if save_intermediate:
        trans_path = os.path.join(output_dir, f"{base_name}_transmission.png")
        trans_img = Image.fromarray((transmission_map * 255.0).astype(np.uint8))
        trans_img.save(trans_path)
        comp = create_comparison_image(hazy_img, dehazed_img, transmission_map)
        comp_path = os.path.join(output_dir, f"{base_name}_comparison.png")
        comp.save(comp_path, quality=95)
        print(f"Saved comparison: {comp_path}")


def create_comparison_image(hazy_img, dehazed_img, transmission_map):
    w, h = hazy_img.size
    max_size = 800
    if w > max_size or h > max_size:
        ratio = min(max_size / w, max_size / h)
        new_w, new_h = int(w * ratio), int(h * ratio)
        hazy_img = hazy_img.resize((new_w, new_h), Image.Resampling.LANCZOS)
        dehazed_img = dehazed_img.resize((new_w, new_h), Image.Resampling.LANCZOS)
        transmission_map = cv2.resize(transmission_map, (new_w, new_h))
        w, h = new_w, new_h
    trans_img = Image.fromarray((transmission_map * 255.0).astype(np.uint8)).convert('RGB')
    comparison = Image.new('RGB', (w * 3, h))
    comparison.paste(hazy_img, (0, 0))
    comparison.paste(trans_img, (w, 0))
    comparison.paste(dehazed_img, (w * 2, 0))
    return comparison


# ==============================================================
# 🔹 Main Function
# ==============================================================
def main():
    parser = argparse.ArgumentParser(description='TinyTransNet Image Dehazing')
    parser.add_argument('--model_path')
    parser.add_argument('--input_dir')
    parser.add_argument('--output_dir')
    parser.add_argument('--input_image')
    parser.add_argument('--save_intermediate', action='store_true')
    parser.add_argument('--extensions', default="png,jpg,jpeg,bmp,tiff")
    cli_args = parser.parse_args()

    # Merge CLI args with defaults
    args_dict = vars(DEHAZING_CONFIG).copy()
    for k, v in vars(cli_args).items():
        if v is not None and v != False:  # only override when provided
            args_dict[k] = v
    args = Namespace(**args_dict)

    print("TinyTransNet Image Dehazing Pipeline")
    print("=" * 50)
    print(f"Device: {DEVICE}")

    model = TinyTransNet()
    if not os.path.exists(args.model_path):
        raise FileNotFoundError(f"Model not found: {args.model_path}")
    state_dict = torch.load(args.model_path, map_location=DEVICE)
    model.load_state_dict(state_dict)
    model.to(DEVICE).eval()
    print("Model loaded successfully!")

    if args.input_image:
        image_paths = [args.input_image]
    else:
        image_paths = []
        for ext in args.extensions.split(','):
            pattern = os.path.join(args.input_dir, f"*.{ext.strip()}")
            image_paths.extend(glob(pattern))
        if not image_paths:
            raise ValueError(f"No images found in {args.input_dir}")

    print(f"Found {len(image_paths)} images")
    for i, image_path in enumerate(image_paths, 1):
        print(f"\n[{i}/{len(image_paths)}] {os.path.basename(image_path)}")
        try:
            process_image(model, image_path, args.output_dir, args.save_intermediate)
            print("✓ Success")
        except Exception as e:
            print(f"✗ Error: {e}")
    print(f"\nDehazing complete → {args.output_dir}")


if __name__ == "__main__":
    main()

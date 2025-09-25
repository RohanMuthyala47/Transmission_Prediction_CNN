"""
dehaze_image.py

Complete script for image dehazing using the trained transmission predictor:
1. Loads quantized model weights from NPZ file
2. Predicts transmission map using sliding window approach
3. Estimates atmospheric light
4. Applies atmospheric scattering model inversion to dehaze image
5. Saves results with comparisons
"""

import os
import numpy as np
import cv2
import torch
import torch.nn as nn
import torch.nn.functional as F
from tqdm import tqdm
import matplotlib.pyplot as plt

# ---------------------------
# Model Architecture (must match training)
# ---------------------------
class TinyTransNet(nn.Module):
    def __init__(self, conv1_out=8, conv2_out=12):
        super().__init__()
        self.conv1 = nn.Conv2d(3, conv1_out, kernel_size=3, bias=True)
        self.conv2 = nn.Conv2d(conv1_out, conv2_out, kernel_size=3, bias=True)
        self.fc = nn.Linear(conv2_out, 1, bias=True)

    def forward(self, x):
        x = F.relu(self.conv1(x))    # (B, conv1_out, 3, 3)
        x = F.relu(self.conv2(x))    # (B, conv2_out, 1, 1)
        x = x.view(x.size(0), -1)    # (B, conv2_out)
        x = self.fc(x)               # (B, 1)
        return torch.sigmoid(x)      # transmission in [0,1]

# ---------------------------
# Load quantized model
# ---------------------------
def load_quantized_model(npz_path, conv1_out=8, conv2_out=12, device='cpu'):
    """
    Load quantized model from NPZ file and create dequantized PyTorch model
    """
    # Load quantized data
    data = np.load(npz_path)

    # Create model
    model = TinyTransNet(conv1_out=conv1_out, conv2_out=conv2_out).to(device)

    # Dequantize and load weights
    state_dict = {}
    for key in model.state_dict().keys():
        int8_key = key + "_int8"
        scale_key = key + "_scale"

        if int8_key in data and scale_key in data:
            int8_weights = data[int8_key]
            scale = data[scale_key].item()
            # Dequantize: int8 * scale -> float32
            dequantized = (int8_weights.astype(np.float32) * scale)
            state_dict[key] = torch.from_numpy(dequantized)
        else:
            print(f"Warning: {key} not found in quantized model")

    model.load_state_dict(state_dict)
    model.eval()
    return model

# ---------------------------
# Transmission map prediction
# ---------------------------
def predict_transmission_map(model, image, patch_size=5, stride=2, device='cpu'):
    """
    Predict transmission map using sliding window approach

    Args:
        model: trained TinyTransNet model
        image: input image (H, W, 3) in range [0, 1]
        patch_size: size of patches (should match training)
        stride: stride for sliding window
        device: computation device

    Returns:
        transmission_map: (H, W) transmission values in [0, 1]
    """
    h, w, c = image.shape
    transmission_map = np.zeros((h, w), dtype=np.float32)
    count_map = np.zeros((h, w), dtype=np.float32)

    model.eval()
    with torch.no_grad():
        # Slide window across image
        patches = []
        positions = []

        for y in range(0, h - patch_size + 1, stride):
            for x in range(0, w - patch_size + 1, stride):
                patch = image[y:y+patch_size, x:x+patch_size, :]
                patch = np.transpose(patch, (2, 0, 1))  # HWC -> CHW
                patches.append(patch)
                positions.append((y, x))

        if len(patches) == 0:
            # Image too small, use center crop or resize
            if h < patch_size or w < patch_size:
                # Resize image to minimum size
                min_size = max(patch_size, max(h, w))
                resized = cv2.resize(image, (min_size, min_size))
                patch = resized[:patch_size, :patch_size, :]
                patch = np.transpose(patch, (2, 0, 1))
                patches.append(patch)
                positions.append((0, 0))

        # Process patches in batches
        batch_size = 64
        for i in tqdm(range(0, len(patches), batch_size), desc="Predicting transmission"):
            batch_patches = patches[i:i+batch_size]
            batch_tensor = torch.from_numpy(np.array(batch_patches)).float().to(device)

            predictions = model(batch_tensor).cpu().numpy().flatten()

            # Accumulate predictions
            for j, (y, x) in enumerate(positions[i:i+batch_size]):
                if i + j < len(predictions):
                    pred = predictions[j]
                    transmission_map[y:y+patch_size, x:x+patch_size] += pred
                    count_map[y:y+patch_size, x:x+patch_size] += 1

    # Average overlapping predictions
    count_map = np.maximum(count_map, 1)  # Avoid division by zero
    transmission_map = transmission_map / count_map

    # Handle borders (areas not covered by patches)
    if np.any(count_map == 0):
        # Fill uncovered areas with nearest neighbors
        mask = count_map > 0
        if np.any(mask):
            # Simple approach: fill with median of covered areas
            median_transmission = np.median(transmission_map[mask])
            transmission_map[~mask] = median_transmission
        else:
            # Fallback: assume moderate haze
            transmission_map.fill(0.7)

    return transmission_map

# ---------------------------
# Atmospheric light estimation
# ---------------------------
def estimate_atmospheric_light(image, transmission_map, top_percent=0.001):
    """
    Estimate atmospheric light using dark channel prior approach

    Args:
        image: input hazy image (H, W, 3) in range [0, 1]
        transmission_map: predicted transmission map (H, W)
        top_percent: percentage of brightest pixels to consider

    Returns:
        atmospheric_light: RGB values of atmospheric light
    """
    # Dark channel
    dark_channel = np.min(image, axis=2)

    # Find brightest pixels in dark channel
    h, w = dark_channel.shape
    num_pixels = int(h * w * top_percent)
    num_pixels = max(num_pixels, 1)

    # Get indices of darkest pixels (lowest transmission)
    flat_indices = np.argpartition(dark_channel.flatten(), -num_pixels)[-num_pixels:]
    y_coords, x_coords = np.unravel_index(flat_indices, (h, w))

    # Among these, find the one with highest intensity
    max_intensity = 0
    atmospheric_light = np.array([0.8, 0.8, 0.8])  # Default fallback

    for i in range(len(y_coords)):
        y, x = y_coords[i], x_coords[i]
        intensity = np.sum(image[y, x, :])
        if intensity > max_intensity:
            max_intensity = intensity
            atmospheric_light = image[y, x, :].copy()

    # Ensure atmospheric light is not too dark
    atmospheric_light = np.maximum(atmospheric_light, 0.5)

    return atmospheric_light

# ---------------------------
# Dehazing using atmospheric scattering model
# ---------------------------
def dehaze_image(image, transmission_map, atmospheric_light, t_min=0.1):
    """
    Apply atmospheric scattering model inversion to dehaze image

    Atmospheric scattering model: I(x) = J(x) * t(x) + A * (1 - t(x))
    Inversion: J(x) = (I(x) - A) / max(t(x), t_min) + A

    Args:
        image: hazy input image (H, W, 3) in range [0, 1]
        transmission_map: transmission map (H, W) in range [0, 1]
        atmospheric_light: atmospheric light RGB values
        t_min: minimum transmission to avoid division by zero

    Returns:
        dehazed_image: clean image (H, W, 3) in range [0, 1]
    """
    # Ensure transmission is not too small
    transmission_map = np.maximum(transmission_map, t_min)

    # Expand transmission map to match image dimensions
    if len(transmission_map.shape) == 2:
        transmission_map = np.expand_dims(transmission_map, axis=2)

    # Apply atmospheric scattering model inversion
    dehazed = (image - atmospheric_light) / transmission_map + atmospheric_light

    # Clip to valid range
    dehazed = np.clip(dehazed, 0, 1)

    return dehazed

# ---------------------------
# Visualization and saving
# ---------------------------
def save_results(original_image, transmission_map, dehazed_image, atmospheric_light, output_dir="dehaze_results"):
    """
    Save dehazing results with visualizations
    """
    os.makedirs(output_dir, exist_ok=True)

    # Create comparison plot
    fig, axes = plt.subplots(2, 2, figsize=(12, 10))

    # Original hazy image
    axes[0, 0].imshow(original_image)
    axes[0, 0].set_title("Original Hazy Image")
    axes[0, 0].axis('off')

    # Predicted transmission map
    axes[0, 1].imshow(transmission_map, cmap='gray', vmin=0, vmax=1)
    axes[0, 1].set_title("Predicted Transmission Map")
    axes[0, 1].axis('off')

    # Dehazed image
    axes[1, 0].imshow(dehazed_image)
    axes[1, 0].set_title("Dehazed Image")
    axes[1, 0].axis('off')

    # Side-by-side comparison
    comparison = np.concatenate([original_image, dehazed_image], axis=1)
    axes[1, 1].imshow(comparison)
    axes[1, 1].set_title("Before | After")
    axes[1, 1].axis('off')

    plt.tight_layout()
    plt.savefig(os.path.join(output_dir, "dehazing_results.png"), dpi=150, bbox_inches='tight')
    plt.close()

    # Save individual images
    cv2.imwrite(os.path.join(output_dir, "original.png"),
                cv2.cvtColor((original_image * 255).astype(np.uint8), cv2.COLOR_RGB2BGR))
    cv2.imwrite(os.path.join(output_dir, "transmission_map.png"),
                (transmission_map * 255).astype(np.uint8))
    cv2.imwrite(os.path.join(output_dir, "dehazed.png"),
                cv2.cvtColor((dehazed_image * 255).astype(np.uint8), cv2.COLOR_RGB2BGR))

    # Save metadata
    with open(os.path.join(output_dir, "metadata.txt"), 'w') as f:
        f.write(f"Atmospheric Light (RGB): {atmospheric_light}\n")
        f.write(f"Transmission Map Stats:\n")
        f.write(f"  Mean: {np.mean(transmission_map):.4f}\n")
        f.write(f"  Min: {np.min(transmission_map):.4f}\n")
        f.write(f"  Max: {np.max(transmission_map):.4f}\n")
        f.write(f"  Std: {np.std(transmission_map):.4f}\n")

# ---------------------------
# Main dehazing function
# ---------------------------
def dehaze_single_image(image_path, model_path, conv1_out=8, conv2_out=12, output_dir="dehaze_results"):
    """
    Complete dehazing pipeline for a single image
    """
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Using device: {device}")

    # Load and preprocess image
    print("Loading image...")
    image = cv2.imread(image_path)
    if image is None:
        raise ValueError(f"Could not load image from {image_path}")

    image = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
    image = image.astype(np.float32) / 255.0

    print(f"Image shape: {image.shape}")

    # Load model
    print("Loading quantized model...")
    model = load_quantized_model(model_path, conv1_out, conv2_out, device)

    # Predict transmission map
    print("Predicting transmission map...")
    transmission_map = predict_transmission_map(model, image, patch_size=5, stride=2, device=device)

    # Estimate atmospheric light
    print("Estimating atmospheric light...")
    atmospheric_light = estimate_atmospheric_light(image, transmission_map)
    print(f"Estimated atmospheric light: {atmospheric_light}")

    # Dehaze image
    print("Dehazing image...")
    dehazed_image = dehaze_image(image, transmission_map, atmospheric_light, t_min=0.1)

    # Save results
    print("Saving results...")
    save_results(image, transmission_map, dehazed_image, atmospheric_light, output_dir)

    print(f"Dehazing complete! Results saved to {output_dir}")

    return dehazed_image, transmission_map, atmospheric_light

# ---------------------------
# Example usage
# ---------------------------
if __name__ == "__main__":
    # Configuration - adjust these paths and parameters
    IMAGE_PATH = r"C:\Users\Rohan\Downloads\archive\RESIDE-6K\training\hazy\2.jpg"  # Path to your hazy image
    MODEL_PATH = "quantized_model.npz"  # Path to quantized model
    OUTPUT_DIR = "dehaze_results"

    # Model architecture parameters (must match training)
    CONV1_OUT = 11   # Adjust based on your trained model
    CONV2_OUT = 9  # Adjust based on your trained model

    try:
        dehazed, transmission, atm_light = dehaze_single_image(
            image_path=IMAGE_PATH,
            model_path=MODEL_PATH,
            conv1_out=CONV1_OUT,
            conv2_out=CONV2_OUT,
            output_dir=OUTPUT_DIR
        )

        print("Dehazing successful!")
        print(f"Check '{OUTPUT_DIR}' folder for results")

    except Exception as e:
        print(f"Error during dehazing: {e}")
        print("Make sure:")
        print("1. Image path is correct")
        print("2. Quantized model file exists")
        print("3. Model parameters match training configuration")
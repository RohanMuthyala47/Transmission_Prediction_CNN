import torch
import torch.nn as nn
import torch.nn.functional as F
import cv2
import numpy as np
from pathlib import Path
from tqdm import tqdm

# -----------------------
# 1. Define the model (same as training)
# -----------------------
class MinimalTransmissionCNN(nn.Module):
    def __init__(self):
        super(MinimalTransmissionCNN, self).__init__()
        self.conv1 = nn.Conv2d(3, 8, kernel_size=3, padding=1, bias=True)
        self.conv2 = nn.Conv2d(8, 16, kernel_size=3, padding=1, bias=True)
        self.global_pool = nn.AdaptiveAvgPool2d(1)
        self.fc = nn.Linear(16, 1)
        self.sigmoid = nn.Sigmoid()

    def forward(self, x):
        x = F.relu(self.conv1(x))
        x = F.relu(self.conv2(x))
        x = self.global_pool(x)
        x = x.view(x.size(0), -1)
        x = self.fc(x)
        return self.sigmoid(x)


# -----------------------
# 2. Load model weights
# -----------------------
def load_model(model_path, device):
    model = MinimalTransmissionCNN().to(device)
    model.load_state_dict(torch.load(model_path, map_location=device))
    model.eval()
    return model


# -----------------------
# 3. Estimate atmospheric light
# -----------------------
def estimate_atmospheric_light(img, dark_channel, top_percent=0.001):
    h, w = dark_channel.shape
    num_pixels = h * w
    num_top = int(max(num_pixels * top_percent, 1))

    flat_img = img.reshape(-1, 3)
    flat_dark = dark_channel.reshape(-1)
    indices = np.argsort(flat_dark)[-num_top:]  # brightest pixels in dark channel
    A = np.mean(flat_img[indices], axis=0)
    return A


# -----------------------
# 4. Predict transmission map
# -----------------------
def predict_transmission(model, hazy_img, device, patch_size=7):
    h, w, _ = hazy_img.shape
    pad = patch_size // 2

    # Normalize and pad
    img = hazy_img.astype(np.float32) / 255.0
    padded = cv2.copyMakeBorder(img, pad, pad, pad, pad, cv2.BORDER_REFLECT)

    tmap = np.zeros((h, w), dtype=np.float32)

    with torch.no_grad():
        for i in tqdm(range(h), desc="Predicting transmission"):
            patches = []
            for j in range(w):
                patch = padded[i:i+patch_size, j:j+patch_size, :]
                patch = torch.from_numpy(patch.transpose(2, 0, 1)).unsqueeze(0).float()
                patches.append(patch)

            patches = torch.cat(patches, dim=0).to(device)
            preds = model(patches).cpu().numpy().flatten()
            tmap[i, :] = preds

    return tmap


# -----------------------
# 5. Dehaze
# -----------------------
def dehaze(hazy_img, tmap, A, t0=0.1):
    hazy = hazy_img.astype(np.float32) / 255.0
    tmap = np.clip(tmap, t0, 1.0)
    J = (hazy - A) / tmap[..., None] + A
    J = np.clip(J, 0, 1)
    return (J * 255).astype(np.uint8)


# -----------------------
# 6. Main pipeline
# -----------------------
def dehaze_image(model_path, img_path, out_path):
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    # Load model
    model = load_model(model_path, device)

    # Read hazy image
    hazy = cv2.imread(str(img_path))
    hazy = cv2.cvtColor(hazy, cv2.COLOR_BGR2RGB)

    # Dark channel prior (for atmospheric light)
    dark_channel = np.min(hazy, axis=2)
    kernel = cv2.getStructuringElement(cv2.MORPH_RECT, (15, 15))
    dark_channel = cv2.erode(dark_channel, kernel)
    A = estimate_atmospheric_light(hazy / 255.0, dark_channel)

    # Predict transmission map
    tmap = predict_transmission(model, hazy, device)

    # Dehaze
    dehazed = dehaze(hazy, tmap, A)

    # Save outputs
    cv2.imwrite(str(out_path / "tmap.png"), (tmap * 255).astype(np.uint8))
    cv2.imwrite(str(out_path / "dehazed.png"), cv2.cvtColor(dehazed, cv2.COLOR_RGB2BGR))

    print(f"Saved transmission map and dehazed image to {out_path}")


# -----------------------
# Example usage
# -----------------------
if __name__ == "__main__":
    model_path = "TE_CNN_Version3.pth"  # your .pth file
    # r"C:\Users\Rohan\Documents\Images\"
    img_path = Path(r"C:\Users\Rohan\Downloads\archive\RESIDE-6K\training\hazy\2.jpg")  # hazy input
    out_path = Path("results")
    out_path.mkdir(exist_ok=True)

    dehaze_image(model_path, img_path, out_path)

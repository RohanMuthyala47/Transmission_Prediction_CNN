import torch
import torch.nn as nn
import torch.nn.functional as F
import cv2
import numpy as np
import matplotlib.pyplot as plt

# -------------------------------
# Lightweight CNN definition
# -------------------------------
class LightweightTransmissionNet(nn.Module):
    """
    Ultra-lightweight CNN for transmission map prediction (~1k parameters).
    Uses 7x7 kernels and reduced channels.
    """
    def __init__(self):
        super(LightweightTransmissionNet, self).__init__()

        self.conv1 = nn.Conv2d(3, 4, kernel_size=7, padding=3, bias=False)
        self.bn1 = nn.BatchNorm2d(4)

        self.conv2 = nn.Conv2d(4, 2, kernel_size=7, padding=3, bias=False)
        self.bn2 = nn.BatchNorm2d(2)

        self.conv3 = nn.Conv2d(2, 1, kernel_size=7, padding=3, bias=True)

        self._initialize_weights()

    def _initialize_weights(self):
        for m in self.modules():
            if isinstance(m, nn.Conv2d):
                nn.init.kaiming_normal_(m.weight, mode="fan_out", nonlinearity="relu")
                if m.bias is not None:
                    nn.init.constant_(m.bias, 0)
            elif isinstance(m, nn.BatchNorm2d):
                nn.init.constant_(m.weight, 1)
                nn.init.constant_(m.bias, 0)

    def forward(self, x):
        x = F.relu(self.bn1(self.conv1(x)))
        x = F.relu(self.bn2(self.conv2(x)))
        x = torch.sigmoid(self.conv3(x))
        return x

# -------------------------------
# Load trained model
# -------------------------------
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
model = LightweightTransmissionNet().to(device)
model.load_state_dict(torch.load("lightweight_transmission_net_2.pth", map_location=device))
model.eval()

# -------------------------------
# Transmission prediction
# -------------------------------
def predict_transmission(model, img):
    """Predict transmission map for a full image."""
    H, W, _ = img.shape
    img_norm = img.astype(np.float32) / 255.0
    img_tensor = torch.from_numpy(img_norm).permute(2, 0, 1).unsqueeze(0).to(device)

    with torch.no_grad():
        t_pred = model(img_tensor)

    t_pred = t_pred.squeeze(0).squeeze(0).cpu().numpy()
    t_pred = cv2.resize(t_pred, (W, H))  # resize back to original size
    return np.clip(t_pred, 0, 1)

# -------------------------------
# Atmospheric light estimation
# -------------------------------
def estimate_atmospheric_light(img, top_percent=0.001):
    """Estimate global atmospheric light using brightest pixels in hazy image."""
    H, W, C = img.shape
    flat = img.reshape(-1, 3)
    intensity = flat.max(axis=1)
    n_pixels = max(1, int(H * W * top_percent))
    indices = np.argpartition(intensity, -n_pixels)[-n_pixels:]
    A = flat[indices].mean(axis=0)
    return A

# -------------------------------
# Dehazing using transmission
# -------------------------------
def dehaze_image(img, transmission, A, t0=0.1):
    """Recover scene radiance J from hazy image I."""
    transmission = np.clip(transmission, t0, 1)
    J = (img.astype(np.float32) - A) / transmission[..., None] + A
    return np.clip(J, 0, 255).astype(np.uint8)

# -------------------------------
# Run on your image
# -------------------------------
img_path = r"C:\Users\Rohan\Downloads\archive\RESIDE-6K\training\hazy\43.jpg"
img = cv2.imread(img_path)
img = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)

# 1. Predict transmission
t_map = predict_transmission(model, img)

# 2. Estimate atmospheric light
A = estimate_atmospheric_light(img)

# 3. Recover dehazed image
dehazed = dehaze_image(img, t_map, A)

# -------------------------------
# Show results
# -------------------------------
plt.figure(figsize=(15, 5))

plt.subplot(1, 3, 1)
plt.imshow(img)
plt.title("Hazy Image")
plt.axis("off")

plt.subplot(1, 3, 2)
plt.imshow(t_map, cmap="gray")
plt.title("Predicted Transmission")
plt.axis("off")

plt.subplot(1, 3, 3)
plt.imshow(dehazed)
plt.title("Dehazed Image")
plt.axis("off")

plt.tight_layout()
plt.show()


import torch
import torch.nn as nn
import torch.nn.functional as F
import cv2
import numpy as np
import matplotlib.pyplot as plt


# ------------------------------
# Model definition (same as training)
# ------------------------------
class LightweightTransmissionNet(nn.Module):
    def __init__(self):
        super(LightweightTransmissionNet, self).__init__()
        self.conv1 = nn.Conv2d(3, 6, kernel_size=5, padding=2, bias=False)
        self.conv2 = nn.Conv2d(6, 3, kernel_size=5, padding=2, bias=False)
        self.conv3 = nn.Conv2d(3, 1, kernel_size=5, padding=2, bias=True)
        self._initialize_weights()

    def _initialize_weights(self):
        for m in self.modules():
            if isinstance(m, nn.Conv2d):
                nn.init.kaiming_normal_(m.weight, mode='fan_out', nonlinearity='relu')
                if m.bias is not None:
                    nn.init.constant_(m.bias, 0.0)

    def forward(self, x):
        x = F.relu(self.conv1(x))
        x = F.relu(self.conv2(x))
        x = torch.sigmoid(self.conv3(x))
        return x


# ------------------------------
# Utility functions
# ------------------------------
def estimate_atmospheric_light(img, t, top_percent=0.001):
    """Estimate global atmospheric light A using hazy image + transmission"""
    flat_t = t.reshape(-1)
    flat_img = img.reshape(-1, 3)

    # pick top pixels with highest haze (lowest transmission)
    num_pixels = max(int(len(flat_t) * top_percent), 1)
    indices = np.argsort(flat_t)[:num_pixels]
    A = np.mean(flat_img[indices], axis=0)
    return A


def dehaze_image(hazy_img, transmission, t0=0.1):
    """Recover scene radiance J using predicted transmission"""
    transmission = np.clip(transmission, t0, 1)
    A = estimate_atmospheric_light(hazy_img, transmission)

    J = (hazy_img - A) / transmission[:, :, None] + A
    J = np.clip(J, 0, 1)
    return J, A


# ------------------------------
# Main: load model + predict
# ------------------------------
def predict_and_dehaze(model_path, hazy_path):
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    # Load hazy image
    hazy = cv2.imread(hazy_path)
    hazy = cv2.cvtColor(hazy, cv2.COLOR_BGR2RGB).astype(np.float32) / 255.0
    h, w, _ = hazy.shape

    # Prepare tensor
    hazy_tensor = torch.from_numpy(hazy).permute(2, 0, 1).unsqueeze(0).to(device)

    # Load model
    model = LightweightTransmissionNet().to(device)
    model.load_state_dict(torch.load(model_path, map_location=device))
    model.eval()

    # Predict transmission
    with torch.no_grad():
        pred_t = model(hazy_tensor).cpu().numpy().squeeze()

    # Dehaze
    dehazed, A = dehaze_image(hazy, pred_t)

    # ------------------
    # Visualization
    # ------------------
    fig, axs = plt.subplots(1, 3, figsize=(15, 5))
    axs[0].imshow(hazy)
    axs[0].set_title("Hazy Image")
    axs[0].axis("off")

    axs[1].imshow(pred_t, cmap='gray', vmin=0, vmax=1)
    axs[1].set_title("Predicted Transmission")
    axs[1].axis("off")

    axs[2].imshow(dehazed)
    axs[2].set_title("Dehazed Image")
    axs[2].axis("off")

    plt.show()

    return pred_t, dehazed


# ------------------------------
# Example usage
# ------------------------------
if __name__ == "__main__":
    model_file = "lightweight_transmission_net_v4.pth"   # trained model path
    hazy_file = r"C:\Users\Rohan\Downloads\archive\RESIDE-6K\training\hazy\2.jpg"
    transmission, dehazed = predict_and_dehaze(model_file, hazy_file)

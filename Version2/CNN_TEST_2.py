import torch
import torch.nn as nn
import numpy as np
from PIL import Image
import matplotlib.pyplot as plt
import os

# -------------------------------
# 1. Define the same Tiny CNN
# -------------------------------
class TinyTransmissionCNN(nn.Module):
    def __init__(self):
        super(TinyTransmissionCNN, self).__init__()
        self.conv1 = nn.Conv2d(3, 8, kernel_size=3, padding=1)
        self.conv2 = nn.Conv2d(8, 16, kernel_size=3, padding=1)
        self.global_pool = nn.AdaptiveAvgPool2d(1)
        self.fc = nn.Linear(16, 1)

    def forward(self, x):
        x = nn.functional.relu(self.conv1(x))
        x = nn.functional.relu(self.conv2(x))
        x = self.global_pool(x)
        x = x.view(x.size(0), -1)
        x = torch.sigmoid(self.fc(x))
        return x

# -------------------------------
# 2. Load the saved model
# -------------------------------
device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
model = TinyTransmissionCNN().to(device)
model.load_state_dict(torch.load("../CNN_models/tiny_transmission_cnn.pth", map_location=device))
model.eval()
print("Model loaded successfully!")

# -------------------------------
# 3. Predict transmission map
# -------------------------------
def predict_transmission_map(model, hazy_image_path, patch_size=7):
    img = np.array(Image.open(hazy_image_path).convert('RGB'), dtype=np.float32)/255.0
    h, w, _ = img.shape
    pred_map = np.zeros((h, w))
    count_map = np.zeros((h, w))
    step = 1

    with torch.no_grad():
        for i in range(0, h - patch_size + 1, step):
            for j in range(0, w - patch_size + 1, step):
                patch = img[i:i+patch_size, j:j+patch_size, :]
                patch_tensor = torch.tensor(patch.transpose(2,0,1), dtype=torch.float32).unsqueeze(0).to(device)
                pred = model(patch_tensor).item()
                pred_map[i:i+patch_size, j:j+patch_size] += pred
                count_map[i:i+patch_size, j:j+patch_size] += 1
    pred_map /= count_map
    return pred_map, img

# -------------------------------
# 4. Dehazing function
# -------------------------------
def dehaze_image(img, t, A=1.0, t0=0.1):
    """
    img: hazy RGB image (H x W x 3) in [0,1]
    t: predicted transmission map (H x W) in [0,1]
    A: atmospheric light (scalar or array of shape (3,))
    t0: lower bound for transmission
    """
    t = np.clip(t, t0, 1.0)  # avoid division by zero
    if len(img.shape) == 3 and img.shape[2] == 3:
        t = np.expand_dims(t, axis=2)  # H x W x 1
    J = (img - A) / t + A
    J = np.clip(J, 0, 1)
    return J

# -------------------------------
# 5. Load your image and run
# -------------------------------
hazy_image_path = r"C:\Users\Rohan\Downloads\archive\RESIDE-6K\training\hazy\2.jpg"
pred_map, hazy_img = predict_transmission_map(model, hazy_image_path)
dehazed_img = dehaze_image(hazy_img, pred_map, A=1.0, t0=0.1)

# -------------------------------
# 6. Visualization
# -------------------------------
plt.figure(figsize=(15,5))
plt.subplot(1,3,1)
plt.imshow(hazy_img)
plt.title('Hazy Image')

plt.subplot(1,3,2)
plt.imshow(pred_map, cmap='viridis')
plt.title('Predicted Transmission Map')
plt.colorbar()

plt.subplot(1,3,3)
plt.imshow(dehazed_img)
plt.title('Dehazed Image')
plt.show()

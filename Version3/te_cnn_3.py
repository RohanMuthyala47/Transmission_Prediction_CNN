import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import Dataset, DataLoader
import numpy as np
import cv2
import os
from pathlib import Path
import matplotlib.pyplot as plt
from sklearn.metrics import mean_squared_error, mean_absolute_error
from tqdm import tqdm


class MinimalTransmissionCNN(nn.Module):
    """
    Minimal CNN for transmission prediction from RGB 7x7 patches
    Target: ~1.5k parameters (slightly more due to RGB input)
    """

    def __init__(self):
        super(MinimalTransmissionCNN, self).__init__()

        # First conv layer: 3 -> 8 channels, 3x3 kernel (RGB input)
        # Parameters: (3*3*3 + 1) * 8 = 224
        self.conv1 = nn.Conv2d(3, 8, kernel_size=3, padding=1, bias=True)

        # Second conv layer: 8 -> 16 channels, 3x3 kernel
        # Parameters: (3*3*8 + 1) * 16 = 1168
        self.conv2 = nn.Conv2d(8, 16, kernel_size=3, padding=1, bias=True)

        # Global average pooling replaces fully connected layers
        self.global_pool = nn.AdaptiveAvgPool2d(1)

        # Final prediction layer: 16 -> 1
        # Parameters: (16 + 1) * 1 = 17
        self.fc = nn.Linear(16, 1)

        # Activation functions
        self.relu = nn.ReLU(inplace=True)
        self.sigmoid = nn.Sigmoid()

        # Total parameters: 224 + 1168 + 17 = 1409 (~1.4k)

    def forward(self, x):
        # x shape: (batch_size, 3, 7, 7) - RGB patches
        x = self.relu(self.conv1(x))  # (batch_size, 8, 7, 7)
        x = self.relu(self.conv2(x))  # (batch_size, 16, 7, 7)
        x = self.global_pool(x)  # (batch_size, 16, 1, 1)
        x = x.view(x.size(0), -1)  # (batch_size, 16)
        x = self.fc(x)  # (batch_size, 1)
        x = self.sigmoid(x)  # Output in range [0, 1]
        return x

    def count_parameters(self):
        return sum(p.numel() for p in self.parameters() if p.requires_grad)


class TransmissionDataset(Dataset):
    """
    Dataset class for loading RGB hazy images and transmission maps as 7x7 patches
    """

    def __init__(self, hazy_dir, tmap_dir, patch_size=7, stride=1, max_patches_per_image=1000):
        self.hazy_dir = Path(hazy_dir)
        self.tmap_dir = Path(tmap_dir)
        self.patch_size = patch_size
        self.stride = stride
        self.max_patches_per_image = max_patches_per_image

        # Get all hazy image files
        self.hazy_files = list(self.hazy_dir.glob('*.png')) + list(self.hazy_dir.glob('*.jpg'))

        # Extract patches from all images
        self.patches = []
        self.transmission_values = []
        self._extract_patches()

    def _extract_patches(self):
        print("Extracting RGB patches from images...")

        for hazy_file in self.hazy_files:
            # Load RGB hazy image
            hazy_img = cv2.imread(str(hazy_file), cv2.IMREAD_COLOR)
            if hazy_img is None:
                continue

            # Convert BGR to RGB (OpenCV loads in BGR format)
            hazy_img = cv2.cvtColor(hazy_img, cv2.COLOR_BGR2RGB)

            # Load corresponding transmission map (grayscale)
            tmap_file = None
            for ext in ['.png', '.jpg', '.jpeg']:
                candidate = self.tmap_dir / f"{hazy_file.stem}_tmap{ext}"
                if candidate.exists():
                    tmap_file = candidate
                    break

            if tmap_file is None:
                print(f"Warning: Transmission map not found for {hazy_file.name}")
                continue

            if not tmap_file.exists():
                print(f"Warning: Transmission map not found for {hazy_file.name}")
                continue

            tmap = cv2.imread(str(tmap_file), cv2.IMREAD_GRAYSCALE)
            if tmap is None:
                continue

            # Normalize images to [0, 1]
            hazy_img = hazy_img.astype(np.float32) / 255.0
            tmap = tmap.astype(np.float32) / 255.0

            # Extract patches
            patches_extracted = 0
            h, w = hazy_img.shape[:2]  # Get height and width (RGB has 3 dimensions)

            for i in range(0, h - self.patch_size + 1, self.stride):
                for j in range(0, w - self.patch_size + 1, self.stride):
                    if patches_extracted >= self.max_patches_per_image:
                        break

                    # Extract 7x7 RGB patch from hazy image
                    patch = hazy_img[i:i + self.patch_size, j:j + self.patch_size, :]  # Shape: (7, 7, 3)

                    # Get center transmission value from transmission map
                    center_i = i + self.patch_size // 2
                    center_j = j + self.patch_size // 2
                    transmission_value = tmap[center_i, center_j]

                    self.patches.append(patch)
                    self.transmission_values.append(transmission_value)
                    patches_extracted += 1

                if patches_extracted >= self.max_patches_per_image:
                    break

        print(f"Extracted {len(self.patches)} RGB patches from {len(self.hazy_files)} images")

    def __len__(self):
        return len(self.patches)

    def __getitem__(self, idx):
        # Convert from HWC (Height, Width, Channels) to CHW (Channels, Height, Width) format
        patch = torch.FloatTensor(self.patches[idx]).permute(2, 0, 1)  # (3, 7, 7)
        transmission = torch.FloatTensor([self.transmission_values[idx]])
        return patch, transmission

def train_model(model, train_loader, val_loader, num_epochs=50, lr=0.001):
    """
    Training function for the transmission CNN with tqdm progress bars
    """
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    model.to(device)

    criterion = nn.MSELoss()
    optimizer = optim.Adam(model.parameters(), lr=lr)
    scheduler = optim.lr_scheduler.ReduceLROnPlateau(optimizer, patience=5, factor=0.5)

    train_losses = []
    val_losses = []

    print(f"Training on device: {device}")
    print(f"Model parameters: {model.count_parameters()}")

    for epoch in range(num_epochs):
        # Training phase
        model.train()
        train_loss = 0.0

        train_bar = tqdm(train_loader, desc=f"Epoch {epoch+1}/{num_epochs} [Train]", leave=False)
        for patches, transmission in train_bar:
            patches, transmission = patches.to(device), transmission.to(device)

            optimizer.zero_grad()
            outputs = model(patches)
            loss = criterion(outputs, transmission)
            loss.backward()
            optimizer.step()

            train_loss += loss.item()
            train_bar.set_postfix(loss=loss.item())

        # Validation phase
        model.eval()
        val_loss = 0.0

        val_bar = tqdm(val_loader, desc=f"Epoch {epoch+1}/{num_epochs} [Val]", leave=False)
        with torch.no_grad():
            for patches, transmission in val_bar:
                patches, transmission = patches.to(device), transmission.to(device)
                outputs = model(patches)
                loss = criterion(outputs, transmission)
                val_loss += loss.item()
                val_bar.set_postfix(loss=loss.item())

        train_loss /= len(train_loader)
        val_loss /= len(val_loader)

        train_losses.append(train_loss)
        val_losses.append(val_loss)

        scheduler.step(val_loss)

        # Print summary every epoch
        print(f"Epoch [{epoch+1}/{num_epochs}] "
              f"Train Loss: {train_loss:.6f}, Val Loss: {val_loss:.6f}")

    return train_losses, val_losses



def evaluate_model(model, test_loader):
    """
    Evaluate the model on test data
    """
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    model.to(device)
    model.eval()

    predictions = []
    ground_truth = []

    with torch.no_grad():
        for patches, transmission in test_loader:
            patches = patches.to(device)
            outputs = model(patches)

            predictions.extend(outputs.cpu().numpy().flatten())
            ground_truth.extend(transmission.numpy().flatten())

    predictions = np.array(predictions)
    ground_truth = np.array(ground_truth)

    mse = mean_squared_error(ground_truth, predictions)
    mae = mean_absolute_error(ground_truth, predictions)

    print(f"Test MSE: {mse:.6f}")
    print(f"Test MAE: {mae:.6f}")

    return predictions, ground_truth, mse, mae


def plot_results(train_losses, val_losses, predictions, ground_truth):
    """
    Plot training curves and prediction results
    """
    fig, axes = plt.subplots(1, 2, figsize=(15, 5))

    # Training curves
    axes[0].plot(train_losses, label='Training Loss')
    axes[0].plot(val_losses, label='Validation Loss')
    axes[0].set_xlabel('Epoch')
    axes[0].set_ylabel('Loss')
    axes[0].set_title('Training and Validation Loss')
    axes[0].legend()
    axes[0].grid(True)

    # Prediction vs Ground Truth
    axes[1].scatter(ground_truth, predictions, alpha=0.5, s=1)
    axes[1].plot([0, 1], [0, 1], 'r--', label='Perfect Prediction')
    axes[1].set_xlabel('Ground Truth')
    axes[1].set_ylabel('Predictions')
    axes[1].set_title('Predictions vs Ground Truth')
    axes[1].legend()
    axes[1].grid(True)

    plt.tight_layout()
    plt.show()


# Example usage
if __name__ == "__main__":
    # Initialize model
    model = MinimalTransmissionCNN()
    print(f"Model parameter count: {model.count_parameters()}")

    # Create datasets (adjust paths as needed)
    train_dataset = TransmissionDataset(
        hazy_dir=r"C:\Users\Rohan\Downloads\archive\RESIDE-6K\training\hazy",
        tmap_dir=r"C:\Users\Rohan\Downloads\archive\RESIDE-6K\training\transmission",
        patch_size=7,
        stride=2,
        max_patches_per_image=500
    )

    test_dataset = TransmissionDataset(
        hazy_dir=r"C:\Users\Rohan\Downloads\archive\RESIDE-6K\testing\hazy",
        tmap_dir=r"C:\Users\Rohan\Downloads\archive\RESIDE-6K\testing\transmission",
        patch_size=7,
        stride=3,
        max_patches_per_image=200
    )

    # Split training data for validation
    train_size = int(0.8 * len(train_dataset))
    val_size = len(train_dataset) - train_size
    train_dataset, val_dataset = torch.utils.data.random_split(train_dataset, [train_size, val_size])

    # Create data loaders
    train_loader = DataLoader(train_dataset, batch_size=64, shuffle=True)
    val_loader = DataLoader(val_dataset, batch_size=64, shuffle=False)
    test_loader = DataLoader(test_dataset, batch_size=64, shuffle=False)

    # Train the model
    train_losses, val_losses = train_model(model, train_loader, val_loader, num_epochs=50, lr=0.001)

    # Evaluate on test data
    predictions, ground_truth, mse, mae = evaluate_model(model, test_loader)

    # Plot results
    plot_results(train_losses, val_losses, predictions, ground_truth)

    # Save the model
    torch.save(model.state_dict(), 'TE_CNN_Version3.pth')
    print("Model saved as 'TE_CNN_Version3.pth'")
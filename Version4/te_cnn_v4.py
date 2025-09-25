from __future__ import print_function
import argparse
import torch
import torch.nn as nn
import torch.nn.functional as F
import torch.optim as optim
from torchvision import datasets, transforms
from torch.utils.data import Dataset, DataLoader
from torch.autograd import Variable
import numpy as np
from matplotlib import pyplot as plt
import os
import cv2
from tqdm import tqdm
import warnings

warnings.filterwarnings('ignore')

# Your existing dataset paths
train_hazy = "C:/Users/Rohan/Downloads/archive/RESIDE-6K/training/hazy"
train_gt = "C:/Users/Rohan/Downloads/archive/RESIDE-6K/training/ground_truth"
test_hazy = "C:/Users/Rohan/Downloads/archive/RESIDE-6K/testing/hazy"
test_gt = "C:/Users/Rohan/Downloads/archive/RESIDE-6K/testing/ground_truth"


class LightweightTransmissionNet(nn.Module):
    """
    Ultra-lightweight MAC-based CNN for transmission map prediction (~1k parameters)
    Uses 5x5 kernels, depthwise separable convolutions, and RTL-friendly operations.
    """

    def __init__(self):
        super(LightweightTransmissionNet, self).__init__()

        # Depthwise separable conv block 1: 3 -> 6 channels
        # Depthwise conv (spatial filtering per channel)
        self.depthwise1 = nn.Conv2d(3, 3, kernel_size=5, padding=2, groups=3, bias=False)
        # Pointwise conv (channel mixing)
        self.pointwise1 = nn.Conv2d(3, 6, kernel_size=1, bias=False)
        self.bn1 = nn.BatchNorm2d(6)

        # Depthwise separable conv block 2: 6 -> 4 channels
        self.depthwise2 = nn.Conv2d(6, 6, kernel_size=5, padding=2, groups=6, bias=False)
        self.pointwise2 = nn.Conv2d(6, 4, kernel_size=1, bias=False)
        self.bn2 = nn.BatchNorm2d(4)

        # Final prediction layer: 4 -> 1 (transmission map)
        # Using 1x1 conv for efficiency (pure MAC operation)
        self.final = nn.Conv2d(4, 1, kernel_size=1, bias=True)

        # Global average pooling followed by fully connected for global context
        # This adds minimal parameters but helps with global consistency
        self.global_pool = nn.AdaptiveAvgPool2d(1)
        self.fc_context = nn.Linear(4, 1, bias=False)

        # Initialize weights
        self._initialize_weights()

    def _initialize_weights(self):
        for m in self.modules():
            if isinstance(m, nn.Conv2d):
                # Use fan_in for depthwise convolutions for better stability
                if m.groups == m.in_channels:  # Depthwise conv
                    nn.init.kaiming_normal_(m.weight, mode='fan_in', nonlinearity='relu')
                else:
                    nn.init.kaiming_normal_(m.weight, mode='fan_out', nonlinearity='relu')
                if m.bias is not None:
                    nn.init.constant_(m.bias, 0)
            elif isinstance(m, nn.BatchNorm2d):
                nn.init.constant_(m.weight, 1)
                nn.init.constant_(m.bias, 0)
            elif isinstance(m, nn.Linear):
                nn.init.kaiming_normal_(m.weight, mode='fan_out', nonlinearity='sigmoid')

    def forward(self, x):
        # Depthwise separable conv block 1
        x = self.depthwise1(x)  # 3x3 5x5 depthwise convolutions
        x = self.pointwise1(x)  # 1x1 conv for channel mixing
        x = self.bn1(x)
        x = F.relu(x, inplace=True)  # In-place for memory efficiency

        # Depthwise separable conv block 2
        x = self.depthwise2(x)  # 6x6 5x5 depthwise convolutions
        x = self.pointwise2(x)  # 1x1 conv for channel mixing
        x = self.bn2(x)
        x = F.relu(x, inplace=True)

        # Global context branch (for global atmospheric conditions)
        global_context = self.global_pool(x)  # [B, 4, 1, 1]
        global_context = global_context.view(global_context.size(0), -1)  # [B, 4]
        global_weight = torch.sigmoid(self.fc_context(global_context))  # [B, 1]
        global_weight = global_weight.view(-1, 1, 1, 1)  # [B, 1, 1, 1]

        # Local prediction
        local_transmission = self.final(x)  # Pure 1x1 conv (MAC operation)
        local_transmission = torch.sigmoid(local_transmission)

        # Combine local and global information
        # Global weight acts as a modulation factor
        output = local_transmission * (0.5 + 0.5 * global_weight)

        return output

    def count_parameters(self):
        """Count total trainable parameters"""
        return sum(p.numel() for p in self.parameters() if p.requires_grad)

    def count_mac_operations(self, input_size=(3, 128, 128)):
        """
        Count MAC operations for RTL implementation analysis
        Assumes input size of [C, H, W]
        """
        C, H, W = input_size
        mac_ops = 0

        # Depthwise conv 1: 3 channels, 5x5 kernel
        mac_ops += 3 * H * W * 25  # 3 * 128 * 128 * 25

        # Pointwise conv 1: 3 -> 6 channels, 1x1 kernel
        mac_ops += 3 * 6 * H * W  # 3 * 6 * 128 * 128

        # Depthwise conv 2: 6 channels, 5x5 kernel
        mac_ops += 6 * H * W * 25  # 6 * 128 * 128 * 25

        # Pointwise conv 2: 6 -> 4 channels, 1x1 kernel
        mac_ops += 6 * 4 * H * W  # 6 * 4 * 128 * 128

        # Final conv: 4 -> 1 channels, 1x1 kernel
        mac_ops += 4 * 1 * H * W  # 4 * 1 * 128 * 128

        # Global context FC: 4 -> 1
        mac_ops += 4 * 1  # 4 * 1

        return mac_ops


class TransmissionDataset(Dataset):
    """Custom dataset for hazy images and transmission maps"""

    def __init__(self, hazy_dir, gt_dir, transmission_maps, transform=None, target_size=(256, 256)):
        self.hazy_dir = hazy_dir
        self.gt_dir = gt_dir
        self.transmission_maps = transmission_maps
        self.transform = transform
        self.target_size = target_size

        # Get list of valid filenames
        self.filenames = list(transmission_maps.keys())

    def __len__(self):
        return len(self.filenames)

    def __getitem__(self, idx):
        fname = self.filenames[idx]

        # Load hazy image
        hazy_path = os.path.join(self.hazy_dir, fname)
        hazy_img = cv2.imread(hazy_path)
        hazy_img = cv2.cvtColor(hazy_img, cv2.COLOR_BGR2RGB)

        # Resize images
        hazy_img = cv2.resize(hazy_img, self.target_size)
        transmission = cv2.resize(self.transmission_maps[fname], self.target_size)

        # Normalize to [0,1]
        hazy_img = hazy_img.astype(np.float32) / 255.0
        transmission = transmission.astype(np.float32)

        # Convert to tensors
        hazy_tensor = torch.from_numpy(hazy_img).permute(2, 0, 1)  # HWC -> CHW
        transmission_tensor = torch.from_numpy(transmission).unsqueeze(0)  # Add channel dim

        if self.transform:
            hazy_tensor = self.transform(hazy_tensor)

        return hazy_tensor, transmission_tensor


def compute_transmission_train(train_hazy_images, train_gt_images, output_folder=None):
    """
    Compute transmission maps for image pairs from hazy and ground truth folders.
    T(x,y) = (I(x,y) - A) / (J(x,y) - A)
    """
    results = {}
    if output_folder:
        os.makedirs(output_folder, exist_ok=True)

    hazy_files = os.listdir(train_hazy_images)

    for fname in tqdm(hazy_files, desc="Processing image pairs"):
        hazy_path = os.path.join(train_hazy_images, fname)
        gt_path = os.path.join(train_gt_images, fname)

        # Skip if ground truth missing
        if not os.path.exists(gt_path):
            tqdm.write(f"Skipping {fname}: ground truth missing.")
            continue

        # Read images
        hazy = cv2.imread(hazy_path).astype(np.float32)
        gt = cv2.imread(gt_path).astype(np.float32)

        if hazy is None or gt is None or hazy.shape != gt.shape:
            tqdm.write(f"Skipping {fname}: invalid or mismatched shape.")
            continue

        # Estimate atmospheric light A (global, per channel)
        A = np.max(hazy.reshape(-1, 3), axis=0)

        # Compute transmission per pixel
        t = np.where(np.abs(gt - A) < 1e-6, 0, (hazy - A) / (gt - A + 1e-6))
        t = np.clip(t, 0, 1)
        transmission = np.mean(t, axis=2)

        results[fname] = transmission

        # Save if output folder is given
        if output_folder:
            out_path = os.path.join(output_folder, fname)
            cv2.imwrite(out_path, (transmission * 255).astype(np.uint8))

    return results


def train_model(model, train_loader, val_loader, num_epochs=50, lr=0.001):
    """Train the transmission prediction model"""
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model.to(device)

    criterion = nn.MSELoss()
    optimizer = optim.Adam(model.parameters(), lr=lr)
    scheduler = optim.lr_scheduler.StepLR(optimizer, step_size=15, gamma=0.5)

    train_losses = []
    val_losses = []

    print(f"Training on device: {device}")
    print(f"Model parameters: {model.count_parameters()}")
    print(f"MAC operations per forward pass: {model.count_mac_operations()}")

    for epoch in range(num_epochs):
        # Training phase
        model.train()
        train_loss = 0.0
        train_pbar = tqdm(train_loader, desc=f'Epoch {epoch + 1}/{num_epochs} [Train]')

        for batch_idx, (hazy, transmission) in enumerate(train_pbar):
            hazy, transmission = hazy.to(device), transmission.to(device)

            optimizer.zero_grad()
            output = model(hazy)
            loss = criterion(output, transmission)
            loss.backward()
            optimizer.step()

            train_loss += loss.item()
            train_pbar.set_postfix({'Loss': f'{loss.item():.6f}'})

        avg_train_loss = train_loss / len(train_loader)
        train_losses.append(avg_train_loss)

        # Validation phase
        model.eval()
        val_loss = 0.0
        with torch.no_grad():
            val_pbar = tqdm(val_loader, desc=f'Epoch {epoch + 1}/{num_epochs} [Val]')
            for hazy, transmission in val_pbar:
                hazy, transmission = hazy.to(device), transmission.to(device)
                output = model(hazy)
                loss = criterion(output, transmission)
                val_loss += loss.item()
                val_pbar.set_postfix({'Loss': f'{loss.item():.6f}'})

        avg_val_loss = val_loss / len(val_loader)
        val_losses.append(avg_val_loss)

        scheduler.step()

        print(f'Epoch [{epoch + 1}/{num_epochs}]')
        print(f'Train Loss: {avg_train_loss:.6f}, Val Loss: {avg_val_loss:.6f}')
        print('-' * 50)

    return train_losses, val_losses


def visualize_predictions(model, test_loader, num_samples=4):
    """Visualize model predictions vs ground truth"""
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model.eval()

    fig, axes = plt.subplots(3, num_samples, figsize=(15, 9))
    fig.suptitle('Transmission Map Predictions', fontsize=16)

    with torch.no_grad():
        for i, (hazy, gt_transmission) in enumerate(test_loader):
            if i >= num_samples:
                break

            hazy_sample = hazy[0:1].to(device)  # Take first sample from batch
            gt_sample = gt_transmission[0].cpu().numpy().squeeze()

            # Get prediction
            pred_transmission = model(hazy_sample).cpu().numpy().squeeze()

            # Convert hazy image for display
            hazy_display = hazy[0].permute(1, 2, 0).cpu().numpy()

            # Plot original hazy image
            axes[0, i].imshow(hazy_display)
            axes[0, i].set_title(f'Hazy Image {i + 1}')
            axes[0, i].axis('off')

            # Plot ground truth transmission
            im1 = axes[1, i].imshow(gt_sample, cmap='gray', vmin=0, vmax=1)
            axes[1, i].set_title('GT Transmission')
            axes[1, i].axis('off')

            # Plot predicted transmission
            im2 = axes[2, i].imshow(pred_transmission, cmap='gray', vmin=0, vmax=1)
            axes[2, i].set_title('Predicted Transmission')
            axes[2, i].axis('off')

    plt.tight_layout()
    plt.show()


def main():
    # Compute transmission maps
    print("Computing transmission maps...")
    trans_maps = compute_transmission_train(
        train_hazy_images=train_hazy,
        train_gt_images=train_gt,
        output_folder="C:/Users/Rohan/Downloads/archive/RESIDE-6K/training/transmission"
    )

    # Create model
    model = LightweightTransmissionNet()
    print(f"Model created with {model.count_parameters()} parameters")
    print(f"MAC operations: {model.count_mac_operations()}")

    # Create dataset and data loaders
    target_size = (128, 128)  # Smaller size for faster training
    dataset = TransmissionDataset(train_hazy, train_gt, trans_maps, target_size=target_size)

    # Split dataset
    train_size = int(0.8 * len(dataset))
    val_size = len(dataset) - train_size
    train_dataset, val_dataset = torch.utils.data.random_split(dataset, [train_size, val_size])

    # Create data loaders
    train_loader = DataLoader(train_dataset, batch_size=8, shuffle=True, num_workers=0)
    val_loader = DataLoader(val_dataset, batch_size=8, shuffle=False, num_workers=0)

    # Train model
    print("Starting training...")
    train_losses, val_losses = train_model(model, train_loader, val_loader, num_epochs=100, lr=0.001)

    # Plot training curves
    plt.figure(figsize=(10, 5))
    plt.plot(train_losses, label='Train Loss')
    plt.plot(val_losses, label='Validation Loss')
    plt.xlabel('Epoch')
    plt.ylabel('MSE Loss')
    plt.title('Training Curves')
    plt.legend()
    plt.grid(True)
    plt.show()

    # Visualize predictions
    print("Visualizing predictions...")
    visualize_predictions(model, val_loader, num_samples=4)

    # Save model
    torch.save(model.state_dict(), 'lightweight_transmission_net_mac.pth')
    print("Model saved as 'lightweight_transmission_net_mac.pth'")


if __name__ == "__main__":
    main()
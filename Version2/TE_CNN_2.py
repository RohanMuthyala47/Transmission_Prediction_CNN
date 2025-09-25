import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import Dataset, DataLoader, random_split
from PIL import Image
import numpy as np
import os
import matplotlib.pyplot as plt
from tqdm import tqdm
import torchvision.transforms as transforms
from sklearn.metrics import mean_squared_error, mean_absolute_error
import random

# Set seeds for reproducibility
torch.manual_seed(42)
np.random.seed(42)
random.seed(42)


# -------------------------------
# 1. Enhanced Dataset Class with Augmentation
# -------------------------------
class TransmissionPatchDataset(Dataset):
    def __init__(self, hazy_dir, transmission_dir, patch_size=7, augment=False):
        self.hazy_dir = hazy_dir
        self.transmission_dir = transmission_dir
        self.patch_size = patch_size
        self.augment = augment
        self.image_files = [f for f in os.listdir(hazy_dir) if f.endswith('.jpg')]

        # Data augmentation transforms
        if augment:
            self.color_jitter = transforms.ColorJitter(brightness=0.1, contrast=0.1, saturation=0.1)

    def __len__(self):
        return len(self.image_files) * 50  # Multiple patches per image

    def __getitem__(self, idx):
        img_idx = idx // 50
        img_name = self.image_files[img_idx]
        hazy_path = os.path.join(self.hazy_dir, img_name)

        base_name = img_name.replace('.jpg', '')
        transmission_name = base_name + '_transmission.jpg'
        transmission_path = os.path.join(self.transmission_dir, transmission_name)

        if not os.path.exists(transmission_path):
            raise FileNotFoundError(f"Transmission map not found: {transmission_path}")

        hazy_img = np.array(Image.open(hazy_path).convert('RGB'), dtype=np.float32) / 255.0
        transmission_img = np.array(Image.open(transmission_path).convert('L'), dtype=np.float32) / 255.0

        # Random patch extraction
        h, w, _ = hazy_img.shape
        i = np.random.randint(0, max(1, h - self.patch_size))
        j = np.random.randint(0, max(1, w - self.patch_size))

        patch = hazy_img[i:i + self.patch_size, j:j + self.patch_size, :]
        target = transmission_img[i:i + self.patch_size, j:j + self.patch_size].mean()

        # Convert to tensor
        patch = torch.tensor(patch.transpose(2, 0, 1), dtype=torch.float32)

        # Apply augmentation
        if self.augment and np.random.rand() > 0.5:
            patch = self.color_jitter(patch)

        target = torch.tensor([target], dtype=torch.float32)
        return patch, target


# -------------------------------
# 2. Ultra-Compact CNN Architecture (~1.4k parameters)
# -------------------------------
class CompactTransmissionCNN(nn.Module):
    def __init__(self, dropout_rate=0.1):
        super(CompactTransmissionCNN, self).__init__()

        # Extremely compact feature extraction
        # Conv1: 3 -> 8 channels, 3x3 kernel
        # Parameters: (3 * 3 * 3 + 1) * 8 = 216
        self.conv1 = nn.Conv2d(3, 8, kernel_size=3, padding=1)

        # Conv2: 8 -> 6 channels, 3x3 kernel
        # Parameters: (3 * 3 * 8 + 1) * 6 = 438
        self.conv2 = nn.Conv2d(8, 6, kernel_size=3, padding=1)

        # Conv3: 6 -> 4 channels, 1x1 kernel (dimension reduction)
        # Parameters: (1 * 1 * 6 + 1) * 4 = 28
        self.conv3 = nn.Conv2d(6, 4, kernel_size=1)

        # Global pooling and prediction
        self.global_pool = nn.AdaptiveAvgPool2d(1)
        self.dropout = nn.Dropout(dropout_rate)

        # Final linear layer: 4 -> 1
        # Parameters: 4 * 1 + 1 = 5
        self.fc = nn.Linear(4, 1)

        # Total estimated parameters: 216 + 438 + 28 + 5 = 687
        # Actual might be slightly higher due to bias terms, but well under 1.4k

    def forward(self, x):
        # Feature extraction with ReLU activation
        x = torch.relu(self.conv1(x))
        x = torch.relu(self.conv2(x))
        x = torch.relu(self.conv3(x))

        # Global pooling and prediction
        x = self.global_pool(x)
        x = x.view(x.size(0), -1)
        x = self.dropout(x)
        x = torch.sigmoid(self.fc(x))

        return x


# -------------------------------
# 3. Alternative Even More Compact Model (~1.2k parameters)
# -------------------------------
class UltraCompactTransmissionCNN(nn.Module):
    def __init__(self, dropout_rate=0.1):
        super(UltraCompactTransmissionCNN, self).__init__()

        # Ultra-minimal feature extraction
        # Conv1: 3 -> 6 channels, 3x3 kernel
        # Parameters: (3 * 3 * 3 + 1) * 6 = 162
        self.conv1 = nn.Conv2d(3, 6, kernel_size=3, padding=1)

        # Conv2: 6 -> 4 channels, 3x3 kernel
        # Parameters: (3 * 3 * 6 + 1) * 4 = 220
        self.conv2 = nn.Conv2d(6, 4, kernel_size=3, padding=1)

        # Global pooling and prediction
        self.global_pool = nn.AdaptiveAvgPool2d(1)
        self.dropout = nn.Dropout(dropout_rate)

        # Final linear layer: 4 -> 1
        # Parameters: 4 * 1 + 1 = 5
        self.fc = nn.Linear(4, 1)

        # Total estimated parameters: 162 + 220 + 5 = 387 parameters
        # Much smaller but might need more capacity

    def forward(self, x):
        # Simple feature extraction
        x = torch.relu(self.conv1(x))
        x = torch.relu(self.conv2(x))

        # Global pooling and prediction
        x = self.global_pool(x)
        x = x.view(x.size(0), -1)
        x = self.dropout(x)
        x = torch.sigmoid(self.fc(x))

        return x


# -------------------------------
# 4. Optimal Compact Model (~1.4k parameters)
# -------------------------------
class OptimalCompactTransmissionCNN(nn.Module):
    def __init__(self, dropout_rate=0.1):
        super(OptimalCompactTransmissionCNN, self).__init__()

        # Balanced compact architecture
        # Conv1: 3 -> 12 channels, 3x3 kernel
        # Parameters: (3 * 3 * 3 + 1) * 12 = 324
        self.conv1 = nn.Conv2d(3, 12, kernel_size=3, padding=1)

        # Conv2: 12 -> 8 channels, 3x3 kernel
        # Parameters: (3 * 3 * 12 + 1) * 8 = 872
        self.conv2 = nn.Conv2d(12, 8, kernel_size=3, padding=1)

        # Conv3: 8 -> 4 channels, 1x1 kernel
        # Parameters: (1 * 1 * 8 + 1) * 4 = 36
        self.conv3 = nn.Conv2d(8, 4, kernel_size=1)

        # Global pooling and prediction
        self.global_pool = nn.AdaptiveAvgPool2d(1)
        self.dropout = nn.Dropout(dropout_rate)

        # Final linear layer: 4 -> 1
        # Parameters: 4 * 1 + 1 = 5
        self.fc = nn.Linear(4, 1)

        # Total estimated parameters: 324 + 872 + 36 + 5 = 1237 parameters (~1.2k)

    def forward(self, x):
        # Feature extraction
        x = torch.relu(self.conv1(x))
        x = torch.relu(self.conv2(x))
        x = torch.relu(self.conv3(x))

        # Global pooling and prediction
        x = self.global_pool(x)
        x = x.view(x.size(0), -1)
        x = self.dropout(x)
        x = torch.sigmoid(self.fc(x))

        return x


# -------------------------------
# 5. Training Configuration (Updated)
# -------------------------------
class TransmissionEstimatorTrainer:
    def __init__(self, hazy_dir, transmission_dir, model_type='optimal', device=None):
        self.hazy_dir = hazy_dir
        self.transmission_dir = transmission_dir
        self.device = device or torch.device('cuda' if torch.cuda.is_available() else 'cpu')

        # Create datasets
        full_dataset = TransmissionPatchDataset(hazy_dir, transmission_dir, augment=True)
        train_size = int(0.8 * len(full_dataset))
        val_size = len(full_dataset) - train_size

        self.train_dataset, self.val_dataset = random_split(
            full_dataset, [train_size, val_size]
        )

        # Create validation dataset without augmentation
        val_dataset_clean = TransmissionPatchDataset(hazy_dir, transmission_dir, augment=False)
        val_indices = list(range(0, len(val_dataset_clean), 50))  # Sample validation patches
        self.val_dataset = torch.utils.data.Subset(val_dataset_clean, val_indices[:val_size])

        self.train_loader = DataLoader(self.train_dataset, batch_size=64, shuffle=True, num_workers=2)
        self.val_loader = DataLoader(self.val_dataset, batch_size=64, shuffle=False, num_workers=2)

        # Initialize compact model based on type
        if model_type == 'compact':
            self.model = CompactTransmissionCNN().to(self.device)
        elif model_type == 'ultra':
            self.model = UltraCompactTransmissionCNN().to(self.device)
        else:  # optimal
            self.model = OptimalCompactTransmissionCNN().to(self.device)

        # Print parameter count
        total_params = sum(p.numel() for p in self.model.parameters())
        print(f"Model type: {model_type}")
        print(f"Total parameters: {total_params:,}")

        # Loss and optimizer (slightly higher learning rate for smaller model)
        self.criterion = nn.MSELoss()
        self.optimizer = optim.AdamW(self.model.parameters(), lr=2e-3, weight_decay=1e-4)
        self.scheduler = optim.lr_scheduler.ReduceLROnPlateau(
            self.optimizer, mode='min', factor=0.5, patience=3, verbose=True
        )

        # Training history
        self.train_losses = []
        self.val_losses = []

    def train_epoch(self):
        self.model.train()
        running_loss = 0.0

        progress_bar = tqdm(self.train_loader, desc="Training")
        for patches, targets in progress_bar:
            patches, targets = patches.to(self.device), targets.to(self.device)

            self.optimizer.zero_grad()
            outputs = self.model(patches)
            loss = self.criterion(outputs, targets)
            loss.backward()

            # Gradient clipping
            torch.nn.utils.clip_grad_norm_(self.model.parameters(), max_norm=1.0)

            self.optimizer.step()

            running_loss += loss.item() * patches.size(0)
            progress_bar.set_postfix(loss=loss.item())

        return running_loss / len(self.train_dataset)

    def validate(self):
        self.model.eval()
        running_loss = 0.0
        all_preds = []
        all_targets = []

        with torch.no_grad():
            for patches, targets in self.val_loader:
                patches, targets = patches.to(self.device), targets.to(self.device)
                outputs = self.model(patches)
                loss = self.criterion(outputs, targets)

                running_loss += loss.item() * patches.size(0)
                all_preds.extend(outputs.cpu().numpy())
                all_targets.extend(targets.cpu().numpy())

        val_loss = running_loss / len(self.val_dataset)

        # Calculate metrics
        all_preds = np.array(all_preds).flatten()
        all_targets = np.array(all_targets).flatten()

        mse = mean_squared_error(all_targets, all_preds)
        mae = mean_absolute_error(all_targets, all_preds)
        rmse = np.sqrt(mse)

        return val_loss, mse, mae, rmse

    def train(self, num_epochs=25):  # More epochs for smaller model
        best_val_loss = float('inf')
        patience_counter = 0
        max_patience = 8  # Slightly more patience

        for epoch in range(num_epochs):
            print(f"\nEpoch {epoch + 1}/{num_epochs}")

            # Train
            train_loss = self.train_epoch()
            self.train_losses.append(train_loss)

            # Validate
            val_loss, mse, mae, rmse = self.validate()
            self.val_losses.append(val_loss)

            print(f"Train Loss: {train_loss:.6f}")
            print(f"Val Loss: {val_loss:.6f}, MSE: {mse:.6f}, MAE: {mae:.6f}, RMSE: {rmse:.6f}")

            # Learning rate scheduling
            self.scheduler.step(val_loss)

            # Early stopping
            if val_loss < best_val_loss:
                best_val_loss = val_loss
                patience_counter = 0
                # Save best model
                torch.save(self.model.state_dict(), '../CNN_models/best_compact_transmission_model.pth')
            else:
                patience_counter += 1

            if patience_counter >= max_patience:
                print("Early stopping triggered!")
                break

    def plot_training_history(self):
        plt.figure(figsize=(10, 4))

        plt.subplot(1, 2, 1)
        plt.plot(self.train_losses, label='Train Loss')
        plt.plot(self.val_losses, label='Val Loss')
        plt.xlabel('Epoch')
        plt.ylabel('Loss')
        plt.legend()
        plt.title('Compact Model Training History')

        plt.tight_layout()
        plt.show()


# -------------------------------
# 6. Enhanced Prediction Function (Same as before)
# -------------------------------
def predict_transmission_map_efficient(model, hazy_image_path, patch_size=7, stride=3, device=None):
    """
    More efficient transmission map prediction with configurable stride
    """
    device = device or torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    model.eval()

    img = np.array(Image.open(hazy_image_path).convert('RGB'), dtype=np.float32) / 255.0
    h, w, _ = img.shape

    # Initialize prediction and count maps
    pred_map = np.zeros((h, w), dtype=np.float32)
    count_map = np.zeros((h, w), dtype=np.float32)

    # Collect all patches first
    patches = []
    positions = []

    for i in range(0, h - patch_size + 1, stride):
        for j in range(0, w - patch_size + 1, stride):
            patch = img[i:i + patch_size, j:j + patch_size, :]
            patch_tensor = torch.tensor(patch.transpose(2, 0, 1), dtype=torch.float32)
            patches.append(patch_tensor)
            positions.append((i, j))

    # Process patches in batches
    batch_size = 32
    with torch.no_grad():
        for idx in tqdm(range(0, len(patches), batch_size), desc="Predicting"):
            batch_patches = torch.stack(patches[idx:idx + batch_size]).to(device)
            batch_preds = model(batch_patches).cpu().numpy().flatten()

            # Update prediction map
            for i, (pos_i, pos_j) in enumerate(positions[idx:idx + batch_size]):
                pred_val = batch_preds[i]
                pred_map[pos_i:pos_i + patch_size, pos_j:pos_j + patch_size] += pred_val
                count_map[pos_i:pos_i + patch_size, pos_j:pos_j + patch_size] += 1

    # Avoid division by zero
    count_map = np.maximum(count_map, 1)
    pred_map /= count_map

    return pred_map


# -------------------------------
# 7. Usage Example with Parameter Comparison
# -------------------------------
if __name__ == "__main__":
    # Update these paths
    hazy_dir = r"C:\Users\Rohan\Downloads\archive\RESIDE-6K\training\hazy"
    transmission_dir = r"C:\Users\Rohan\Downloads\archive\RESIDE-6K\training\transmission"

    # Test different model sizes
    model_types = ['compact', 'ultra', 'optimal']

    print("Parameter comparison:")
    for model_type in model_types:
        if model_type == 'compact':
            model = CompactTransmissionCNN()
        elif model_type == 'ultra':
            model = UltraCompactTransmissionCNN()
        else:
            model = OptimalCompactTransmissionCNN()

        params = sum(p.numel() for p in model.parameters())
        print(f"{model_type.capitalize()} model: {params:,} parameters")

    # Initialize trainer with optimal compact model
    trainer = TransmissionEstimatorTrainer(hazy_dir, transmission_dir, model_type='optimal')

    # Train model
    trainer.train(num_epochs=20)

    # Plot training history
    trainer.plot_training_history()

    # Load best model for prediction
    trainer.model.load_state_dict(torch.load('../CNN_models/best_compact_transmission_model.pth'))

    # Test prediction on sample images
    sample_images = [f for f in os.listdir(hazy_dir) if f.endswith('.jpg')][:3]

    fig, axes = plt.subplots(2, 3, figsize=(15, 10))

    for idx, img_name in enumerate(sample_images):
        # Load original image and ground truth
        hazy_path = os.path.join(hazy_dir, img_name)
        gt_path = os.path.join(transmission_dir, img_name.replace('.jpg', '_transmission.jpg'))

        hazy_img = np.array(Image.open(hazy_path))

        # Predict transmission map
        pred_transmission = predict_transmission_map_efficient(
            trainer.model, hazy_path, device=trainer.device
        )

        # Display results
        axes[0, idx].imshow(hazy_img)
        axes[0, idx].set_title(f'Hazy Image {idx + 1}')
        axes[0, idx].axis('off')

        im = axes[1, idx].imshow(pred_transmission, cmap='viridis', vmin=0, vmax=1)
        axes[1, idx].set_title(f'Predicted Transmission {idx + 1}')
        axes[1, idx].axis('off')

        # Add colorbar
        plt.colorbar(im, ax=axes[1, idx], fraction=0.046, pad=0.04)

    plt.tight_layout()
    plt.show()

    total_params = sum(p.numel() for p in trainer.model.parameters())
    print(f"\nFinal compact model parameters: {total_params:,}")
    print("Training completed! Best model saved as 'best_compact_transmission_model.pth'")
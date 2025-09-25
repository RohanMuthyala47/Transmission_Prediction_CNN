"""
tiny_trans_predictor.py

Complete script:
- Builds a tiny CNN for predicting transmission from 5x5 RGB patches.
- Picks channel counts to get parameter count close to ~1200 and even (if possible).
- Loads patches from train/test hazy images and matching transmission maps.
- Trains, evaluates, and performs symmetric 8-bit weight quantization (per-layer).
- Saves quantized integer parameters + scales to disk (npz).
"""

import os
import glob
import random
from math import inf
from typing import Tuple

import numpy as np
from tqdm import tqdm

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import Dataset, DataLoader

import cv2
import imageio.v2 as imageio

# ---------------------------
# User-editable dataset paths
# ---------------------------
TRAIN_HAZY_DIR = r"C:\Users\Rohan\Downloads\archive\RESIDE-6K\training\hazy"
TRAIN_TRANS_DIR = r"C:\Users\Rohan\Downloads\archive\RESIDE-6K\Transmission\training"
TEST_HAZY_DIR  = r"C:\Users\Rohan\Downloads\archive\RESIDE-6K\testing\hazy"
TEST_TRANS_DIR = r"C:\Users\Rohan\Downloads\archive\RESIDE-6K\Transmission\testing"

# Hyperparams
PATCH_SIZE = 5
BATCH_SIZE = 128
NUM_EPOCHS = 20
LR = 1e-3
SEED = 42
DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")
QUANT_OUTPUT = "quantized_model.npz"  # saved quantized weights + scales

random.seed(SEED)
np.random.seed(SEED)
torch.manual_seed(SEED)

# ---------------------------
# Utility: count parameters
# ---------------------------
def count_params(conv1_out: int, conv2_out: int) -> int:
    # conv1: in=3, out=conv1_out, kernel=3x3, bias per out
    conv1_params = conv1_out * 3 * 3 * 3 + conv1_out
    # conv2: in=conv1_out, out=conv2_out, kernel=3x3
    conv2_params = conv2_out * conv1_out * 3 * 3 + conv2_out
    # fc: in=conv2_out, out=1
    fc_params = conv2_out * 1 + 1
    return conv1_params + conv2_params + fc_params

# ---------------------------
# Auto-select channels to match ~1.2k & even
# ---------------------------
def select_channel_config(target=1200, search_range=(6, 20)) -> Tuple[int,int,int]:
    best = None
    best_diff = inf
    for c1 in range(6, 13):  # reasonable small values for conv1
        for c2 in range(search_range[0], search_range[1]+1):
            p = count_params(c1, c2)
            diff = abs(p - target)
            # Prefer even parameter counts if possible
            even_pref = (p % 2 == 0)
            # scoring: even preferred and smaller diff
            score = diff - (1000 if even_pref else 0)
            if score < best_diff:
                best_diff = score
                best = (c1, c2, p)
    return best  # conv1_out, conv2_out, param_count

conv1_out, conv2_out, total_params = select_channel_config(target=1200, search_range=(6, 20))
print(f"Selected channels: conv1_out={conv1_out}, conv2_out={conv2_out}, total_params={total_params}")

# ---------------------------
# Model definition (RTL-friendly)
# ---------------------------
class TinyTransNet(nn.Module):
    def __init__(self, conv1_out=8, conv2_out=12):
        super().__init__()
        # input: (B, 3, 5, 5)
        # conv1 -> kernel 3 -> output spatial 3x3
        self.conv1 = nn.Conv2d(3, conv1_out, kernel_size=3, bias=True)   # small kernels, few channels
        # conv2 -> kernel 3 -> output spatial 1x1
        self.conv2 = nn.Conv2d(conv1_out, conv2_out, kernel_size=3, bias=True)
        # final linear
        self.fc = nn.Linear(conv2_out, 1, bias=True)

    def forward(self, x):
        # x: (B, 3, 5, 5)
        x = F.relu(self.conv1(x))    # (B, conv1_out, 3,3)
        x = F.relu(self.conv2(x))    # (B, conv2_out, 1,1)
        x = x.view(x.size(0), -1)    # (B, conv2_out)
        x = self.fc(x)               # (B, 1)
        return torch.sigmoid(x)      # transmission in [0,1]

# ---------------------------
# Dataset: random patch sampler
# ---------------------------
class PatchDataset(Dataset):
    def __init__(self, hazy_dir, trans_dir, patch_size=5, samples_per_image=1):
        self.hazy_files = sorted([f for f in glob.glob(os.path.join(hazy_dir, "*")) if f.lower().endswith(('.jpg', '.png', '.jpeg'))])
        self.trans_dir = trans_dir
        self.patch_size = patch_size
        self.samples_per_image = samples_per_image

        # Build list of (hazy_path, trans_path)
        self.pairs = []
        for hf in self.hazy_files:
            base = os.path.splitext(os.path.basename(hf))[0]
            # assume transmission file is base + "_transmission.png"
            tname = base + "_transmission.png"
            tpath = os.path.join(self.trans_dir, tname)
            if os.path.exists(tpath):
                self.pairs.append((hf, tpath))
        if len(self.pairs) == 0:
            raise RuntimeError("No matching hazy/trans pairs found. Check paths and naming convention.")

    def __len__(self):
        # each image yields samples_per_image examples per epoch
        return len(self.pairs) * self.samples_per_image

    def __getitem__(self, idx):
        img_idx = idx // self.samples_per_image
        hazy_path, trans_path = self.pairs[img_idx]

        # read images
        hazy = cv2.imread(hazy_path)
        hazy = cv2.cvtColor(hazy, cv2.COLOR_BGR2RGB).astype(np.float32) / 255.0
        trans = imageio.imread(trans_path)  # assume grayscale PNG
        if trans.ndim == 3:
            trans = trans[..., 0]
        trans = trans.astype(np.float32) / 255.0

        h, w, _ = hazy.shape
        ph = self.patch_size

        # choose random top-left
        if h - ph <= 0 or w - ph <= 0:
            raise RuntimeError(f"Image too small for patch size: {hazy_path}")

        x = random.randint(0, w - ph)
        y = random.randint(0, h - ph)

        hazy_patch = hazy[y:y+ph, x:x+ph, :]            # (ph,ph,3)
        label_patch = trans[y:y+ph, x:x+ph]             # (ph,ph)
        label = float(np.mean(label_patch))             # scalar label = average transmission in patch

        # convert to CxHxW
        hazy_patch = np.transpose(hazy_patch, (2,0,1)).astype(np.float32)

        return torch.from_numpy(hazy_patch), torch.tensor([label], dtype=torch.float32)

# ---------------------------
# Train / Eval helpers
# ---------------------------
def train_one_epoch(model, loader, opt, criterion, device):
    model.train()
    running_loss = 0.0
    for xb, yb in tqdm(loader, desc="Train batches", leave=False):
        xb = xb.to(device)
        yb = yb.to(device)
        opt.zero_grad()
        preds = model(xb)
        loss = criterion(preds, yb)
        loss.backward()
        opt.step()
        running_loss += loss.item() * xb.size(0)
    return running_loss / len(loader.dataset)

def evaluate(model, loader, device):
    model.eval()
    mse = 0.0
    with torch.no_grad():
        for xb, yb in tqdm(loader, desc="Eval batches", leave=False):
            xb = xb.to(device)
            yb = yb.to(device)
            preds = model(xb)
            mse += F.mse_loss(preds, yb, reduction='sum').item()
    mse = mse / len(loader.dataset)
    rmse = np.sqrt(mse)
    return mse, rmse

# ---------------------------
# Function: quantize weights (symmetric 8-bit per-layer)
# ---------------------------
def symmetric_quantize_tensor(tensor: np.ndarray, nbits=8):
    # Returns int8 array and scale
    assert tensor.dtype == np.float32 or tensor.dtype == np.float64
    max_abs = float(np.max(np.abs(tensor))) + 1e-12
    qmax = 2**(nbits-1) - 1  # 127 for 8-bit signed
    scale = max_abs / qmax
    if scale == 0:
        scale = 1.0
    int_tensor = np.round(tensor / scale).astype(np.int8)
    # Clip to representable range
    int_tensor = np.clip(int_tensor, -qmax, qmax).astype(np.int8)
    return int_tensor, float(scale)

def quantize_model_to_int8(model: nn.Module, filename: str = QUANT_OUTPUT):
    """
    Quantizes all weight tensors (conv & linear) to symmetric int8 with per-tensor scales.
    Saves int8 arrays and scales in an npz file for RTL usage.
    Also returns a dequantized copy in floating PyTorch model (for evaluation).
    """
    qdict = {}
    # Iterate parameters by name
    for name, param in model.named_parameters():
        if param.requires_grad:
            arr = param.detach().cpu().numpy().astype(np.float32)
            int_arr, scale = symmetric_quantize_tensor(arr, nbits=8)
            qdict[name + "_int8"] = int_arr
            qdict[name + "_scale"] = np.array([scale], dtype=np.float32)

    # Save
    np.savez_compressed(filename, **qdict)
    print(f"Saved quantized parameters to {filename}")

    # Build a dequantized in-memory copy to evaluate quantization effect
    deq_state = {}
    for k, v in qdict.items():
        if k.endswith("_int8"):
            pname = k[:-5]  # remove _int8
            scale = qdict[pname + "_scale"].item()
            deq_state[pname] = (v.astype(np.float32) * scale).astype(np.float32)

    # Apply dequantized floats back into a copy of the model
    deq_model = type(model)(conv1_out=conv1_out, conv2_out=conv2_out).to(DEVICE)
    sd = deq_model.state_dict()
    for pname in sd:
        if pname in deq_state:
            sd[pname] = torch.from_numpy(deq_state[pname])
    deq_model.load_state_dict(sd)
    return deq_model

# ---------------------------
# Main training pipeline
# ---------------------------
def main():
    # Build datasets and loaders
    train_ds = PatchDataset(TRAIN_HAZY_DIR, TRAIN_TRANS_DIR, patch_size=PATCH_SIZE, samples_per_image=1)
    test_ds  = PatchDataset(TEST_HAZY_DIR, TEST_TRANS_DIR, patch_size=PATCH_SIZE, samples_per_image=1)

    train_loader = DataLoader(train_ds, batch_size=BATCH_SIZE, shuffle=True, num_workers=2, pin_memory=True)
    test_loader  = DataLoader(test_ds, batch_size=BATCH_SIZE, shuffle=False, num_workers=2, pin_memory=True)

    # Create model using auto-selected channels
    model = TinyTransNet(conv1_out=conv1_out, conv2_out=conv2_out).to(DEVICE)
    print(model)
    print(f"Total trainable parameters: {sum(p.numel() for p in model.parameters() if p.requires_grad)}")

    optimizer = torch.optim.Adam(model.parameters(), lr=LR)
    criterion = nn.MSELoss()

    best_rmse = float('inf')
    for epoch in range(NUM_EPOCHS):
        print(f"\nEpoch {epoch+1}/{NUM_EPOCHS}")
        train_loss = train_one_epoch(model, train_loader, optimizer, criterion, DEVICE)
        val_mse, val_rmse = evaluate(model, test_loader, DEVICE)
        print(f"Train loss: {train_loss:.6f} | Test MSE: {val_mse:.6f} | Test RMSE: {val_rmse:.6f}")

        # checkpoint best
        if val_rmse < best_rmse:
            best_rmse = val_rmse
            torch.save(model.state_dict(), "best_tiny_transnet.pth")
            print("Saved best model (lowest RMSE).")

    # Load best and quantize
    model.load_state_dict(torch.load("best_tiny_transnet.pth", map_location=DEVICE))
    deq_model = quantize_model_to_int8(model, filename=QUANT_OUTPUT)

    # Evaluate dequantized (simulated integer) model
    deq_mse, deq_rmse = evaluate(deq_model, test_loader, DEVICE)
    print(f"Dequantized-model Test MSE: {deq_mse:.6f} | RMSE: {deq_rmse:.6f}")

    print("Done. Quantized parameters saved. You can load the npz for RTL deployment.")

if __name__ == "__main__":
    main()

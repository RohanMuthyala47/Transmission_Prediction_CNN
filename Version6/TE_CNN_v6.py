#!/usr/bin/env python3
"""
tiny_transnet_endtoend.py

End-to-end: dataset loader (separate hazy/trans dirs), TinyTransNet (≈1327 params),
training, sliding-window inference, per-layer symmetric int8 quantization export,
and dequantized verification inference.

Modified for direct PyCharm execution - edit the CONFIG section below with your paths.
"""

import os
import argparse
import random
from glob import glob
from PIL import Image, ImageFilter
import numpy as np
from tqdm import tqdm

import torch
import torch.nn as nn
from torch.utils.data import Dataset, DataLoader
import torch.optim as optim

# ========== CONFIGURATION FOR PYCHARM ==========
# Edit these paths and parameters to match your setup
CONFIG = {
    'hazy_train': r"C:\Users\Rohan\Downloads\archive\RESIDE-6K\training\hazy",
    'trans_train': r"C:\Users\Rohan\Downloads\archive\RESIDE-6K\Transmission\training",
    'hazy_test': r"C:\Users\Rohan\Downloads\archive\RESIDE-6K\testing\hazy",
    'trans_test': r"C:\Users\Rohan\Downloads\archive\RESIDE-6K\Transmission\testing",
    'train_list': None,  # Optional: path to txt file with training filenames
    'test_list': None,  # Optional: path to txt file with test filenames
    'patches_per_image': 200,  # Number of patches to extract per training image
    'val_patches_per_image': 50,  # Number of patches to extract per validation image
    'batch_size': 64,  # Batch size for training
    'epochs': 20,  # Number of training epochs
    'save_dir': './out'  # Directory to save outputs
}
# ===============================================

# ---------- Config ----------
PATCH = 5
HALF = PATCH // 2
SEED = 42
DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")

# fix seeds
random.seed(SEED)
np.random.seed(SEED)
torch.manual_seed(SEED)


# ---------- Helper: build (hazy,trans) pairs ----------
def build_pairs_from_dirs(hazy_dir, transmission_dir, file_list=None,
                          exts=(".png", ".jpg", ".jpeg", ".bmp", ".tif", ".tiff")):
    """
    Returns sorted list of (hazy_path, transmission_path).
    - If file_list is None, auto-discovers matching basenames where *_transmission exists.
    - If file_list is a path to a txt file, each line is a filename (with or without ext).
    - If file_list is a list of filenames, uses that list similarly.
    """
    hazy_map = {}
    for e in exts:
        for p in glob(os.path.join(hazy_dir, f"*{e}")):
            base = os.path.splitext(os.path.basename(p))[0]
            hazy_map[base] = p

    pairs = []
    if file_list is None:
        for base, hpath in sorted(hazy_map.items()):
            tname = base + "_transmission"
            found = None
            for e in exts:
                tpath = os.path.join(transmission_dir, tname + e)
                if os.path.exists(tpath):
                    found = tpath;
                    break
            if found:
                pairs.append((hpath, found))
    else:
        # normalize file_list
        if isinstance(file_list, str) and os.path.exists(file_list):
            with open(file_list, "r") as f:
                items = [line.strip() for line in f if line.strip()]
        elif isinstance(file_list, (list, tuple)):
            items = file_list
        else:
            raise ValueError("file_list must be None, path-to-txt, or list of filenames.")
        for item in items:
            base = os.path.splitext(os.path.basename(item))[0]
            # hazy
            hpath = None
            if base in hazy_map:
                hpath = hazy_map[base]
            else:
                # try explicit extension in hazy_dir
                for e in exts:
                    try_path = os.path.join(hazy_dir, base + e)
                    if os.path.exists(try_path):
                        hpath = try_path
                        break
            if hpath is None:
                continue
            # transmission
            tname = base + "_transmission"
            tpath = None
            for e in exts:
                try_t = os.path.join(transmission_dir, tname + e)
                if os.path.exists(try_t):
                    tpath = try_t
                    break
            if tpath is None:
                continue
            pairs.append((hpath, tpath))
    return sorted(pairs)


# ---------- Dataset ----------
class TransmissionPatchDataset(Dataset):
    def __init__(self, pairs, patches_per_image=200, augment=True):
        self.pairs = pairs
        self.patches_per_image = max(1, patches_per_image)
        self.augment = augment
        self.index = []
        for i in range(len(pairs)):
            self.index += [i] * self.patches_per_image

    def __len__(self):
        return len(self.index)

    def random_geometric(self, hazy_img, tmap_img):
        # apply same rotation/flip to both images
        # rotation multiples of 90
        k = random.randint(0, 3)
        if k:
            hazy_img = hazy_img.rotate(90 * k, expand=False)
            tmap_img = tmap_img.rotate(90 * k, expand=False)
        if random.random() < 0.5:
            hazy_img = hazy_img.transpose(Image.FLIP_LEFT_RIGHT)
            tmap_img = tmap_img.transpose(Image.FLIP_LEFT_RIGHT)
        if random.random() < 0.5:
            hazy_img = hazy_img.transpose(Image.FLIP_TOP_BOTTOM)
            tmap_img = tmap_img.transpose(Image.FLIP_TOP_BOTTOM)
        return hazy_img, tmap_img

    def label_augment(self, tpatch):
        # small gaussian blur
        if random.random() < 0.25:
            sigma = random.uniform(0.2, 0.8)
            tpatch = tpatch.filter(ImageFilter.GaussianBlur(radius=sigma))
        # small additive noise
        if random.random() < 0.25:
            arr = np.array(tpatch).astype(np.float32) / 255.0
            noise = np.random.normal(0.0, 0.005, size=arr.shape)
            arr = np.clip(arr + noise, 0.0, 1.0)
            tpatch = Image.fromarray(np.uint8(arr * 255.0))
        # tiny gamma/scale
        if random.random() < 0.1:
            factor = random.uniform(0.98, 1.02)
            arr = np.array(tpatch).astype(np.float32) / 255.0
            arr = np.clip(arr * factor, 0.0, 1.0)
            tpatch = Image.fromarray(np.uint8(arr * 255.0))
        return tpatch

    def __getitem__(self, idx):
        img_idx = self.index[idx]
        hazy_path, t_path = self.pairs[img_idx]
        hazy = Image.open(hazy_path).convert("RGB")
        tmap = Image.open(t_path).convert("L")
        w, h = hazy.size
        # apply geometric augment to whole images for consistency
        if self.augment and (random.random() < 0.9):
            hazy, tmap = self.random_geometric(hazy, tmap)
            w, h = hazy.size
        # random center ensuring full patch fits
        x = random.randint(HALF, w - 1 - HALF)
        y = random.randint(HALF, h - 1 - HALF)
        left = x - HALF
        upper = y - HALF
        right = left + PATCH
        lower = upper + PATCH
        hpatch = hazy.crop((left, upper, right, lower))
        tpatch = tmap.crop((left, upper, right, lower))
        if self.augment:
            tpatch = self.label_augment(tpatch)
        h_arr = np.array(hpatch).astype(np.float32) / 255.0  # H,W,3
        t_arr = np.array(tpatch).astype(np.float32) / 255.0  # H,W
        center = float(t_arr[HALF, HALF])
        h_arr = np.transpose(h_arr, (2, 0, 1))  # C,H,W
        return torch.from_numpy(h_arr).float(), torch.tensor(center).float()


# ---------- Model ----------
class TinyTransNet(nn.Module):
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
        # center pixel scalar per sample
        return x[:, :, HALF, HALF].squeeze(1)


def count_parameters(model):
    return sum(p.numel() for p in model.parameters())


# ---------- Sliding-window full-image inference ----------
def sliding_predict_full_image(model, hazy_img, device=DEVICE, batch=64):
    """
    Reconstruct predicted transmission map for hazy_img (PIL RGB).
    Returns numpy float32 array in [0,1], shape (H,W).
    """
    model.eval()
    arr = np.array(hazy_img).astype(np.float32) / 255.0
    h, w = arr.shape[0], arr.shape[1]
    out = np.zeros((h, w), dtype=np.float32)
    counts = np.zeros((h, w), dtype=np.int32)
    coords = [(x, y) for y in range(HALF, h - HALF) for x in range(HALF, w - HALF)]
    batch_patches = []
    batch_coords = []
    for (x, y) in coords:
        patch = arr[y - HALF:y + HALF + 1, x - HALF:x + HALF + 1, :]  # (5,5,3)
        patch = np.transpose(patch, (2, 0, 1))
        batch_patches.append(patch)
        batch_coords.append((x, y))
        if len(batch_patches) >= batch:
            xb = torch.from_numpy(np.stack(batch_patches)).float().to(device)
            with torch.no_grad():
                p = model(xb).cpu().numpy()
            for (cx, cy), val in zip(batch_coords, p):
                out[cy, cx] = float(val)
                counts[cy, cx] += 1
            batch_patches = []
            batch_coords = []
    # last
    if batch_patches:
        xb = torch.from_numpy(np.stack(batch_patches)).float().to(device)
        with torch.no_grad():
            p = model(xb).cpu().numpy()
        for (cx, cy), val in zip(batch_coords, p):
            out[cy, cx] = float(val)
            counts[cy, cx] += 1
    # Fill edges (where counts==0) by nearest neighbor simple fill
    mask = (counts == 0)
    if mask.any():
        # simple fill: copy nearest nonzero in small expanding window
        h_idx, w_idx = np.where(mask)
        for y, x in zip(h_idx, w_idx):
            found = False
            for r in range(1, max(h, w)):
                ys = max(0, y - r)
                ye = min(h - 1, y + r)
                xs = max(0, x - r)
                xe = min(w - 1, x + r)
                sub = counts[ys:ye + 1, xs:xe + 1]
                if sub.sum() > 0:
                    idx = np.argwhere(sub > 0)[0]
                    yy = ys + idx[0]
                    xx = xs + idx[1]
                    out[y, x] = out[yy, xx]
                    found = True
                    break
            if not found:
                out[y, x] = 0.0
    out = np.clip(out, 0.0, 1.0)
    return out


# ---------- Quantization: symmetric per-layer int8 ----------
def quantize_layer_symmetric(weight: np.ndarray):
    max_abs = float(np.max(np.abs(weight)))
    if max_abs == 0.0:
        scale = 1.0
    else:
        scale = max_abs / 127.0
    q = np.round(weight / scale).astype(np.int8)
    return q, scale


def export_quantized_model_pytorch(model, export_path="tiny_transnet_quant.npz"):
    """
    For each Conv2d module save:
      - <name>_w : int8 numpy array (out_ch, in_ch, kh, kw)
      - <name>_scale : float32 scalar
      - <name>_b_int : int32 numpy array (out_ch,)  (bias quantized by layer scale)
    """
    out_dict = {}
    for name, module in model.named_modules():
        if isinstance(module, nn.Conv2d):
            w = module.weight.detach().cpu().numpy().astype(np.float32)
            b = module.bias.detach().cpu().numpy().astype(np.float32) if module.bias is not None else None
            q_w, scale = quantize_layer_symmetric(w)
            out_dict[f"{name}_w"] = q_w
            out_dict[f"{name}_scale"] = np.array([scale], dtype=np.float32)
            if b is not None:
                # bias expressed in same float domain as conv output: we'll store bias_int = round(b / scale)
                b_int = np.round(b / scale).astype(np.int32)
                out_dict[f"{name}_b_int"] = b_int
    np.savez_compressed(export_path, **out_dict)
    print("Exported quantized model to:", export_path)


# ---------- Dequantized verification inference (float) ----------
def load_quantized_and_dequantize(npz_path):
    """
    Loads the exported npz and returns a dict of dequantized float weight arrays and float biases.
    This is a reference implementation (dequantizes q*scale -> float) to verify outputs against PyTorch model.
    """
    data = np.load(npz_path, allow_pickle=True)
    deq = {}
    # pairs expected: conv1_w + conv1_scale + conv1_b_int ...
    keys = sorted([k for k in data.keys()])
    # iterate keys by name prefixes
    names = sorted({k.rsplit("_", 1)[0] for k in keys})
    for n in names:
        if f"{n}_w" not in data:
            continue
        q = data[f"{n}_w"]
        scale = float(data[f"{n}_scale"].item())
        w_float = (q.astype(np.float32)) * scale
        b_int_name = f"{n}_b_int"
        if b_int_name in data:
            b_int = data[b_int_name].astype(np.int32)
            b_float = b_int.astype(np.float32) * scale
        else:
            b_float = None
        deq[n] = {"w": w_float, "b": b_float, "scale": scale}
    return deq


def dequantized_inference_on_patch_dict(deq, patch):
    """
    A minimal dequantized float inference using the dequantized conv weights from `deq`.
    patch: numpy array shape (3,5,5) float32 in [0,1]
    returns scalar float prediction
    This mimics the model forward pass with dequantized weights.
    """
    # conv1
    # format in deq: keys correspond to named modules in model (e.g., conv1, conv2, ...)
    x = patch[np.newaxis, ...]  # (1,3,5,5)
    # conv1
    w1 = deq["conv1"]["w"]
    b1 = deq["conv1"]["b"] if deq["conv1"]["b"] is not None else None

    # perform conv as PyTorch would do: simple direct conv since small
    def conv2d_numpy(inp, w, b, padding=1):
        Cin, H, W = inp.shape
        Cout, _, kh, kw = w.shape
        out = np.zeros((Cout, H, W), dtype=np.float32)
        pad = padding
        inp_p = np.pad(inp, ((0, 0), (pad, pad), (pad, pad)), mode='edge')
        for cout in range(Cout):
            for i in range(H):
                for j in range(W):
                    patch = inp_p[:, i:i + kh, j:j + kw]  # Cin,kh,kw
                    out[cout, i, j] = np.sum(w[cout, :, :, :] * patch)
            if b is not None:
                out[cout, :, :] += b[cout]
        return out

    y1 = np.maximum(0.0, conv2d_numpy(patch, w1, b1, padding=1))  # (12,5,5)
    # conv2
    w2 = deq["conv2"]["w"]
    b2 = deq["conv2"]["b"] if deq["conv2"]["b"] is not None else None
    y2 = np.maximum(0.0, conv2d_numpy(y1, w2, b2, padding=1))  # (6,5,5)
    # conv3
    w3 = deq["conv3"]["w"]
    b3 = deq["conv3"]["b"] if deq["conv3"]["b"] is not None else None
    y3 = np.maximum(0.0, conv2d_numpy(y2, w3, b3, padding=1))  # (6,5,5)
    # conv4 (1x1)
    w4 = deq["conv4"]["w"]
    b4 = deq["conv4"]["b"] if deq["conv4"]["b"] is not None else None
    # conv4 is 1x1 -> implement without padding
    cout, cin, kh, kw = w4.shape
    assert kh == 1 and kw == 1
    out4 = np.zeros((cout, 5, 5), dtype=np.float32)
    for cout_i in range(cout):
        out4[cout_i, :, :] = np.sum(w4[cout_i, :, 0, 0].reshape(-1, 1, 1) * y3, axis=0)
        if b4 is not None:
            out4[cout_i, :, :] += b4[cout_i]
    # center pixel
    pred = float(out4[0, HALF, HALF])
    pred = np.clip(pred, 0.0, 1.0)
    return pred


# ---------- Training & evaluation ----------
def train_model(model, train_loader, val_loader, epochs=5, save_dir="./out"):
    model.to(DEVICE)
    opt = optim.Adam(model.parameters(), lr=1e-3, weight_decay=1e-6)
    scheduler = optim.lr_scheduler.ReduceLROnPlateau(opt, 'min', factor=0.5, patience=3, verbose=True)
    criterion = nn.MSELoss()
    best_val = 1e9
    os.makedirs(save_dir, exist_ok=True)
    for ep in range(1, epochs + 1):
        model.train()
        running = 0.0
        for xb, yb in tqdm(train_loader, desc=f"Train ep{ep}", leave=False):
            xb = xb.to(DEVICE)
            yb = yb.to(DEVICE)
            opt.zero_grad()
            out = model(xb)
            loss = criterion(out, yb)
            loss.backward()
            opt.step()
            running += loss.item() * xb.size(0)
        train_mse = running / len(train_loader.dataset)
        # val
        model.eval()
        val_mse = 0.0
        val_mae = 0.0
        with torch.no_grad():
            for xb, yb in val_loader:
                xb = xb.to(DEVICE)
                yb = yb.to(DEVICE)
                out = model(xb)
                val_mse += ((out - yb) ** 2).sum().item()
                val_mae += torch.abs(out - yb).sum().item()
        val_mse = val_mse / len(val_loader.dataset)
        val_mae = val_mae / len(val_loader.dataset)
        scheduler.step(val_mse)
        print(f"Epoch {ep}: train_mse={train_mse:.6f}  val_mse={val_mse:.6f}  val_mae={val_mae:.6f}")
        if val_mse < best_val:
            best_val = val_mse
            torch.save(model.state_dict(), os.path.join(save_dir, "best_tiny_transnet.pth"))
            print("Saved best model.")
    return model


# ---------- Main function (replaces CLI) ----------
def main():

    print("Starting TinyTransNet training...")
    print(f"Using device: {DEVICE}")

    # Use CONFIG instead of args
    os.makedirs(CONFIG['save_dir'], exist_ok=True)

    print("Building pairs...")
    train_pairs = build_pairs_from_dirs(CONFIG['hazy_train'], CONFIG['trans_train'], file_list=CONFIG['train_list'])
    test_pairs = build_pairs_from_dirs(CONFIG['hazy_test'], CONFIG['trans_test'], file_list=CONFIG['test_list'])

    if len(train_pairs) == 0:
        raise RuntimeError(f"No training pairs found in {CONFIG['hazy_train']} and {CONFIG['trans_train']}")
    if len(test_pairs) == 0:
        raise RuntimeError(f"No testing pairs found in {CONFIG['hazy_test']} and {CONFIG['trans_test']}")

    print(f"Train pairs: {len(train_pairs)}, Test pairs: {len(test_pairs)}")

    train_ds = TransmissionPatchDataset(train_pairs, patches_per_image=CONFIG['patches_per_image'], augment=True)
    val_ds = TransmissionPatchDataset(test_pairs, patches_per_image=CONFIG['val_patches_per_image'], augment=False)

    train_loader = DataLoader(train_ds, batch_size=CONFIG['batch_size'], shuffle=True, num_workers=2, pin_memory=True)
    val_loader = DataLoader(val_ds, batch_size=CONFIG['batch_size'], shuffle=False, num_workers=2, pin_memory=True)

    model = TinyTransNet()
    print("Model parameter count:", count_parameters(model))  # expect 1327

    model = train_model(model, train_loader, val_loader, epochs=CONFIG['epochs'], save_dir=CONFIG['save_dir'])

    # load best
    best_path = os.path.join(CONFIG['save_dir'], "best_tiny_transnet_v2.pth")
    model.load_state_dict(torch.load(best_path, map_location=DEVICE))
    model.eval()

    # sliding predict first few test images and save
    for i, (hpath, _) in enumerate(test_pairs[:4]):
        hazy = Image.open(hpath).convert("RGB")
        pred_map = sliding_predict_full_image(model, hazy, device=DEVICE, batch=1024)
        out_path = os.path.join(CONFIG['save_dir'], f"pred_{i}.png")
        Image.fromarray(np.uint8(pred_map * 255.0)).save(out_path)
        print("Saved", out_path)

    # export quantized
    quant_path = os.path.join(CONFIG['save_dir'], "tiny_transnet_quant.npz")
    export_quantized_model_pytorch(model, export_path=quant_path)

    # dequantized verify: compare float model & dequantized weights on a random patch
    deq = load_quantized_and_dequantize(quant_path)
    # sample a random patch from first train image for verification
    sample_img = Image.open(train_pairs[0][0]).convert("RGB")
    w, h = sample_img.size
    sx = random.randint(HALF, w - 1 - HALF)
    sy = random.randint(HALF, h - 1 - HALF)
    patch = np.array(sample_img).astype(np.float32) / 255.0
    patch = np.transpose(patch[sy - HALF:sy + HALF + 1, sx - HALF:sx + HALF + 1, :], (2, 0, 1))
    # model float output
    with torch.no_grad():
        xin = torch.from_numpy(patch[np.newaxis, ...]).float().to(DEVICE)
        float_pred = float(model(xin).cpu().numpy()[0])
    deq_pred = dequantized_inference_on_patch_dict(deq, patch)
    print(f"Verification: float_model_pred={float_pred:.6f}, dequant_deq_pred={deq_pred:.6f}")

    print("Done. Saved artifacts in:", CONFIG['save_dir'])


if __name__ == "__main__":
    main()
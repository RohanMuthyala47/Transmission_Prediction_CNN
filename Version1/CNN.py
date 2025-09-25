from __future__ import print_function
import argparse
import torch
import torch.nn as nn
import torch.nn.functional as F
import torch.optim as optim
from torchvision import datasets, transforms
from torch.autograd import Variable
import numpy as np
from matplotlib import pyplot
import os
import cv2
from tqdm import tqdm

import warnings
warnings.filterwarnings('ignore')

# Dataset Paths
train_hazy = "C:/Users/Rohan/Downloads/archive/RESIDE-6K/training/hazy"
train_gt   = "C:/Users/Rohan/Downloads/archive/RESIDE-6K/training/ground_truth"
test_hazy  = "C:/Users/Rohan/Downloads/archive/RESIDE-6K/testing/hazy"
test_gt    = "C:/Users/Rohan/Downloads/archive/RESIDE-6K/testing/ground_truth"

batch_size = 64


def compute_transmission_train(train_hazy_images, train_gt_images, output_folder=None):
    """
    Compute transmission maps for image pairs from hazy and ground truth folders.

    T(x,y) = (I(x,y) - A) / (J(x,y) - A)

    Args:
        train_hazy_images (str): Path to hazy images.
        train_gt_images (str): Path to ground truth images.
        output_folder (str, optional): Path to save transmission maps. If None, just return.

    Returns:
        dict: {filename: transmission_map (numpy array)}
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

trans_maps = compute_transmission_train(
    train_hazy_images = train_hazy,
    train_gt_images = train_gt,
    output_folder = "C:/Users/Rohan/Downloads/archive/RESIDE-6K/training/transmission"
)

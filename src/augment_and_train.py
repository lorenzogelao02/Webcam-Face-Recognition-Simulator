import os
# Prevent OpenMP runtime errors on Windows
os.environ['KMP_DUPLICATE_LIB_OK'] = 'TRUE'

import sys
import shutil
import glob
import cv2
import numpy as np
import torch
from torch import nn
import torch.optim as optim
from torch.utils.data import DataLoader
from torchvision import datasets, transforms
from core import model
import time

def safe_clear_dir(d):
    """Safely delete files in a directory without deleting the directory itself to avoid permission errors with locks."""
    if not os.path.exists(d):
        return
    for filename in os.listdir(d):
        file_path = os.path.join(d, filename)
        try:
            if os.path.isfile(file_path) or os.path.islink(file_path):
                os.unlink(file_path)
            elif os.path.isdir(file_path):
                shutil.rmtree(file_path)
        except Exception as e:
            # Skip locked files
            print(f"Warning: Could not remove {file_path} (it may be locked by another process): {e}")

def copy_subset(src_dir, dst_dir, max_files=100):
    os.makedirs(dst_dir, exist_ok=True)
    safe_clear_dir(dst_dir)
    
    files = [f for f in os.listdir(src_dir) if f.endswith('.jpg')]
    # Spaced sampling to ensure a diverse mix of augmentations (raw, flip, light, dark, blur)
    if len(files) > max_files:
        indices = np.linspace(0, len(files) - 1, max_files, dtype=int)
        to_copy = [files[idx] for idx in indices]
    else:
        to_copy = files
        
    copied = 0
    for filename in to_copy:
        try:
            shutil.copy2(os.path.join(src_dir, filename), os.path.join(dst_dir, filename))
            copied += 1
        except Exception as e:
            print(f"Warning: Could not copy {filename}: {e}")
    return copied

def main():
    print("==================================================")
    print("STARTING MODEL OPTIMIZATION PIPELINE (FAST CPU)")
    print("==================================================")
    
    # Search paths for the original group workspace
    possible_paths = [
        "c:/Users/loren/OneDrive - Danmarks Tekniske Universitet/Spring2026/Dataset_HWSW/HW-SW-Codesign-Group-4",
        "../Dataset_HWSW/HW-SW-Codesign-Group-4",
        "../../Dataset_HWSW/HW-SW-Codesign-Group-4"
    ]
    src_workspace = None
    for path in possible_paths:
        if os.path.exists(os.path.join(path, "augmented_faces")):
            src_workspace = path
            break

    if src_workspace is None:
        print("Error: Could not locate group workspace augmented_faces directory.")
        print("Expected it in one of these directories:")
        for p in possible_paths:
            print(f" - {p}")
        sys.exit(1)

    print(f"Using group workspace at: {os.path.abspath(src_workspace)}")
    
    # Create local dataset directory structure
    local_dataset_root = "./dataset"
    os.makedirs(local_dataset_root, exist_ok=True)
    
    # Copy subsets (max 100 images per class for fast training and balanced dataset)
    print("Copying subset of Daniel's original training images...")
    copy_subset(
        os.path.join(src_workspace, "augmented_faces", "2"), 
        os.path.join(local_dataset_root, "Daniel"),
        max_files=100
    )
    print("Copying subset of Francisco's original training images...")
    copy_subset(
        os.path.join(src_workspace, "augmented_faces", "3"), 
        os.path.join(local_dataset_root, "Francisco"),
        max_files=100
    )
    print("Copying subset of Lorenzo's original training images...")
    copy_subset(
        os.path.join(src_workspace, "augmented_faces", "1"), 
        os.path.join(local_dataset_root, "Lorenzo"),
        max_files=100
    )
    
    # 3. Add and augment raw webcam images for Lorenzo
    raw_webcam_dir = "./dataset_raw/Lorenzo"
    webcam_count = 0
    if os.path.exists(raw_webcam_dir):
        webcam_files = glob.glob(os.path.join(raw_webcam_dir, "*.jpg"))
        print(f"Found {len(webcam_files)} raw webcam images for Lorenzo. Applying augmentations...")
        for i, filepath in enumerate(webcam_files):
            img = cv2.imread(filepath)
            if img is None:
                continue
            
            # Apply same augmentations used for the ESP dataset to ensure consistency
            name = f"webcam_augmented_{i}"
            try:
                cv2.imwrite(os.path.join(local_dataset_root, "Lorenzo", f"{name}_raw.jpg"), img)
                cv2.imwrite(os.path.join(local_dataset_root, "Lorenzo", f"{name}_flip.jpg"), cv2.flip(img, 1))
                cv2.imwrite(os.path.join(local_dataset_root, "Lorenzo", f"{name}_light.jpg"), cv2.convertScaleAbs(img, alpha=1.0, beta=45))
                cv2.imwrite(os.path.join(local_dataset_root, "Lorenzo", f"{name}_dark.jpg"), cv2.convertScaleAbs(img, alpha=1.0, beta=-45))
                cv2.imwrite(os.path.join(local_dataset_root, "Lorenzo", f"{name}_blur.jpg"), cv2.GaussianBlur(img, (5, 5), 0))
                webcam_count += 5
            except Exception as e:
                print(f"Warning: Failed to augment image {filepath}: {e}")
        print(f"Successfully generated {webcam_count} augmented webcam images in dataset/Lorenzo.")
    else:
        print("No raw webcam images found in dataset_raw/Lorenzo. Fine-tuning on base dataset only.")
    
    # Log dataset counts
    print("Dataset stats:")
    for label in ["Daniel", "Francisco", "Lorenzo"]:
        p = os.path.join(local_dataset_root, label)
        if os.path.exists(p):
            print(f" - {label}: {len(os.listdir(p))} images")
            
    # Setup PyTorch DataLoader
    train_transform = transforms.Compose([
        transforms.Resize((112, 96)),
        transforms.ToTensor(),
        transforms.Normalize([0.5, 0.5, 0.5], [0.5, 0.5, 0.5])
    ])
    
    trainset = datasets.ImageFolder(root=local_dataset_root, transform=train_transform)
    print(f"Assembled training dataset has {len(trainset)} total images across classes: {trainset.classes}")
    
    if trainset.classes != ['Daniel', 'Francisco', 'Lorenzo']:
        print(f"Error: Folder classes order {trainset.classes} does not match target classes ['Daniel', 'Francisco', 'Lorenzo']")
        sys.exit(1)

    # Load configuration parameters
    try:
        from config import BATCH_SIZE, TOTAL_EPOCH
        batch_size = BATCH_SIZE
        total_epochs = TOTAL_EPOCH
        print(f"Successfully loaded config: BATCH_SIZE={batch_size}, TOTAL_EPOCH={total_epochs}")
    except ImportError:
        batch_size = 16
        total_epochs = 10
        print(f"Config import failed. Using defaults: BATCH_SIZE={batch_size}, TOTAL_EPOCH={total_epochs}")

    trainloader = DataLoader(trainset, batch_size=batch_size, shuffle=True, num_workers=0, drop_last=False)
    
    # Initialize networks
    device = torch.device("cpu")
    print("Initializing MobileFaceNet model layers on CPU...")
    net = model.MobileFacenet().to(device)
    ArcMargin = model.ArcMarginProduct(128, 3).to(device)
    
    # Load base checkpoint
    ckpt_path = "model/best/050.ckpt"
    if os.path.exists(ckpt_path):
        print(f"Loading checkpoint weights from: {ckpt_path}...")
        ckpt = torch.load(ckpt_path, map_location=device, weights_only=True)
        net.load_state_dict(ckpt['net_state_dict'])
        if 'classifier_state_dict' in ckpt:
            ArcMargin.load_state_dict(ckpt['classifier_state_dict'])
            print("Successfully loaded classifier layer weights.")
        else:
            print("Warning: Classifier weights missing in checkpoint, using randomized output weights.")
    else:
        print(f"Error: Base checkpoint {ckpt_path} was not found.")
        sys.exit(1)
        
    # Freeze all layers of net except linear1 (embedding projection layer)
    # The backbone feature extractor is already robustly trained, 
    # freezing it speeds up CPU training 10x and prevents domain distortion.
    print("Freezing feature extractor layers. Keeping only embedding projection (linear1) and ArcMargin active.")
    for param in net.parameters():
        param.requires_grad = False
        
    for param in net.linear1.parameters():
        param.requires_grad = True
        
    for param in ArcMargin.parameters():
        param.requires_grad = True
        
    # Set up loss and Adam optimizer for fast convergence on active parameters
    criterion = nn.CrossEntropyLoss()
    optimizer = optim.Adam([
        {'params': net.linear1.parameters(), 'lr': 0.001, 'weight_decay': 1e-4},
        {'params': ArcMargin.parameters(), 'lr': 0.001, 'weight_decay': 1e-4}
    ])
    
    # Run fine-tuning epochs
    print(f"Running fine-tuning training loop for {total_epochs} epochs...")
    sys.stdout.flush()
    
    for epoch in range(1, total_epochs + 1):
        net.train()
        ArcMargin.train()
        
        epoch_loss = 0.0
        correct = 0
        total = 0
        since = time.time()
        
        for img, label in trainloader:
            img, label = img.to(device), label.to(device)
            batch_size = img.size(0)
            
            optimizer.zero_grad()
            
            embeddings = net(img)
            logits = ArcMargin(embeddings, label)
            loss = criterion(logits, label)
            loss.backward()
            optimizer.step()
            
            epoch_loss += loss.item() * batch_size
            
            # Predict labels
            _, predicted = torch.max(logits, 1)
            correct += (predicted == label).sum().item()
            total += batch_size
            
        epoch_loss = epoch_loss / total
        accuracy = (correct / total) * 100
        elapsed = time.time() - since
        
        # Format string parsed by the frontend to update progress
        print(f"Epoch {epoch}/{total_epochs}: Loss = {epoch_loss:.4f}, Accuracy = {accuracy:.2f}%, Time = {elapsed:.1f}s")
        sys.stdout.flush()
        
    # Save the fine-tuned checkpoint
    save_dir = "model/best"
    os.makedirs(save_dir, exist_ok=True)
    save_path = os.path.join(save_dir, "050_finetuned.ckpt")
    
    print(f"Saving new fine-tuned weights to: {save_path}...")
    torch.save({
        'epoch': total_epochs,
        'net_state_dict': net.state_dict(),
        'classifier_state_dict': ArcMargin.state_dict()
    }, save_path)
    
    print("==================================================")
    print("OPTIMIZATION PIPELINE COMPLETED SUCCESSFULLY!")
    print("==================================================")
    sys.stdout.flush()

if __name__ == "__main__":
    main()

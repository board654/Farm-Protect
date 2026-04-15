import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import Dataset, DataLoader
import os
import cv2
import numpy as np

# Import the UNet model we created
from unet_model import WaterloggingUNet

# ==========================================
# 1. Dataset Loader defined for your data
# ==========================================
class SatelliteWaterDataset(Dataset):
    """
    Loads Satellite images and corresponding water masks.
    X: Satellite images (e.g. RGB)
    Y: Masks where 1 = Water, 0 = Dry Land
    """
    def __init__(self, image_dir, mask_dir, img_size=(256, 256)):
        self.image_dir = image_dir
        self.mask_dir = mask_dir
        self.img_size = img_size
        self.images = [f for f in os.listdir(image_dir) if f.endswith('.jpg') or f.endswith('.png')]

    def __len__(self):
        return len(self.images)

    def __getitem__(self, idx):
        img_name = self.images[idx]
        img_path = os.path.join(self.image_dir, img_name)
        
        # Assuming masks have the same filename as images
        mask_path = os.path.join(self.mask_dir, img_name)

        # Read Image and Mask
        image = cv2.imread(img_path)
        image = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
        image = cv2.resize(image, self.img_size)
        
        mask = cv2.imread(mask_path, cv2.IMREAD_GRAYSCALE)
        mask = cv2.resize(mask, self.img_size)
        
        # Normalize and convert to PyTorch tensors
        image = image.astype(np.float32) / 255.0
        mask = mask.astype(np.float32) / 255.0
        
        # Convert mask to binary (0 and 1)
        mask = np.where(mask > 0.5, 1.0, 0.0)

        # PyTorch expects shape [Channels, Height, Width]
        image = np.transpose(image, (2, 0, 1))
        mask = np.expand_dims(mask, axis=0) # Shape [1, H, W]

        return torch.tensor(image), torch.tensor(mask)

# ==========================================
# 2. Training Loop Setup
# ==========================================
def train_model():
    # Model device selection (GPU if available)
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    print(f"Using device: {device}")

    # Load UNet
    model = WaterloggingUNet(n_channels=3, n_classes=1).to(device)

    # Dice Loss / BCE Loss are common for UNet semantic segmentation
    criterion = nn.BCELoss() # Binary Cross Entropy because it's Water vs No-Water
    optimizer = optim.Adam(model.parameters(), lr=1e-4)

    # Initialize Dataset and Dataloader
    # NOTE: You will need to create 'data/images' and 'data/masks' directories
    img_dir = "data/images"
    mask_dir = "data/masks"
    
    if not os.path.exists(img_dir) or not os.path.exists(mask_dir):
        print("Note: Please place your satellite dataset in ml/data/images and corresponding target masks in ml/data/masks")
        return

    dataset = SatelliteWaterDataset(img_dir, mask_dir)
    dataloader = DataLoader(dataset, batch_size=8, shuffle=True)

    epochs = 20

    print("--- Starting UNet Training ---")
    for epoch in range(epochs):
        model.train()
        epoch_loss = 0

        for batch_images, batch_masks in dataloader:
            batch_images = batch_images.to(device)
            batch_masks = batch_masks.to(device)

            # Forward pass
            predictions = model(batch_images)
            loss = criterion(predictions, batch_masks)

            # Backward pass & Optimize
            optimizer.zero_grad()
            loss.backward()
            optimizer.step()

            epoch_loss += loss.item()

        print(f"Epoch [{epoch+1}/{epochs}] | Loss: {epoch_loss/len(dataloader):.4f}")

    # Save trained model weights
    torch.save(model.state_dict(), 'waterlogging_unet.pth')
    print("Training complete. Model saved as 'waterlogging_unet.pth'")

if __name__ == "__main__":
    train_model()

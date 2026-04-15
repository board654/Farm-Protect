import os
import sys
import base64
import numpy as np
import cv2
from fastapi import FastAPI, File, UploadFile, HTTPException
from fastapi.middleware.cors import CORSMiddleware

app = FastAPI()

# Enable CORS for the frontend
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

# Exception handling for PyTorch DLL load issues on Python 3.14
try:
    import torch
    sys.path.append(os.path.join(os.path.dirname(__file__), "ml"))
    from unet_model import WaterloggingUNet
    
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    model = WaterloggingUNet(n_channels=3, n_classes=1).to(device)
    
    model_path = os.path.join(os.path.dirname(__file__), "ml", "waterlogging_unet.pth")
    if os.path.exists(model_path):
        model.load_state_dict(torch.load(model_path, map_location=device))
        print(f"Loaded trained weights from {model_path}")
    else:
        print("Warning: No trained weights found. Using untrained model for demonstration.")
    
    model.eval()
    HAS_TORCH = True
except Exception as e:
    print(f"Notice: PyTorch failed to load (common in early Python 3.14). Using CV fallback mode. Error: {e}")
    HAS_TORCH = False

def process_image(image_bytes: bytes, target_size=(256, 256)):
    nparr = np.frombuffer(image_bytes, np.uint8)
    image = cv2.imdecode(nparr, cv2.IMREAD_COLOR)
    original_size = (image.shape[1], image.shape[0])
    
    img_rgb = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
    img_resized = cv2.resize(img_rgb, target_size)
    
    if HAS_TORCH:
        img_norm = img_resized.astype(np.float32) / 255.0
        img_tensor = torch.tensor(np.transpose(img_norm, (2, 0, 1))).unsqueeze(0).to(device)
        return image, img_tensor, original_size
    else:
        # Pass raw resized image for fallback heuristic
        return image, img_resized, original_size

def run_model_fallback(img_rgb):
    # Fallback heuristic using OpenCV color filtering when PyTorch cannot load
    hsv = cv2.cvtColor(img_rgb, cv2.COLOR_RGB2HSV)
    
    # Simple thresholds for blue/cyan and dark muddy water roughly mirroring the JS
    # Blue/Cyan water
    lower_water = np.array([85, 20, 20])
    upper_water = np.array([130, 255, 200])
    mask1 = cv2.inRange(hsv, lower_water, upper_water)
    
    # Dark muddy water (very low lightness/value, low saturation)
    lower_dark = np.array([0, 0, 0])
    upper_dark = np.array([180, 60, 45])
    mask2 = cv2.inRange(hsv, lower_dark, upper_dark)
    
    combined_mask = cv2.bitwise_or(mask1, mask2)
    # Output expected in [0, 1] range to match ML output format
    return (combined_mask / 255.0).astype(np.float32)

def run_model(tensor_or_img):
    if HAS_TORCH:
        with torch.no_grad():
            output = model(tensor_or_img)
            mask = output.squeeze().cpu().numpy()
        return mask
    else:
        return run_model_fallback(tensor_or_img)

def generate_overlay_and_stats(original_img, mask, original_size):
    mask_resized = cv2.resize(mask, original_size)
    binary_mask = (mask_resized > 0.5).astype(np.uint8)
    
    total_pixels = binary_mask.size
    water_pixels = np.sum(binary_mask)
    water_percent = round((water_pixels / max(total_pixels, 1)) * 100, 2)
    dry_percent = round(100 - water_percent, 2)
    
    overlay = cv2.cvtColor(original_img, cv2.COLOR_BGR2BGRA)
    land_mask = 1 - binary_mask
    overlay[:, :, 0] = np.where(land_mask, np.clip(overlay[:, :, 0] * 0.6, 0, 255), overlay[:, :, 0])
    overlay[:, :, 1] = np.where(land_mask, np.clip(overlay[:, :, 1] * 0.8 + 40, 0, 255), overlay[:, :, 1])
    overlay[:, :, 2] = np.where(land_mask, np.clip(overlay[:, :, 2] * 0.7 + 20, 0, 255), overlay[:, :, 2])
    overlay[:, :, 3] = np.where(land_mask, 220, overlay[:, :, 3])
    
    # Highlight water in blue
    overlay[:, :, 0] = np.where(binary_mask, 255, overlay[:, :, 0]) 
    overlay[:, :, 1] = np.where(binary_mask, 100, overlay[:, :, 1])
    overlay[:, :, 2] = np.where(binary_mask, 30, overlay[:, :, 2])
    overlay[:, :, 3] = np.where(binary_mask, 200, overlay[:, :, 3])
    
    _, buffer = cv2.imencode('.png', overlay)
    encoded_overlay = base64.b64encode(buffer).decode('utf-8')
    
    return encoded_overlay, water_percent, dry_percent, int(total_pixels), int(water_pixels)

@app.post("/analyze/single")
async def analyze_single(file: UploadFile = File(...)):
    try:
        contents = await file.read()
        original_img, img_tensor, original_size = process_image(contents)
        mask = run_model(img_tensor)
        overlay_b64, water_pct, dry_pct, total_px, water_px = generate_overlay_and_stats(original_img, mask, original_size)
        
        return {
            "success": True,
            "encoded_overlay": overlay_b64,
            "waterPercent": water_pct,
            "dryPercent": dry_pct,
            "totalPixels": total_px,
            "waterPixels": water_px
        }
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))

@app.post("/analyze/comparison")
async def analyze_comparison(reference: UploadFile = File(...), current: UploadFile = File(...)):
    try:
        ref_contents = await reference.read()
        cur_contents = await current.read()
        
        _, ref_tensor, _ = process_image(ref_contents)
        cur_img, cur_tensor, original_size = process_image(cur_contents)
        
        cur_mask = run_model(cur_tensor)
        
        overlay_b64, water_pct, dry_pct, total_px, water_px = generate_overlay_and_stats(cur_img, cur_mask, original_size)
        
        return {
            "success": True,
            "encoded_overlay": overlay_b64,
            "waterPercent": water_pct,
            "dryPercent": dry_pct,
            "totalPixels": total_px,
            "waterPixels": water_px
        }
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))

if __name__ == "__main__":
    import uvicorn
    uvicorn.run(app, host="0.0.0.0", port=8001)

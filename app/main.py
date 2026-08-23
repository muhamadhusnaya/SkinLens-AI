import base64
import io
import os
import torch
import numpy as np
from fastapi import FastAPI, File, UploadFile, Form, HTTPException
from fastapi.staticfiles import StaticFiles
from fastapi.responses import HTMLResponse
from PIL import Image
from torchvision import transforms

from models.architectures import ResUNet, CBAMResUNet

app = FastAPI(title="Skin Lesion Segmentation AI")

# Load Models
DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")
models = {}

def load_models():
    base_dir = os.path.dirname(os.path.abspath(__file__))
    resunet_path = os.path.join(base_dir, "models", "weights", "best_resunet.pth")
    cbam_path = os.path.join(base_dir, "models", "weights", "best_cbam_resunet.pth")
    
    # Init ResUNet
    if os.path.exists(resunet_path):
        resunet = ResUNet(encoder_name='resnet34', pretrained=False)
        resunet.load_state_dict(torch.load(resunet_path, map_location=DEVICE))
        resunet.to(DEVICE)
        resunet.eval()
        models['resunet'] = resunet
        print("ResUNet loaded successfully.")
    else:
        print(f"WARNING: ResUNet weights not found at {resunet_path}")
    
    # Init CBAM ResUNet
    if os.path.exists(cbam_path):
        cbam = CBAMResUNet(encoder_name='resnet34', pretrained=False)
        cbam.load_state_dict(torch.load(cbam_path, map_location=DEVICE))
        cbam.to(DEVICE)
        cbam.eval()
        models['cbam'] = cbam
        print("CBAM ResUNet loaded successfully.")
    else:
        print(f"WARNING: CBAM weights not found at {cbam_path}")

load_models()

# Preprocessing
transform = transforms.Compose([
    transforms.Resize((256, 256)),
    transforms.ToTensor(),
])

def image_to_base64(img: Image.Image) -> str:
    buffered = io.BytesIO()
    img.save(buffered, format="PNG")
    return base64.b64encode(buffered.getvalue()).decode("utf-8")

import cv2

def generate_gradcam(model, image_tensor):
    model.eval()
    features = []
    gradients = []
    
    def forward_hook(module, input, output):
        features.append(output)
        
    def backward_hook(module, grad_input, grad_output):
        gradients.append(grad_output[0])
        
    target_layer = model.decoder1
    handle_forward = target_layer.register_forward_hook(forward_hook)
    handle_backward = target_layer.register_backward_hook(backward_hook)
    
    output = model(image_tensor)
    pred_mask = (output > 0.5).float()
    
    if pred_mask.sum() == 0:
        pred_mask = torch.ones_like(output)
        
    model.zero_grad()
    output.backward(gradient=pred_mask, retain_graph=True)
    
    handle_forward.remove()
    handle_backward.remove()
    
    if len(gradients) == 0 or len(features) == 0:
        return np.zeros((256, 256), dtype=np.uint8)
        
    grads = gradients[0].cpu().data.numpy()[0]
    fmap = features[0].cpu().data.numpy()[0]
    
    weights = np.mean(grads, axis=(1, 2))
    
    cam = np.zeros(fmap.shape[1:], dtype=np.float32)
    for i, w in enumerate(weights):
        cam += w * fmap[i]
        
    cam = np.maximum(cam, 0)
    
    if np.max(cam) != 0:
        cam = cam / np.max(cam)
        
    cam = cv2.resize(cam, (256, 256))
    cam_uint8 = np.uint8(255 * cam)
    heatmap = cv2.applyColorMap(cam_uint8, cv2.COLORMAP_JET)
    
    return heatmap

@app.post("/predict")
async def predict(file: UploadFile = File(...), model_type: str = Form("cbam")):
    if model_type not in models:
        raise HTTPException(status_code=400, detail=f"Model '{model_type}' not loaded or unavailable.")
    
    model = models[model_type]
    
    try:
        contents = await file.read()
        image = Image.open(io.BytesIO(contents)).convert("RGB")
        original_size = image.size
        
        # Preprocess
        input_tensor = transform(image).unsqueeze(0).to(DEVICE)
        
        # Predict Mask
        with torch.no_grad():
            output = model(input_tensor)
            
        pred_mask = output.squeeze().cpu().numpy()
        pred_mask = (pred_mask > 0.5).astype(np.uint8) * 255
        
        mask_img = Image.fromarray(pred_mask, mode='L')
        mask_img = mask_img.resize(original_size, resample=Image.NEAREST)
        base64_mask = image_to_base64(mask_img)
        
        # Generate Grad-CAM Heatmap
        heatmap = generate_gradcam(model, input_tensor)
        
        # Prepare original image for overlay
        ori_cv = np.array(image)
        ori_cv = ori_cv[:, :, ::-1].copy() # RGB to BGR
        ori_resized = cv2.resize(ori_cv, (256, 256))
        
        # Overlay Grad-CAM onto the resized original
        gradcam_overlay = cv2.addWeighted(ori_resized, 0.5, heatmap, 0.5, 0)
        gradcam_overlay_rgb = cv2.cvtColor(gradcam_overlay, cv2.COLOR_BGR2RGB)
        
        # Convert back to PIL Image and original size
        gradcam_img = Image.fromarray(gradcam_overlay_rgb)
        gradcam_img = gradcam_img.resize(original_size, resample=Image.BILINEAR)
        base64_gradcam = image_to_base64(gradcam_img)
        
        return {
            "mask_base64": base64_mask,
            "gradcam_base64": base64_gradcam
        }
        
    except Exception as e:
        import traceback
        traceback.print_exc()
        raise HTTPException(status_code=500, detail=str(e))

# Serve frontend
base_dir = os.path.dirname(os.path.abspath(__file__))
static_dir = os.path.join(base_dir, "static")

# Pastikan folder statis ada sebelum di-mount
if not os.path.exists(static_dir):
    os.makedirs(static_dir)

app.mount("/", StaticFiles(directory=static_dir, html=True), name="static")

if __name__ == "__main__":
    import uvicorn
    uvicorn.run("main:app", host="0.0.0.0", port=7860, reload=True)

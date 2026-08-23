import os
import sys
import torch
import torch.nn.functional as F
from PIL import Image
import numpy as np
import cv2

sys.path.append(os.path.dirname(os.path.abspath(__file__)))
from models.architectures import CBAMResUNet

def generate_gradcam(model, image_tensor):
    """
    Simple Grad-CAM implementation for segmentation models.
    We attach hooks to the last feature map before the final 1x1 convolution.
    """
    model.eval()
    
    features = []
    gradients = []
    
    def forward_hook(module, input, output):
        features.append(output)
        
    def backward_hook(module, grad_input, grad_output):
        gradients.append(grad_output[0])
        
    # Hook into the output of decoder1 (before final_conv)
    target_layer = model.decoder1
    handle_forward = target_layer.register_forward_hook(forward_hook)
    handle_backward = target_layer.register_backward_hook(backward_hook)
    
    # Forward pass
    output = model(image_tensor)
    
    # We want to activate the gradients for the predicted lesion area
    # Create a mask where prediction > 0.5
    pred_mask = (output > 0.5).float()
    
    # If the model didn't predict anything, just backprop from the max activation
    if pred_mask.sum() == 0:
        pred_mask = torch.ones_like(output)
        
    model.zero_grad()
    # Backward pass with the predicted mask as weights
    output.backward(gradient=pred_mask, retain_graph=True)
    
    # Remove hooks
    handle_forward.remove()
    handle_backward.remove()
    
    # Process gradients and features
    if len(gradients) == 0 or len(features) == 0:
        # Fallback if hooks fail
        return np.zeros((256, 256), dtype=np.uint8)
        
    grads = gradients[0].cpu().data.numpy()[0]
    fmap = features[0].cpu().data.numpy()[0]
    
    # Global average pooling on gradients
    weights = np.mean(grads, axis=(1, 2))
    
    # Create CAM
    cam = np.zeros(fmap.shape[1:], dtype=np.float32)
    for i, w in enumerate(weights):
        cam += w * fmap[i]
        
    # Apply ReLU
    cam = np.maximum(cam, 0)
    
    # Normalize
    if np.max(cam) != 0:
        cam = cam / np.max(cam)
        
    # Resize to 256x256
    cam = cv2.resize(cam, (256, 256))
    
    # Convert to colormap
    cam_uint8 = np.uint8(255 * cam)
    heatmap = cv2.applyColorMap(cam_uint8, cv2.COLORMAP_JET)
    
    return heatmap

def process_and_save_samples():
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    print(f"Using device: {device}")
    
    # Load model
    model = CBAMResUNet(encoder_name='resnet34', pretrained=False)
    weights_path = os.path.join(os.path.dirname(__file__), 'models/weights/best_cbam_resunet_seed29.pth')
    model.load_state_dict(torch.load(weights_path, map_location=device))
    model.float().to(device)
    model.eval()
    
    # Paths
    base_dir = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    test_dir = os.path.join(base_dir, 'dataverse_files', 'ISIC2018_Task3_Test_Images')
    out_dir = os.path.join(os.path.dirname(__file__), 'static', 'samples')
    os.makedirs(out_dir, exist_ok=True)
    
    # Select 3 images
    sample_images = ['ISIC_0034524.jpg', 'ISIC_0034525.jpg', 'ISIC_0034526.jpg']
    
    for i, img_name in enumerate(sample_images):
        idx = i + 1
        img_path = os.path.join(test_dir, img_name)
        if not os.path.exists(img_path):
            print(f"File not found: {img_path}")
            continue
            
        print(f"Processing sample {idx}...")
        
        # Load and resize image
        ori_img = cv2.imread(img_path)
        ori_img = cv2.cvtColor(ori_img, cv2.COLOR_BGR2RGB)
        resized_img = cv2.resize(ori_img, (256, 256))
        
        # Prepare for model
        input_tensor = resized_img.astype(np.float32) / 255.0
        # Normalize with ImageNet stats
        mean = np.array([0.485, 0.456, 0.406])
        std = np.array([0.229, 0.224, 0.225])
        input_tensor = (input_tensor - mean) / std
        input_tensor = torch.tensor(input_tensor).permute(2, 0, 1).unsqueeze(0).to(device)
        input_tensor = input_tensor.double()
        model.double()
        
        # Generate Grad-CAM
        heatmap = generate_gradcam(model, input_tensor)
        
        # Generate Mask
        with torch.no_grad():
            output = model(input_tensor)
            mask = (output > 0.5).float().cpu().numpy()[0, 0]
            mask_uint8 = np.uint8(mask * 255)
            
        # Create overlay for Grad-CAM
        resized_img_bgr = cv2.cvtColor(resized_img, cv2.COLOR_RGB2BGR)
        gradcam_overlay = cv2.addWeighted(resized_img_bgr, 0.5, heatmap, 0.5, 0)
        
        # Save images
        cv2.imwrite(os.path.join(out_dir, f'sample{idx}_ori.jpg'), cv2.cvtColor(resized_img, cv2.COLOR_RGB2BGR))
        cv2.imwrite(os.path.join(out_dir, f'sample{idx}_mask.png'), mask_uint8)
        cv2.imwrite(os.path.join(out_dir, f'sample{idx}_gradcam.png'), gradcam_overlay)
        
        print(f"Saved sample {idx} files.")

if __name__ == '__main__':
    process_and_save_samples()

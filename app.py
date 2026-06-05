import gradio as gr
import cv2
import mediapipe as mp
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

# ==========================================
# 1. DEFINE YOUR EXACT MODEL ARCHITECTURE
# ==========================================
class FaceEncoder(nn.Module):
    def __init__(self, embedding_dim=128):
        super().__init__()
        self.conv = nn.Sequential(
            nn.Conv2d(3, 32, 3, padding=1),  nn.BatchNorm2d(32),  nn.ReLU(), nn.MaxPool2d(2),  # 180 -> 90
            nn.Conv2d(32, 64, 3, padding=1), nn.BatchNorm2d(64),  nn.ReLU(), nn.MaxPool2d(2),  # 90 -> 45
            nn.Conv2d(64, 128, 3, padding=1),nn.BatchNorm2d(128), nn.ReLU(), nn.MaxPool2d(2),  # 45 -> 22
        )
        self.fc = nn.Sequential(
            nn.Flatten(),
            nn.Linear(128 * 22 * 22, 512),  
            nn.ReLU(), 
            nn.Dropout(0.3),
            nn.Linear(512, embedding_dim)
        )

    def forward(self, x):
        x = self.conv(x)
        x = self.fc(x)
        return F.normalize(x, p=2, dim=1)  # L2 Normalization maps output onto unit hypersphere
    
class SiameseNet(nn.Module):
    def __init__(self, embedding_dim=128):
        super().__init__()
        self.encoder = FaceEncoder(embedding_dim)  

    def forward(self, img_a, img_b):
        emb_a = self.encoder(img_a)
        emb_b = self.encoder(img_b)
        return emb_a, emb_b

# Initialize and map weights safely
device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
model = SiameseNet(embedding_dim=128).to(device)

try:
    model.load_state_dict(torch.load('weights.pth', map_location=device))
    print("Successfully loaded weights.pth!")
except FileNotFoundError:
    print("⚠️ WARNING: 'weights.pth' not found. Running inference with randomly initialized weights.")

model.eval()

# ==========================================
# 2. MATCH YOUR DATA PIPELINE TRANSFORMATIONS
# ==========================================
def transform_for_model(cropped_bgra_or_bgr):
    """
    Applies the exact data preprocessing steps used during your training loop:
    BGR -> RGB, Resize to 180x180, [0,255] normalized to [0,1], and transposed to CHW layout.
    """
    # Standardize image channels
    img_rgb = cv2.cvtColor(cropped_bgra_or_bgr, cv2.COLOR_BGR2RGB)
    
    # 180x180 Resizing match
    img_resized = cv2.resize(img_rgb, (180, 180), interpolation=cv2.INTER_LINEAR)
    
    # Value normalization [0.0, 1.0]
    img_normalized = img_resized.astype(np.float32) / 255.0
    
    # Transpose layout: (H, W, C) -> (C, H, W)
    img_chw = np.transpose(img_normalized, (2, 0, 1))
    
    # Add batch dimension and convert to tensor
    tensor_img = torch.from_numpy(img_chw).unsqueeze(0).to(device)
    return tensor_img, img_rgb

# ==========================================
# 3. MEDIAPIPE FACE TRACKER WITH HAIR OFFSET
# ==========================================
mp_face_detection = mp.solutions.face_detection
face_detection = mp_face_detection.FaceDetection(model_selection=0, min_detection_confidence=0.5)

def capture_face_context(image_np, offset_percentage=0.23):
    """
    Tracks the face layout and extends bounding boxes far enough upwards
    and outwards to capture your hair and overall facial shape structure.
    """
    h, w, _ = image_np.shape
    rgb_img = cv2.cvtColor(image_np, cv2.COLOR_BGR2RGB)
    results = face_detection.process(rgb_img)
    
    if not results.detections:
        return None 
    
    bbox = results.detections[0].location_data.relative_bounding_box
    x = int(bbox.xmin * w)
    y = int(bbox.ymin * h)
    box_w = int(bbox.width * w)
    box_h = int(bbox.height * h)
    
    # Expand boundaries to catch hair context safely
    offset_w = int(box_w * offset_percentage)
    offset_h = int(box_h * (offset_percentage + 0.25))  # Added headroom specifically for top hair profile
    
    new_x1 = max(0, x - offset_w)
    new_y1 = max(0, y - offset_h)
    new_x2 = min(w, x + box_w + offset_w)
    new_y2 = min(h, y + box_h + offset_h)
    
    return image_np[new_y1:new_y2, new_x1:new_x2]

# ==========================================
# 4. LIVE VERIFICATION PIPELINE
# ==========================================
def verify_identity(base_img, scan_img):
    if base_img is None or scan_img is None:
        return "Please capture/upload both pictures to compare.", None, None

    # Step A: Perform face context extraction
    base_crop = capture_face_context(base_img)
    scan_crop = capture_face_context(scan_img)
    
    if base_crop is None:
        return "Failed to recognize a face structure in your Baseline Image.", None, None
    if scan_crop is None:
        return "Failed to recognize a face structure in your Live Scanned Image.", None, None
    
    # Step B: Standardize images to (1, 3, 180, 180) PyTorch Tensors
    tensor_a, display_rgb_a = transform_for_model(base_crop)
    tensor_b, display_rgb_b = transform_for_model(scan_crop)
    
    # Step C: Inference & Distance calculation
    with torch.no_grad():
        emb_a, emb_b = model(tensor_a, tensor_b)
        euclidean_dist = F.pairwise_distance(emb_a, emb_b).item()
        
        # Adjust threshold based on your training Contrastive Loss Margin
        # Since outputs are L2 normalized, distance will range between 0.0 and 2.0
        threshold = 0.6  
        
        if euclidean_dist < threshold:
            status = f"✅ IDENTITY VERIFIED (Distance: {euclidean_dist:.4f})"
        else:
            status = f"❌ ACCESS DENIED: Faces Do Not Match (Distance: {euclidean_dist:.4f})"
            
    return status, display_rgb_a, display_rgb_b

# ==========================================
# 5. GRADIO USER INTERFACE
# ==========================================
with gr.Blocks(theme=gr.themes.Default()) as demo:
    gr.Markdown("# 🏢 Siamese Neural Network Identity Verification")
    gr.Markdown("This interface handles custom expanded hair-tracking regions and passes matching 180x180 tensors to your PyTorch Siamese network model pipeline.")
    
    with gr.Row():
        with gr.Column():
            gr.Markdown("### 1. Base Reference Registration")
            base_input = gr.Image(sources=["webcam", "upload"], type="numpy", label="Registered Master ID Photo")
            
        with gr.Column():
            gr.Markdown("### 2. Live Verification Check")
            scan_input = gr.Image(sources=["webcam"], type="numpy", label="Live Portal Scanner Snapshot")
            
    verify_button = gr.Button("🔒 Evaluate Authentication Match", variant="primary")
    
    with gr.Row():
        output_verdict = gr.Textbox(label="Security Analysis Result", interactive=False)
        
    with gr.Row():
        crop_display_a = gr.Image(label="Processed Base Face Target (180x180 View)")
        crop_display_b = gr.Image(label="Processed Scanner Face Target (180x180 View)")
        
    verify_button.click(
        fn=verify_identity,
        inputs=[base_input, scan_input],
        outputs=[output_verdict, crop_display_a, crop_display_b]
    )

if __name__ == '__main__':
    demo.launch()
import cv2
import torch
import numpy as np
from model import MobileViTSeg


DEVICE = "cuda" if torch.cuda.is_available() else "cpu"
print("Using:", DEVICE)

model = MobileViTSeg().to(DEVICE)
ckpt = torch.load("best_model.pth", map_location=DEVICE)
model.load_state_dict(ckpt["model"])
model.eval()

mean = np.array([0.485, 0.456, 0.406], dtype=np.float32)
std  = np.array([0.229, 0.224, 0.225], dtype=np.float32)

img_path = "moon1.png"   
img_bgr = cv2.imread(img_path)
assert img_bgr is not None, "Image not found"

img_rgb = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2RGB)
img_resized = cv2.resize(img_rgb, (512, 512))


x = img_resized.astype(np.float32) / 255.0
x = (x - mean) / std
x = torch.from_numpy(x).permute(2, 0, 1).unsqueeze(0).to(DEVICE)



with torch.no_grad():
    logits = model(x)[0]              
    prob = torch.sigmoid(logits)[0,0] 

mask = (prob.cpu().numpy() > 0.4).astype(np.uint8)

mask_color = np.zeros_like(img_resized)
mask_color[mask > 0] = [255, 0, 0]   

overlay = cv2.addWeighted(img_resized, 0.5, mask_color, 0.5, 0)
overlay_bgr = cv2.cvtColor(overlay, cv2.COLOR_RGB2BGR)


cv2.imshow("Original", img_bgr)
cv2.imshow("Crater Detection", overlay_bgr)
cv2.imshow("Binary Mask", mask * 255)

cv2.waitKey(0)
cv2.destroyAllWindows()

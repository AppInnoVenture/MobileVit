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

cap = cv2.VideoCapture(0)  

while True:
    ret, frame = cap.read()
    if not ret:
        break

    img_rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
    img_resized = cv2.resize(img_rgb, (512, 512))

    x = img_resized.astype(np.float32) / 255.0
    x = (x - mean) / std
    x = torch.from_numpy(x).permute(2,0,1).unsqueeze(0).to(DEVICE)

    with torch.no_grad():
        logits = model(x)[0]
        pred = torch.sigmoid(logits)[0,0].cpu().numpy()

    mask = (pred > 0.6).astype(np.uint8)

    mask_colored = np.zeros_like(img_resized)
    mask_colored[mask > 0] = [255, 0, 0]  

    overlay = cv2.addWeighted(img_resized, 0.7, mask_colored, 0.5, 0)
    overlay_bgr = cv2.cvtColor(overlay, cv2.COLOR_RGB2BGR)

    cv2.imshow("Crater Rim Live Filter", overlay_bgr)

    if cv2.waitKey(1) & 0xFF == 27:
        break

cap.release()
cv2.destroyAllWindows()

import cv2

for i in [0,1]:
    cap = cv2.VideoCapture(i, cv2.CAP_DSHOW)
    ret, frame = cap.read()

    if ret:
        cv2.imshow(f"Camera {i}", frame)
    cap.release()

cv2.waitKey(0)
cv2.destroyAllWindows()



import os
import cv2

input_dir = "dataset/masks"        # your old circle masks
output_dir = "dataset/rim_masks"   # new rim masks

os.makedirs(output_dir, exist_ok=True)

for name in os.listdir(input_dir):
    mask = cv2.imread(os.path.join(input_dir, name), 0)

    # Clean threshold
    mask = (mask > 127).astype("uint8") * 255

    # Extract only boundary (rim)
    edges = cv2.Canny(mask, 80, 160)

    # Thicken rim slightly (optional but good)
    kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (3,3))
    edges = cv2.dilate(edges, kernel, iterations=1)

    cv2.imwrite(os.path.join(output_dir, name), edges)

print("Rim masks created successfully")

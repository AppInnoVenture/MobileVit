import torch
import torch.nn as nn
from torch.utils.mobile_optimizer import optimize_for_mobile

# 1. Import your friend's code
# Make sure your friend's file is named 'model.py' and lies in this folder
try:
    from model import MobileViTSeg
except ImportError:
    print("Error: Could not find 'model.py'. Please name your friend's code file 'model.py'")
    exit()

# --- HELPER CLASS ---
# Your friend's model returns TWO things: (Segmentation, Edges).
# We only want the Segmentation for the App. This wrapper fixes that.
class MobileWrapper(nn.Module):
    def __init__(self, original_model):
        super().__init__()
        self.model = original_model

    def forward(self, x):
        # We call the model, get the tuple, and return ONLY the first part [0]
        output_tuple = self.model(x)
        return output_tuple[0]

def convert():
    print("1. Loading Model...")
    # Initialize the model structure
    base_model = MobileViTSeg()

    # Load the weights (The .pt file)
    # TODO: Make sure the filename matches exactly what you have!
    checkpoint_path = "my_checkpoint.pt" 
    
    try:
        # We use 'strict=False' because sometimes the saved keys have prefixes like "module."
        base_model.load_state_dict(torch.load(checkpoint_path, map_location='cpu'), strict=False)
    except Exception as e:
        print(f"Error loading weights: {e}")
        return

    base_model.eval()

    # Wrap the model to clean up the output for Android
    final_model = MobileWrapper(base_model)
    final_model.eval()

    # 2. Create Dummy Input
    # Based on the code, 512x512 is the target resolution
    example_input = torch.rand(1, 3, 512, 512)

    print("2. Tracing (Converting to TorchScript)...")
    try:
        traced_script_module = torch.jit.trace(final_model, example_input)
    except Exception as e:
        print("Tracing failed. This often happens if 'timm' isn't installed or internet is down (it needs to download the encoder config).")
        print(e)
        return

    # 3. Optimize for Mobile
    print("3. Optimizing for Mobile...")
    optimized_model = optimize_for_mobile(traced_script_module)

    # 4. Save
    save_name = "mobilevit_seg.ptl"
    optimized_model._save_for_lite_interpreter(save_name)
    print(f"Success! Saved {save_name} (Size: {len(save_name)/1024:.2f} KB approx)")
    print("Copy this file to your Android 'assets' folder.")

if __name__ == "__main__":
    convert()
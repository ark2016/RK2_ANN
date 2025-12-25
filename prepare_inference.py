import os
import sys

def check_dependencies():
    try:
        import torch
        import torchvision
        import pandas
        from PIL import Image
        print("[OK] All dependencies installed")
        return True
    except ImportError as e:
        print(f"[ERROR] Missing dependency: {e}")
        print("\nInstall with: pip install torch torchvision pandas pillow")
        return False


def check_model_file():
    if not os.path.exists('model.pth'):
        print("[ERROR] model.pth not found!")
        print("  Make sure you have the trained model file.")
        return False
    print("[OK] model.pth found")
    return True


def extract_and_merge():
    print("\nExtracting and merging LoRA weights...")
    try:
        from extract_weights import extract_weights
        extract_weights('model.pth', 'bioclip_merged.pth')
        print("[OK] Weights extracted and merged successfully")
        return True
    except Exception as e:
        print(f"[ERROR] Error during extraction: {e}")
        return False

def test_loading():
    print("\nTesting model loading...")
    try:
        from bioclip_torch import create_bioclip_classifier
        import torch
        model = create_bioclip_classifier('bioclip_merged.pth')
        total_params = sum(p.numel() for p in model.parameters())
        print(f"[OK] Model loaded successfully")
        print(f"  Total parameters: {total_params:,}")
        x = torch.randn(1, 3, 224, 224)
        with torch.no_grad():
            y = model(x)
        print(f"[OK] Forward pass successful: {y.shape}")
        return True
    except Exception as e:
        print(f"[ERROR] Error loading model: {e}")
        import traceback
        traceback.print_exc()
        return False

def main():
    """Main preparation workflow."""
    print("=" * 60)
    print("BioCLIP Pure PyTorch Inference - Preparation")
    print("=" * 60)
    print("\n[Step 1/4] Checking dependencies...")
    if not check_dependencies():
        sys.exit(1)
    print("\n[Step 2/4] Checking model.pth...")
    if not check_model_file():
        sys.exit(1)
    print("\n[Step 3/4] Extracting and merging weights...")
    if not extract_and_merge():
        sys.exit(1)
    print("\n[Step 4/4] Testing model loading...")
    if not test_loading():
        sys.exit(1)
    print("\n" + "=" * 60)
    print("[SUCCESS] Preparation complete!")
    print("=" * 60)
    print("\nYou can now run inference with:")
    print("  python test.py --path /path/to/test/data")
    print("\nFiles created:")
    print("  - bioclip_merged.pth (merged weights)")

if __name__ == "__main__":
    main()
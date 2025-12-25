import os
import argparse
import glob
import torch
from PIL import Image
import pandas as pd
import torchvision.transforms as T
from bioclip_torch import create_bioclip_classifier

NUM_CLASSES = 50
IMAGE_SIZE = 224
DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")

def get_test_transform():
    """
    BioCLIP preprocessing (CLIP-style).
    Uses bicubic interpolation and center crop like original CLIP.
    """
    normalize = T.Normalize(
        mean=(0.48145466, 0.4578275, 0.40821073),
        std=(0.26862954, 0.26130258, 0.27577711)
    )
    transform = T.Compose([
        T.Resize(IMAGE_SIZE, interpolation=T.InterpolationMode.BICUBIC),
        T.CenterCrop(IMAGE_SIZE),
        T.ToTensor(),
        normalize,
    ])
    return transform

def load_model(checkpoint_path, device):
    print(f"Loading model from {checkpoint_path}...")
    model = create_bioclip_classifier(checkpoint_path)
    model = model.to(device)
    model.eval()
    print("Model loaded successfully")
    return model


def predict_batch(model, image_paths, transform, device, batch_size=256):
    predictions = []

    for i in range(0, len(image_paths), batch_size):
        batch_paths = image_paths[i:i+batch_size]
        images = []

        for path in batch_paths:
            try:
                image = Image.open(path).convert("RGB")
                image_tensor = transform(image)
                images.append(image_tensor)
            except Exception as e:
                print(f"Error loading {path}: {e}")
                images.append(torch.zeros(3, IMAGE_SIZE, IMAGE_SIZE))

        batch_tensor = torch.stack(images).to(device)
        with torch.no_grad():
            outputs = model(batch_tensor)
            _, preds = torch.max(outputs, 1)
            predictions.extend(preds.cpu().numpy().tolist())
        print(f"Processed {min(i+batch_size, len(image_paths))}/{len(image_paths)} images")

    return predictions

def main(data_path, checkpoint_path='bioclip_merged.pth', output_path='label_test.csv'):
    print(f"Using device: {DEVICE}")
    test_dir = os.path.join(data_path, "test")
    if os.path.exists(test_dir) and os.path.isdir(test_dir):
        image_pattern = os.path.join(test_dir, "*.jpg")
    else:
        image_pattern = os.path.join(data_path, "*.jpg")
    image_paths = sorted(glob.glob(image_pattern))
    if not image_paths:
        print(f"No images found in {image_pattern}")
        return
    print(f"Found {len(image_paths)} images")
    model = load_model(checkpoint_path, DEVICE)
    transform = get_test_transform()
    print("Running inference...")
    predictions = predict_batch(model, image_paths, transform, DEVICE)
    filenames = [os.path.basename(p) for p in image_paths]
    results_df = pd.DataFrame({
        "filenames": filenames,
        "label": predictions
    })
    results_df.to_csv(output_path, index=False)
    print(f"\nResults saved to {output_path}")
    print(f"Total predictions: {len(results_df)}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(
        description="Pure PyTorch BioCLIP inference (no open_clip/peft/HF)"
    )
    parser.add_argument(
        "--path",
        type=str,
        required=True,
        help="Path to data directory (test images in path/test/*.jpg or path/*.jpg)"
    )
    parser.add_argument(
        "--checkpoint",
        type=str,
        default="bioclip_merged.pth",
        help="Path to merged weights checkpoint (default: bioclip_merged.pth)"
    )
    parser.add_argument(
        "--output",
        type=str,
        default="label_test.csv",
        help="Output CSV file path (default: label_test.csv)"
    )
    args = parser.parse_args()
    main(
        data_path=args.path,
        checkpoint_path=args.checkpoint,
        output_path=args.output
    )

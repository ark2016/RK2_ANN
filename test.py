import os
import argparse
import glob
import torch
import torch.nn as nn
from PIL import Image
import pandas as pd
import torchvision.transforms as T
import open_clip
from peft import LoraConfig, get_peft_model

NUM_CLASSES = 50
IMAGE_SIZE = 224
MODEL_PATH = "model.pth"
DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")

class BioCLIPClassifier(nn.Module):
    """
    BioCLIP visual encoder with LoRA adaptation and classification head.
    """
    def __init__(self, num_classes=50, lora_rank=32, lora_alpha=64, lora_dropout=0.1):
        super().__init__()
        self.model, _, self.preprocess = open_clip.create_model_and_transforms(
            "hf-hub:imageomics/bioclip"
        )
        self.embed_dim = self.model.visual.output_dim
        self._apply_lora(lora_rank, lora_alpha, lora_dropout)
        self.classifier = nn.Sequential(
            nn.LayerNorm(self.embed_dim),
            nn.Dropout(0.3),
            nn.Linear(self.embed_dim, 512),
            nn.GELU(),
            nn.Dropout(0.2),
            nn.Linear(512, num_classes)
        )

    def _apply_lora(self, rank, alpha, dropout):
        target_modules = []
        for name, module in self.model.visual.named_modules():
            if isinstance(module, (nn.Linear, nn.Conv2d, nn.Embedding)):
                target_modules.append(name)
        lora_config = LoraConfig(
            r=rank,
            lora_alpha=alpha,
            lora_dropout=dropout,
            target_modules=target_modules,
            bias="none",
        )
        self.model.visual = get_peft_model(self.model.visual, lora_config)

    def forward(self, x):
        features = self.model.encode_image(x)
        features = features.float()
        features = features / features.norm(dim=-1, keepdim=True)
        logits = self.classifier(features)
        return logits

    def get_preprocess(self):
        return self.preprocess

def get_test_transform():
    normalize = T.Normalize(
        mean=(0.48145466, 0.4578275, 0.40821073),
        std=(0.26862954, 0.26130258, 0.27577711)
    )
    transform = T.Compose([
        T.Resize((IMAGE_SIZE, IMAGE_SIZE)),
        T.ToTensor(),
        normalize,
    ])
    return transform

def load_model(model_path, device):
    checkpoint = torch.load(model_path, map_location=device)
    num_classes = checkpoint.get("num_classes", NUM_CLASSES)
    lora_rank = checkpoint.get("lora_rank", 32)
    lora_alpha = checkpoint.get("lora_alpha", 64)
    lora_dropout = checkpoint.get("lora_dropout", 0.1)
    model = BioCLIPClassifier(
        num_classes=num_classes,
        lora_rank=lora_rank,
        lora_alpha=lora_alpha,
        lora_dropout=lora_dropout
    )
    model.load_state_dict(checkpoint["model_state_dict"])
    model = model.to(device)
    model.eval()

    return model

def predict_image(model, image_path, transform, device):
    image = Image.open(image_path).convert("RGB")
    image_tensor = transform(image).unsqueeze(0).to(device)
    with torch.no_grad():
        outputs = model(image_tensor)
        _, predicted = torch.max(outputs, 1)
    return predicted.item()


def predict_batch(model, image_paths, transform, device, batch_size=256):
    predictions = []

    for i in range(0, len(image_paths), batch_size):
        batch_paths = image_paths[i:i+batch_size]
        images = []

        for path in batch_paths:
            image = Image.open(path).convert("RGB")
            image_tensor = transform(image)
            images.append(image_tensor)

        batch_tensor = torch.stack(images).to(device)
        with torch.no_grad():
            outputs = model(batch_tensor)
            _, preds = torch.max(outputs, 1)
            predictions.extend(preds.cpu().numpy().tolist())

    return predictions

def main(data_path, labels_path="data/labels.csv"):
    print(f"Using device: {DEVICE}")

    # Ищем jpg в указанной папке
    image_pattern = os.path.join(data_path, "*.jpg")
    image_paths = sorted(glob.glob(image_pattern))

    if not image_paths:
        print(f"No images found in {data_path}")
        return

    print(f"Found {len(image_paths)} images")
    print(f"Loading model from {MODEL_PATH}...")
    model = load_model(MODEL_PATH, DEVICE)
    print("Model loaded successfully")

    transform = get_test_transform()
    print("Running inference...")
    predictions = predict_batch(model, image_paths, transform, DEVICE)

    filenames = [os.path.basename(p) for p in image_paths]
    results_df = pd.DataFrame({
        "filenames": filenames,
        "label": predictions
    })

    # Если есть labels.csv, вычислим метрики
    if os.path.exists(labels_path):
        print("\nLoading ground truth labels...")
        labels_df = pd.read_csv(labels_path)

        # Мёржим предсказания с реальными метками
        merged = results_df.merge(labels_df, on="filenames", how="inner")

        if len(merged) > 0:
            true_labels = merged["label_y"].values
            pred_labels = merged["label_x"].values

            from sklearn.metrics import accuracy_score, f1_score, confusion_matrix

            accuracy = accuracy_score(true_labels, pred_labels)
            f1 = f1_score(true_labels, pred_labels, average="macro")

            print(f"\n=== Metrics on {len(merged)} samples ===")
            print(f"Accuracy: {accuracy:.4f}")
            print(f"F1-Score (macro): {f1:.4f}")

            # Показываем confusion matrix в сокращённом виде
            cm = confusion_matrix(true_labels, pred_labels)
            print(f"Classes: {cm.shape[0]}")
        else:
            print("Warning: No matching filenames between predictions and labels")

    output_path = "label_test.csv"
    results_df.to_csv(output_path, index=False)
    print(f"\nResults saved to {output_path}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Test BioCLIP butterfly classifier")
    parser.add_argument(
        "path",
        type=str,
        help="Path to directory with images (*.jpg)"
    )
    parser.add_argument(
        "--labels",
        type=str,
        default="data/labels.csv",
        help="Path to labels.csv for computing metrics (default: data/labels.csv)"
    )
    args = parser.parse_args()
    main(args.path, args.labels)

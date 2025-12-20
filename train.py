import os
import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import Dataset, DataLoader
import torchvision.transforms as T
import pandas as pd
from PIL import Image
from sklearn.model_selection import train_test_split
from sklearn.metrics import f1_score
import open_clip
from peft import LoraConfig, get_peft_model


# LoRA config
BATCH_SIZE = 128
EPOCHS = 30
LEARNING_RATE = 2e-4
LORA_RANK = 32
LORA_ALPHA = 64
LORA_DROPOUT = 0.1
NUM_CLASSES = 50
IMAGE_SIZE = 224
VAL_SPLIT = 0.2
SEED = 42
DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")
DATA_DIR = "data/data"
LABELS_PATH = "data/labels.csv"
MODEL_SAVE_PATH = "model.pth"

class ButterflyDataset(Dataset):
    def __init__(self, dataframe, data_dir, transform=None):
        self.dataframe = dataframe.reset_index(drop=True)
        self.data_dir = data_dir
        self.transform = transform

    def __len__(self):
        return len(self.dataframe)

    def __getitem__(self, idx):
        row = self.dataframe.iloc[idx]
        img_path = os.path.join(self.data_dir, row["filenames"])
        image = Image.open(img_path).convert("RGB")
        label = row["label"]
        if self.transform:
            image = self.transform(image)

        return image, label

class BioCLIPClassifier(nn.Module):
    """
    BioCLIP + LoRA + classification head.
    """
    def __init__(self, num_classes=50, lora_rank=16, lora_alpha=32, lora_dropout=0.1):
        super().__init__()
        self.model, _, self.preprocess = open_clip.create_model_and_transforms(
            "hf-hub:imageomics/bioclip"
        )
        self.embed_dim = self.model.visual.output_dim
        self._apply_lora(lora_rank, lora_alpha, lora_dropout) # Full LoRA
        self.classifier = nn.Sequential(
            nn.LayerNorm(self.embed_dim),
            nn.Dropout(0.3),
            nn.Linear(self.embed_dim, 512),
            nn.GELU(),
            nn.Dropout(0.2),
            nn.Linear(512, num_classes)
        )
        self._freeze_base_model()

    def _apply_lora(self, rank, alpha, dropout):
        target_modules = []
        for name, module in self.model.visual.named_modules():
            if isinstance(module, (nn.Linear, nn.Conv2d, nn.Embedding)):
                target_modules.append(name)
        print(f"Applying LoRA to {len(target_modules)} layers")
        lora_config = LoraConfig(
            r=rank,
            lora_alpha=alpha,
            lora_dropout=dropout,
            target_modules=target_modules,
            bias="none",
        )
        self.model.visual = get_peft_model(self.model.visual, lora_config)

    def _freeze_base_model(self):
        for name, param in self.model.visual.named_parameters():
            if "lora_" not in name:
                param.requires_grad = False
        for param in self.classifier.parameters():
            param.requires_grad = True

    def forward(self, x):
        with torch.amp.autocast(device_type='cuda', enabled=True):
            features = self.model.encode_image(x)
        features = features.float()
        features = features / features.norm(dim=-1, keepdim=True)
        logits = self.classifier(features)
        return logits

    def get_preprocess(self):
        return self.preprocess

def train_epoch(model, dataloader, criterion, optimizer, scaler, device):
    model.train()
    running_loss = 0.0
    all_preds = []
    all_labels = []

    for images, labels in dataloader:
        images = images.to(device)
        labels = labels.to(device)
        optimizer.zero_grad()
        with torch.amp.autocast(device_type='cuda', enabled=True):
            outputs = model(images)
            loss = criterion(outputs, labels)
        scaler.scale(loss).backward()
        scaler.step(optimizer)
        scaler.update()
        running_loss += loss.item() * images.size(0)
        _, preds = torch.max(outputs, 1)
        all_preds.extend(preds.cpu().numpy())
        all_labels.extend(labels.cpu().numpy())

    epoch_loss = running_loss / len(dataloader.dataset)
    epoch_f1 = f1_score(all_labels, all_preds, average="macro")

    return epoch_loss, epoch_f1


def validate(model, dataloader, criterion, device):
    model.eval()
    running_loss = 0.0
    all_preds = []
    all_labels = []
    with torch.no_grad():
        for images, labels in dataloader:
            images = images.to(device)
            labels = labels.to(device)
            outputs = model(images)
            loss = criterion(outputs, labels)
            running_loss += loss.item() * images.size(0)
            _, preds = torch.max(outputs, 1)
            all_preds.extend(preds.cpu().numpy())
            all_labels.extend(labels.cpu().numpy())
    epoch_loss = running_loss / len(dataloader.dataset)
    epoch_f1 = f1_score(all_labels, all_preds, average="macro")

    return epoch_loss, epoch_f1


def get_train_transforms(preprocess):
    normalize = T.Normalize(
        mean=(0.48145466, 0.4578275, 0.40821073),
        std=(0.26862954, 0.26130258, 0.27577711)
    )
    train_transform = T.Compose([
        T.Resize((IMAGE_SIZE, IMAGE_SIZE)),
        T.RandomHorizontalFlip(p=0.5),
        T.RandomRotation(15),
        T.ColorJitter(brightness=0.2, contrast=0.2, saturation=0.2, hue=0.1),
        T.RandomAffine(degrees=0, translate=(0.1, 0.1)),
        T.ToTensor(),
        normalize,
    ])
    val_transform = T.Compose([
        T.Resize((IMAGE_SIZE, IMAGE_SIZE)),
        T.ToTensor(),
        normalize,
    ])

    return train_transform, val_transform

def main():
    print(f"Using device: {DEVICE}")
    print(f"Training BioCLIP with LoRA for {NUM_CLASSES} classes")
    torch.manual_seed(SEED)
    df = pd.read_csv(LABELS_PATH)
    print(f"Total samples: {len(df)}")
    print(f"Classes: {df['label'].nunique()}")
    train_df, val_df = train_test_split(
        df, test_size=VAL_SPLIT, random_state=SEED, stratify=df["label"]
    )
    print(f"Train samples: {len(train_df)}, Val samples: {len(val_df)}")
    print("Loading BioCLIP model...")
    model = BioCLIPClassifier(
        num_classes=NUM_CLASSES,
        lora_rank=LORA_RANK,
        lora_alpha=LORA_ALPHA,
        lora_dropout=LORA_DROPOUT
    )
    model = model.to(DEVICE)
    train_transform, val_transform = get_train_transforms(model.get_preprocess())
    train_dataset = ButterflyDataset(train_df, DATA_DIR, transform=train_transform)
    val_dataset = ButterflyDataset(val_df, DATA_DIR, transform=val_transform)
    train_loader = DataLoader(
        train_dataset, batch_size=BATCH_SIZE, shuffle=True,
        num_workers=8, pin_memory=True, persistent_workers=True
    )
    val_loader = DataLoader(
        val_dataset, batch_size=BATCH_SIZE, shuffle=False,
        num_workers=8, pin_memory=True, persistent_workers=True
    )
    trainable_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
    total_params = sum(p.numel() for p in model.parameters())
    print(f"Trainable parameters: {trainable_params:,} / {total_params:,} ({100*trainable_params/total_params:.2f}%)")
    criterion = nn.CrossEntropyLoss(label_smoothing=0.1)
    optimizer = optim.AdamW(
        filter(lambda p: p.requires_grad, model.parameters()),
        lr=LEARNING_RATE,
        weight_decay=0.01
    )
    scheduler = optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=EPOCHS)
    scaler = torch.amp.GradScaler('cuda')
    best_f1 = 0.0
    print("\nStarting training...")
    for epoch in range(EPOCHS):
        train_loss, train_f1 = train_epoch(
            model, train_loader, criterion, optimizer, scaler, DEVICE
        )
        val_loss, val_f1 = validate(model, val_loader, criterion, DEVICE)
        scheduler.step()
        print(f"Epoch {epoch+1}/{EPOCHS}")
        print(f"  Train Loss: {train_loss:.4f}, Train F1: {train_f1:.4f}")
        print(f"  Val Loss: {val_loss:.4f}, Val F1: {val_f1:.4f}")
        print(f"  LR: {scheduler.get_last_lr()[0]:.6f}")
        if val_f1 > best_f1:
            best_f1 = val_f1
            save_dict = {
                "model_state_dict": model.state_dict(),
                "num_classes": NUM_CLASSES,
                "embed_dim": model.embed_dim,
                "lora_rank": LORA_RANK,
                "lora_alpha": LORA_ALPHA,
                "lora_dropout": LORA_DROPOUT,
            }
            torch.save(save_dict, MODEL_SAVE_PATH)
            print(f"  Saved best model with F1: {best_f1:.4f}")
    print(f"\nTraining complete! Best validation F1: {best_f1:.4f}")
    print(f"Model saved to: {MODEL_SAVE_PATH}")


if __name__ == "__main__":
    main()

"""
Training Pipeline for Pancreatic Cancer Detection Model
- Data loading with augmentation
- Training loop with validation
- Early stopping and LR scheduling
- Model checkpoint saving
"""
import os
import time
import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader
from torchvision import datasets
import config
from model import PancreaticCancerModel, get_transform


def train():
    """Full training pipeline."""
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"🔬 Using device: {device}")

    # ─── Data Loading ─────────────────────────────────────────
    train_dir = os.path.join(config.DATA_DIR, "train")
    val_dir = os.path.join(config.DATA_DIR, "val")

    if not os.path.exists(train_dir):
        print("❌ Training data not found! Run create_demo_data.py first.")
        return

    train_dataset = datasets.ImageFolder(train_dir, transform=get_transform(training=True))
    val_dataset = datasets.ImageFolder(val_dir, transform=get_transform(training=False))

    train_loader = DataLoader(
        train_dataset, batch_size=config.BATCH_SIZE, shuffle=True, num_workers=0
    )
    val_loader = DataLoader(
        val_dataset, batch_size=config.BATCH_SIZE, shuffle=False, num_workers=0
    )

    print(f"📊 Training samples: {len(train_dataset)}")
    print(f"📊 Validation samples: {len(val_dataset)}")
    print(f"📊 Classes: {train_dataset.classes}")

    # ─── Model Setup ──────────────────────────────────────────
    model = PancreaticCancerModel().to(device)
    criterion = nn.CrossEntropyLoss()
    optimizer = optim.Adam(model.parameters(), lr=config.LEARNING_RATE)
    scheduler = optim.lr_scheduler.ReduceLROnPlateau(
        optimizer, mode="min", factor=0.5, patience=3
    )

    # ─── Training Loop ────────────────────────────────────────
    best_val_loss = float("inf")
    patience_counter = 0

    print("\n" + "=" * 60)
    print("🚀 Starting Training")
    print("=" * 60)

    for epoch in range(config.NUM_EPOCHS):
        start_time = time.time()

        # --- Train ---
        model.train()
        train_loss = 0.0
        train_correct = 0
        train_total = 0

        for batch_idx, (images, labels) in enumerate(train_loader):
            images, labels = images.to(device), labels.to(device)

            optimizer.zero_grad()
            outputs = model(images)
            loss = criterion(outputs, labels)
            loss.backward()
            optimizer.step()

            train_loss += loss.item() * images.size(0)
            _, predicted = outputs.max(1)
            train_total += labels.size(0)
            train_correct += predicted.eq(labels).sum().item()

        train_loss /= train_total
        train_acc = 100.0 * train_correct / train_total

        # --- Validate ---
        model.eval()
        val_loss = 0.0
        val_correct = 0
        val_total = 0

        with torch.no_grad():
            for images, labels in val_loader:
                images, labels = images.to(device), labels.to(device)
                outputs = model(images)
                loss = criterion(outputs, labels)

                val_loss += loss.item() * images.size(0)
                _, predicted = outputs.max(1)
                val_total += labels.size(0)
                val_correct += predicted.eq(labels).sum().item()

        val_loss /= val_total
        val_acc = 100.0 * val_correct / val_total
        elapsed = time.time() - start_time

        print(
            f"Epoch [{epoch+1}/{config.NUM_EPOCHS}] "
            f"Train Loss: {train_loss:.4f} Acc: {train_acc:.1f}% | "
            f"Val Loss: {val_loss:.4f} Acc: {val_acc:.1f}% | "
            f"Time: {elapsed:.1f}s"
        )

        scheduler.step(val_loss)

        # --- Checkpoint ---
        if val_loss < best_val_loss:
            best_val_loss = val_loss
            patience_counter = 0
            os.makedirs(config.MODEL_DIR, exist_ok=True)
            torch.save(
                {
                    "epoch": epoch,
                    "model_state_dict": model.state_dict(),
                    "optimizer_state_dict": optimizer.state_dict(),
                    "val_loss": val_loss,
                    "val_acc": val_acc,
                    "class_names": config.CLASS_NAMES,
                },
                config.MODEL_PATH,
            )
            print(f"   ✅ Model saved (val_loss: {val_loss:.4f})")
        else:
            patience_counter += 1
            if patience_counter >= config.EARLY_STOPPING_PATIENCE:
                print(f"\n⏹️  Early stopping at epoch {epoch+1}")
                break

    print("\n" + "=" * 60)
    print(f"🏁 Training complete! Best val_loss: {best_val_loss:.4f}")
    print(f"📁 Model saved to: {config.MODEL_PATH}")
    print("=" * 60)


if __name__ == "__main__":
    train()

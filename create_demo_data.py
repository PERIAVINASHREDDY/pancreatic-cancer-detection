"""
Generate synthetic CT-like images for demo/testing.
Creates a dataset structure compatible with PyTorch ImageFolder.
"""
import os
import numpy as np
from PIL import Image, ImageDraw, ImageFilter
import config


def create_normal_image(size=config.IMAGE_SIZE):
    """Generate a synthetic 'normal' pancreas CT-like image."""
    # Create a base grayscale image with tissue-like texture
    img = np.random.randint(40, 90, (size, size), dtype=np.uint8)

    # Add smooth organ-like elliptical region (pancreas)
    y, x = np.ogrid[-size//2:size//2, -size//2:size//2]
    # Slightly off-center elliptical region
    cx, cy = np.random.randint(-20, 20), np.random.randint(-10, 10)
    a, b = np.random.randint(40, 60), np.random.randint(25, 35)
    mask = ((x - cx)**2 / a**2 + (y - cy)**2 / b**2) <= 1
    img[mask] = np.random.randint(80, 130, mask.sum(), dtype=np.uint8)

    # Convert to PIL and apply smoothing
    pil_img = Image.fromarray(img, mode="L").convert("RGB")
    pil_img = pil_img.filter(ImageFilter.GaussianBlur(radius=2))
    return pil_img


def create_cancer_image(size=config.IMAGE_SIZE):
    """Generate a synthetic 'cancer' pancreas CT-like image with anomaly."""
    # Start with normal-looking base
    img = np.random.randint(40, 90, (size, size), dtype=np.uint8)

    # Add organ region
    y, x = np.ogrid[-size//2:size//2, -size//2:size//2]
    cx, cy = np.random.randint(-20, 20), np.random.randint(-10, 10)
    a, b = np.random.randint(40, 60), np.random.randint(25, 35)
    mask = ((x - cx)**2 / a**2 + (y - cy)**2 / b**2) <= 1
    img[mask] = np.random.randint(80, 130, mask.sum(), dtype=np.uint8)

    pil_img = Image.fromarray(img, mode="L").convert("RGB")

    # Add tumor-like bright/irregular spot
    draw = ImageDraw.Draw(pil_img)
    tumor_x = size // 2 + np.random.randint(-30, 30)
    tumor_y = size // 2 + np.random.randint(-20, 20)
    tumor_r = np.random.randint(8, 20)

    # Bright irregular mass
    for _ in range(np.random.randint(3, 7)):
        dx = np.random.randint(-5, 5)
        dy = np.random.randint(-5, 5)
        r = np.random.randint(4, tumor_r)
        color = tuple(np.random.randint(160, 240, 3).tolist())
        draw.ellipse(
            [tumor_x + dx - r, tumor_y + dy - r,
             tumor_x + dx + r, tumor_y + dy + r],
            fill=color,
        )

    # Add some irregular edges
    pil_img = pil_img.filter(ImageFilter.GaussianBlur(radius=1.5))
    return pil_img


def generate_dataset(
    num_train_normal=120,
    num_train_cancer=120,
    num_val_normal=30,
    num_val_cancer=30,
):
    """Generate full train/val dataset."""
    splits = {
        "train": {"normal": num_train_normal, "cancer": num_train_cancer},
        "val": {"normal": num_val_normal, "cancer": num_val_cancer},
    }

    for split, classes in splits.items():
        for class_name, count in classes.items():
            dir_path = os.path.join(config.DATA_DIR, split, class_name)
            os.makedirs(dir_path, exist_ok=True)

            create_fn = create_normal_image if class_name == "normal" else create_cancer_image

            print(f"  Generating {count} {class_name} images for {split}...")
            for i in range(count):
                img = create_fn()
                img.save(os.path.join(dir_path, f"{class_name}_{i:04d}.png"))

    print(f"\n✅ Dataset created at: {config.DATA_DIR}")
    print(f"   Train: {num_train_normal} normal + {num_train_cancer} cancer")
    print(f"   Val: {num_val_normal} normal + {num_val_cancer} cancer")


if __name__ == "__main__":
    print("🔬 Generating synthetic pancreatic CT dataset...")
    generate_dataset()

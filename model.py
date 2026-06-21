"""
Pancreatic Cancer Detection Model
- EfficientNetB0 backbone with custom classifier
- Grad-CAM for visual explanations
"""
import os
import torch
import torch.nn as nn
import torch.nn.functional as F
import numpy as np
import cv2
from torchvision import models
from PIL import Image
from torchvision import transforms
import config


class PancreaticCancerModel(nn.Module):
    """EfficientNetB0-based binary classifier for pancreatic cancer detection."""

    def __init__(self, num_classes=config.NUM_CLASSES):
        super().__init__()
        self.backbone = models.efficientnet_b0(weights=models.EfficientNet_B0_Weights.DEFAULT)

        # Replace classifier head
        in_features = self.backbone.classifier[1].in_features
        self.backbone.classifier = nn.Sequential(
            nn.Dropout(p=0.3),
            nn.Linear(in_features, 256),
            nn.ReLU(),
            nn.Dropout(p=0.2),
            nn.Linear(256, num_classes),
        )

        # Hook storage for Grad-CAM
        self.gradients = None
        self.activations = None
        self._register_hooks()

    def _register_hooks(self):
        """Register forward/backward hooks on the last conv layer."""
        target_layer = self.backbone.features[-1]

        def forward_hook(module, input, output):
            self.activations = output.detach()

        def backward_hook(module, grad_input, grad_output):
            self.gradients = grad_output[0].detach()

        target_layer.register_forward_hook(forward_hook)
        target_layer.register_full_backward_hook(backward_hook)

    def forward(self, x):
        return self.backbone(x)


class GradCAM:
    """Grad-CAM visualization for the pancreatic cancer model."""

    def __init__(self, model):
        self.model = model
        self.model.eval()

    def generate(self, input_tensor, target_class=None):
        """
        Generate Grad-CAM heatmap for input image tensor.

        Args:
            input_tensor: Preprocessed image tensor [1, 3, H, W]
            target_class: Class index to visualize (default: predicted class)

        Returns:
            heatmap: numpy array [H, W] with values in [0, 1]
        """
        input_tensor.requires_grad_(True)
        output = self.model(input_tensor)

        if target_class is None:
            target_class = output.argmax(dim=1).item()

        self.model.zero_grad()
        output[0, target_class].backward()

        gradients = self.model.gradients  # [1, C, H, W]
        activations = self.model.activations  # [1, C, H, W]

        weights = gradients.mean(dim=[2, 3], keepdim=True)  # GAP
        cam = (weights * activations).sum(dim=1, keepdim=True)
        cam = F.relu(cam)

        # Normalize
        cam = cam.squeeze().cpu().numpy()
        cam = (cam - cam.min()) / (cam.max() - cam.min() + 1e-8)
        return cam

    def overlay(self, image_path, heatmap, output_path, alpha=0.5):
        """
        Overlay heatmap on original image and save.

        Args:
            image_path: Path to original image
            heatmap: numpy [H, W] from generate()
            output_path: Path to save the overlay
            alpha: Transparency for the heatmap overlay
        """
        img = cv2.imread(image_path)
        if img is None:
            img = np.array(Image.open(image_path).convert("RGB"))
            img = cv2.cvtColor(img, cv2.COLOR_RGB2BGR)

        h, w = img.shape[:2]
        heatmap_resized = cv2.resize(heatmap, (w, h))
        heatmap_color = cv2.applyColorMap(
            np.uint8(255 * heatmap_resized), cv2.COLORMAP_JET
        )

        overlay = cv2.addWeighted(img, 1 - alpha, heatmap_color, alpha, 0)
        cv2.imwrite(output_path, overlay)
        return output_path


def get_transform(training=False):
    """Get image transforms for training or inference."""
    if training:
        return transforms.Compose([
            transforms.Resize((config.IMAGE_SIZE, config.IMAGE_SIZE)),
            transforms.RandomHorizontalFlip(),
            transforms.RandomVerticalFlip(),
            transforms.RandomRotation(15),
            transforms.ColorJitter(brightness=0.2, contrast=0.2, saturation=0.1),
            transforms.ToTensor(),
            transforms.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225]),
        ])
    else:
        return transforms.Compose([
            transforms.Resize((config.IMAGE_SIZE, config.IMAGE_SIZE)),
            transforms.ToTensor(),
            transforms.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225]),
        ])


def load_model(model_path=config.MODEL_PATH, device=None):
    """Load a trained model from disk."""
    if device is None:
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    model = PancreaticCancerModel()
    if os.path.exists(model_path):
        checkpoint = torch.load(model_path, map_location=device, weights_only=False)
        model.load_state_dict(checkpoint["model_state_dict"])
    model.to(device)
    model.eval()
    return model


def predict(model, image_path, device=None):
    """
    Run inference on a single image.

    Returns:
        dict with keys: class_name, class_idx, confidence, probabilities
    """
    if device is None:
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    transform = get_transform(training=False)
    image = Image.open(image_path).convert("RGB")
    input_tensor = transform(image).unsqueeze(0).to(device)

    with torch.no_grad():
        output = model(input_tensor)
        probabilities = F.softmax(output, dim=1).cpu().numpy()[0]

    class_idx = int(np.argmax(probabilities))
    confidence = float(probabilities[class_idx])

    return {
        "class_name": config.CLASS_NAMES[class_idx],
        "class_idx": class_idx,
        "confidence": confidence,
        "probabilities": {
            name: float(prob)
            for name, prob in zip(config.CLASS_NAMES, probabilities)
        },
    }


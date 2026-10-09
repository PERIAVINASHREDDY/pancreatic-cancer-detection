# Pancreatic Cancer Image Classification (Flask + PyTorch)

A student/research prototype for binary image classification (`Cancer` / `Normal`) using an EfficientNet-B0 model, a Flask web interface, and Grad-CAM heatmap visualizations.

> **Medical disclaimer:** This project is for educational and research purposes only. It is **not** a medical device and must not be used to diagnose, screen, rule out, or make treatment decisions about pancreatic cancer. Predictions and confidence scores are not clinically validated. Grad-CAM highlights image regions that influenced the model; it does not locate or segment a tumour and does not prove that a highlighted region is cancerous. Always consult qualified medical professionals.

## Features

- Upload an image through a browser-based Flask interface.
- Classify an image as `Cancer` or `Normal`.
- Display the model's confidence/probabilities.
- Generate a Grad-CAM heatmap overlay for a rough visual explanation.
- Keep a short prediction history in the browser session.
- Train the classifier using images arranged in PyTorch `ImageFolder` folders.

## Technology stack

- Python
- PyTorch and TorchVision
- EfficientNet-B0 (ImageNet-pretrained backbone; training requires an internet connection the first time the weights are downloaded, unless cached)
- Flask
- Pillow, NumPy, OpenCV

## Project structure

```text
cancer/
├── app.py                     # Flask web application
├── train.py                   # Model training script
├── model.py                   # EfficientNet model, prediction, and Grad-CAM
├── config.py                  # Paths and training/server settings
├── requirements.txt            # Python dependencies
├── create_demo_data.py        # Generates SYNTHETIC images for UI/code testing only
├── models/
│   └── pancreatic_cancer_model.pth  # Included checkpoint, if present in your copy
├── data/
│   ├── train/
│   │   ├── cancer/
│   │   └── normal/
│   └── val/
│       ├── cancer/
│       └── normal/
├── templates/                 # HTML pages
└── static/                    # CSS, JavaScript, uploads, and Grad-CAM outputs
```

The supplied archive contains image files under `data/` and a model checkpoint under `models/`. The presence of a checkpoint does **not** establish that it was trained on a clinically suitable dataset or that its predictions are reliable. Check the dataset's source, labels, and usage licence before publishing or reusing it.

## Requirements

- Windows, macOS, or Linux
- Python **3.10 or 3.11** recommended
- Internet access for installing packages and (on the first training run) downloading TorchVision's pretrained EfficientNet weights
- A few GB of free disk space for the environment, dataset, and model

CPU training is supported but may be slow. A compatible NVIDIA GPU can accelerate training; GPU setup depends on your operating system and CUDA version.

## 1. Download and extract the project

Download the repository as a ZIP from GitHub and extract it. Open the extracted **`cancer` project folder** in VS Code. The folder you open should contain `app.py`, `train.py`, `model.py`, `config.py`, and `requirements.txt` directly.

Open VS Code's terminal (**Terminal → New Terminal**) and change into that folder. Example for Windows PowerShell (replace the path with your own):

```powershell
cd "$HOME\Downloads\cancer"
dir
```

If the files are inside an extra nested folder, `cd` into the folder that directly contains `app.py`.

## 2. Create and activate a virtual environment

### Windows PowerShell

```powershell
py -3.11 -m venv .venv
.\.venv\Scripts\Activate.ps1
```

If PowerShell blocks activation, run this in the **same terminal** and try activation again:

```powershell
Set-ExecutionPolicy -Scope Process -ExecutionPolicy Bypass
.\.venv\Scripts\Activate.ps1
```

### Windows Command Prompt (cmd)

```bat
py -3.11 -m venv .venv
.venv\Scripts\activate.bat
```

### macOS / Linux

```bash
python3 -m venv .venv
source .venv/bin/activate
```

When the environment is active, the terminal prompt usually starts with `(.venv)`.

## 3. Install dependencies

Run these commands from the project folder with the virtual environment activated:

```bash
python -m pip install --upgrade pip
python -m pip install -r requirements.txt
```

Check that PyTorch and TorchVision import correctly:

```bash
python -c "import torch, torchvision; print('PyTorch:', torch.__version__); print('TorchVision:', torchvision.__version__); print('CUDA available:', torch.cuda.is_available())"
```

If dependency installation fails, confirm that you are using a supported Python version and check the official PyTorch installation instructions for the correct CPU/GPU build for your system.

## 4. Check the dataset folders

Training and validation images must be organised like this:

```text
data/
├── train/
│   ├── cancer/   # images labelled as cancer
│   └── normal/   # images labelled as normal
└── val/
    ├── cancer/
    └── normal/
```

The folder names are the class labels. PyTorch's `ImageFolder` sorts these names alphabetically, so this project expects `cancer` to map to class index `0` and `normal` to class index `1`.

To print the number of images and confirm the detected labels, run:

```powershell
python -c "from torchvision import datasets; import config, os; tr=datasets.ImageFolder(os.path.join(config.DATA_DIR,'train')); va=datasets.ImageFolder(os.path.join(config.DATA_DIR,'val')); print('Train:', len(tr), tr.class_to_idx); print('Validation:', len(va), va.class_to_idx)"
```

Use correctly labelled images in a format supported by Pillow (for example `.jpg`, `.jpeg`, `.png`, `.bmp`, or `.tif/.tiff`). Keep the validation set separate from the training set. For meaningful evaluation, split data by **patient**, not merely by image, to avoid images from the same patient leaking across splits.

**Dataset quality warning:** Do not use the synthetic images generated by `create_demo_data.py` to claim cancer-detection accuracy. They are artificial illustrations for testing the code/UI, not real medical scans. Do not run that script on top of the supplied dataset unless you intentionally want to add synthetic images to it. Verify the origin and labels of all supplied data before training or publishing results.

## 5. Train or retrain the model (optional)

A checkpoint file is included in the supplied project archive. If `models/pancreatic_cancer_model.pth` exists and you only want to try the web interface, you can skip to Step 6. To train a new checkpoint using the current folders, run:

```powershell
python train.py
```

The same command works in macOS/Linux terminals. The script reads settings from `config.py`, trains EfficientNet-B0, prints training and validation loss/accuracy per epoch, uses early stopping, and saves the best validation-loss checkpoint to:

```text
models/pancreatic_cancer_model.pth
```

Default settings in `config.py` include image size `224`, batch size `16`, learning rate `0.0001`, up to `20` epochs, and early-stopping patience `5`. You can change these settings in `config.py`.

Training uses the folders exactly as provided; it does not automatically verify the medical validity of labels, remove duplicates, split by patient, or create an independent test set. Validation accuracy alone is not proof of clinical performance.

## 6. Start the web application

From the same project folder, with the virtual environment activated, run:

```powershell
python app.py
```

Open this address in your browser:

```text
http://127.0.0.1:5000
```

Keep the terminal open while using the site. To stop the server, press **Ctrl+C** in the terminal.

> **Important:** Do not trust predictions from an untrained model. If the checkpoint file is missing, this app's current code falls back to an untrained model so the interface can still start; those predictions are meaningless. Train a model first or restore a suitable checkpoint before testing predictions.

The development server is configured with debug mode enabled. It is intended for local development only; do not expose it directly to the public internet or deploy it as-is.

## 7. Try an image

1. Open the local web page.
2. Upload a supported image file.
3. Review the predicted class and displayed confidence.
4. Review the Grad-CAM overlay only as a visualisation of model attention—not as a tumour boundary or medical explanation.

The upload limit is 16 MB. Although the current configuration lists `.dcm` as an allowed extension, the prediction pipeline opens images with Pillow and does not implement DICOM decoding. Use standard image files unless you add and test a proper DICOM preprocessing pipeline.

## Troubleshooting

### `python` or `py` is not recognised
Install Python 3.10/3.11 and ensure Python is added to PATH. Close and reopen VS Code after installation. On Windows, try `py` in place of `python` where appropriate.

### `No module named ...`
Activate `.venv` and run:

```bash
python -m pip install -r requirements.txt
```

### `No trained model found` / unexpected predictions
Check whether `models/pancreatic_cancer_model.pth` exists. If it does not, run `python train.py` with a verified dataset. The app's untrained fallback is for interface demonstration only.

### Pretrained weights cannot download
The first model initialisation may need internet access to download EfficientNet-B0 ImageNet weights. Check your connection and try again. Once cached, the weights may be reused locally.

### Port 5000 is already in use
Close the other process using port 5000 or change `FLASK_PORT` in `config.py`, then restart the app.

### Upload or prediction error
Check the terminal where `python app.py` is running. It prints the underlying error. Use a valid, readable image file smaller than 16 MB.

## Evaluation recommendations

Before reporting any performance numbers, evaluate on a genuinely independent, patient-separated test set that was not used for training or model selection. Report a confusion matrix, sensitivity/recall, specificity, precision, F1 score, and confidence intervals where appropriate. Check for class imbalance, duplicates, source/site differences, and data leakage. Do not present demo results as clinical evidence.

## Configuration

Edit `config.py` to change the dataset path, image size, batch size, learning rate, number of epochs, early-stopping patience, Flask port, and upload limit.

## Licence and data attribution

Add a licence for your source code and document the dataset name, original source URL, licence/terms, and any required citation before making this repository public. Do not publish medical images unless you have the right to redistribute them and have checked for identifiable patient information.

## Acknowledgements

- PyTorch and TorchVision for model training and pretrained model utilities.
- Flask for the web application framework.
- Grad-CAM as a technique for visualising influential image regions.

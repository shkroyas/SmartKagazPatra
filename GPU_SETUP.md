# Windows GPU Setup (NVIDIA CUDA)

This project uses PyTorch. To enable GPU acceleration on Windows with NVIDIA GPUs, install CUDA-enabled PyTorch wheels.

## 1) Verify NVIDIA driver

Open PowerShell and run:

```powershell
nvidia-smi
```

You should see your GPU and a driver version (e.g., 577.09). A CUDA runtime version (e.g., 12.9) indicates your driver supports CUDA.

## 2) Create/activate a virtual environment

```powershell
python -m venv venv
./venv/Scripts/Activate.ps1
python -m pip install --upgrade pip
```

## 3) Install base Python dependencies

Install everything except the CUDA-specific PyTorch wheels first:

```powershell
pip install -r requirements.txt
```

Note: This may install a CPU-only PyTorch build. We'll override it next with CUDA wheels.

## 4) Install CUDA-enabled PyTorch wheels

Use the official PyTorch CUDA 12.1 wheels (compatible with modern NVIDIA drivers):

```powershell
pip install --index-url https://download.pytorch.org/whl/cu121 torch torchvision torchaudio --upgrade --force-reinstall
```

These wheels bundle CUDA and cuDNN — you do NOT need the CUDA Toolkit.

## 5) Verify GPU is available in PyTorch

```powershell
python - << 'PY'
import torch
print('CUDA available:', torch.cuda.is_available())
if torch.cuda.is_available():
    print('GPU count:', torch.cuda.device_count())
    print('torch.version.cuda:', torch.version.cuda)
    print('cuDNN available:', torch.backends.cudnn.is_available())
PY
```

You should see `CUDA available: True`. If not:
- Ensure the NVIDIA driver is installed and up to date
- Reinstall the CUDA wheels as shown above
- Avoid mixing CPU-only PyTorch builds

## 6) Validate project setup

Run the included validator:

```powershell
python validate_setup.py
```

It will confirm GPU availability and other prerequisites. If it reports CPU-only, repeat Step 4.

## Notes
- If you already installed CPU-only `torch`, the `--force-reinstall` in Step 4 replaces it with a CUDA build.
- RTX 40xx series GPUs are supported by these wheels.
- For reproducibility, consider pinning matching versions, e.g., `torch==2.3.1` + `torchvision==0.18.1` (still install via the `cu121` index URL).

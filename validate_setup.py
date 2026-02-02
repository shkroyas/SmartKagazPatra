import os
import sys
import json
from pathlib import Path

def check_structure():
    """Check directory structure"""
    required_dirs = [
        'dataset/train/Images',
        'dataset/train/Annotations',
        'dataset/val/Images',
        'dataset/val/Annotations',
        'dataset/test/Images',
        'dataset/test/Annotations',
        'models',
        'training',
        'evaluation',
        'utils',
        'configs',
        'checkpoints'
    ]
    
    print("Checking directory structure...")
    missing = 0
    for d in required_dirs:
        if Path(d).exists():
            print(f"  ✅ {d}")
        else:
            print(f"  ❌ {d} - MISSING (creating...)")
            Path(d).mkdir(parents=True, exist_ok=True)
            missing += 1
    
    if missing == 0:
        print("  All directories exist!")
    return missing

def check_imports():
    """Check critical imports"""
    print("\nChecking imports...")
    
    imports_to_check = [
        ('torch', 'PyTorch'),
        ('torchvision', 'Torchvision'),
        ('numpy', 'NumPy'),
        ('cv2', 'OpenCV'),
        ('PIL', 'Pillow'),
        ('albumentations', 'Albumentations'),
        ('sklearn', 'Scikit-learn'),
        ('editdistance', 'EditDistance'),
        ('yaml', 'PyYAML'),
    ]
    
    missing = []
    for module, name in imports_to_check:
        try:
            __import__(module)
            print(f"  ✅ {name}")
        except ImportError as e:
            print(f"  ❌ {name} - MISSING")
            missing.append(name)
    
    if missing:
        print(f"\n⚠️  Missing packages: {', '.join(missing)}")
        print("Install with: pip install -r requirements.txt")
    
    return len(missing)

def check_gpu_cuda():
    """Check NVIDIA GPU, CUDA, and PyTorch CUDA support"""
    print("\nChecking GPU & CUDA...")

    # Try to query NVIDIA GPU via nvidia-smi (optional)
    try:
        import subprocess
        smi = subprocess.run([
            'nvidia-smi', '--query-gpu=name,driver_version', '--format=csv,noheader'
        ], capture_output=True, text=True, timeout=5)
        if smi.returncode == 0 and smi.stdout.strip():
            lines = [l.strip() for l in smi.stdout.strip().split('\n') if l.strip()]
            for idx, line in enumerate(lines):
                parts = [p.strip() for p in line.split(',')]
                if len(parts) >= 2:
                    print(f"  ✅ GPU {idx}: {parts[0]} (Driver {parts[1]})")
        else:
            print("  ℹ️  'nvidia-smi' not available or returned no data.")
    except Exception:
        print("  ℹ️  Skipping 'nvidia-smi' check.")

    # Check PyTorch CUDA availability
    try:
        import torch
        cuda_available = torch.cuda.is_available()
        cuda_version = getattr(torch.version, 'cuda', None)
        cudnn_available = torch.backends.cudnn.is_available()

        if cuda_available:
            gpu_count = torch.cuda.device_count()
            print(f"  ✅ PyTorch CUDA: AVAILABLE ({gpu_count} GPU{'s' if gpu_count>1 else ''})")
            for i in range(gpu_count):
                try:
                    name = torch.cuda.get_device_name(i)
                    props = torch.cuda.get_device_properties(i)
                    mem_gb = props.total_memory / 1e9
                    print(f"     • GPU {i}: {name} ({mem_gb:.1f} GB)")
                except Exception:
                    pass

            print(f"     • torch.version.cuda: {cuda_version or 'None'}")
            print(f"     • cuDNN available: {'Yes' if cudnn_available else 'No'}")
        else:
            print("  ❌ PyTorch CUDA: NOT AVAILABLE (running CPU-only)")
            if cuda_version is None:
                print("     • Your current PyTorch build is CPU-only.")
                print("     • To enable GPU on Windows with RTX GPUs, install CUDA-enabled wheels.")
                print("\n     Recommended installation (CUDA 12.1 wheels):")
                print("       pip install --upgrade pip")
                print("       pip install --index-url https://download.pytorch.org/whl/cu121 torch torchvision torchaudio")
                print("\n     Notes:")
                print("       - These wheels bundle CUDA/cuDNN; CUDA Toolkit is not required.")
                print("       - Ensure NVIDIA drivers are installed (which 'nvidia-smi' confirms).")
            else:
                print(f"     • torch.version.cuda reported: {cuda_version}, but CUDA is unavailable.")
                print("       Check that the correct CUDA wheels are installed (not CPU-only).")
    except ImportError:
        print("  ❌ PyTorch not installed. Install dependencies first: 'pip install -r requirements.txt'")
        print("     For GPU support, use the CUDA wheels after installing base deps:")
        print("       pip install --index-url https://download.pytorch.org/whl/cu121 torch torchvision torchaudio")

def check_vocab():
    """Check vocabulary"""
    print("\nChecking vocabulary...")
    # The project uses a root-level vocab.json by default
    # and train.py also expects --vocab_path default to 'vocab.json'
    vocab_path = Path('vocab.json')
    
    if not vocab_path.exists():
        print(f"  ❌ Vocabulary not found at {vocab_path}")
        print("  → Run: python datasets/build_vocabulary.py")
        return False
    
    try:
        with open(vocab_path, 'r', encoding='utf-8') as f:
            vocab = json.load(f)
        
        char_to_idx = vocab.get('char_to_idx', {})
        idx_to_char = vocab.get('idx_to_char', {})
        
        if not char_to_idx or not idx_to_char:
            print(f"  ⚠️  Vocabulary is empty!")
            print("  → Run: python datasets/build_vocabulary.py")
            return False
        
        print(f"  ✅ Vocabulary loaded ({len(char_to_idx)} chars)")
        return True
        
    except json.JSONDecodeError as e:
        print(f"  ❌ Vocabulary corrupted: {e}")
        print(f"  → File size: {vocab_path.stat().st_size} bytes")
        if vocab_path.stat().st_size == 0:
            print("  → File is empty. Run: python datasets/build_vocabulary.py")
        return False
    except Exception as e:
        print(f"  ❌ Error reading vocabulary: {e}")
        return False

def check_data_files():
    """Check if dataset has images and annotations"""
    print("\nChecking dataset files...")
    
    splits = ['train', 'val', 'test']
    all_ok = True
    
    for split in splits:
        img_dir = Path(f'dataset/{split}/Images')
        ann_dir = Path(f'dataset/{split}/Annotations')
        
        img_count = len(list(img_dir.glob('*.*'))) if img_dir.exists() else 0
        ann_count = len(list(ann_dir.glob('*.txt'))) if ann_dir.exists() else 0
        
        if img_count > 0 and ann_count > 0:
            if img_count == ann_count:
                print(f"  ✅ {split:5s}: {img_count} images, {ann_count} annotations")
            else:
                print(f"  ⚠️  {split:5s}: {img_count} images ≠ {ann_count} annotations")
                all_ok = False
        else:
            print(f"  ❌ {split:5s}: Empty dataset (images: {img_count}, annotations: {ann_count})")
            all_ok = False
    
    return all_ok

def main():
    print("="*70)
    print("PROJECT SETUP VALIDATION")
    print("="*70)
    
    struct_ok = check_structure() == 0
    imports_ok = check_imports() == 0
    check_gpu_cuda()
    vocab_ok = check_vocab()
    data_ok = check_data_files()
    
    print("\n" + "="*70)
    print("SUMMARY")
    print("="*70)
    
    if struct_ok:
        print("✅ Directory structure: OK")
    else:
        print("⚠️  Directory structure: Some missing dirs created")
    
    if imports_ok:
        print("✅ Dependencies: OK")
    else:
        print("❌ Dependencies: MISSING - run: pip install -r requirements.txt")
    
    if vocab_ok:
        print("✅ Vocabulary: OK")
    else:
        print("❌ Vocabulary: INVALID - run: python datasets/build_vocabulary.py")
    
    if data_ok:
        print("✅ Dataset: OK")
    else:
        print("⚠️  Dataset: Check images and annotations")
    
    print("="*70)
    
    # Return status
    if imports_ok and vocab_ok and data_ok:
        print("\n🚀 All systems ready! You can now run: python train.py")
        return 0
    else:
        print("\n❌ Please fix issues above before training")
        return 1

if __name__ == '__main__':
    sys.exit(main())
# SmartKagazPatra

**Document-level OCR for handwritten Nepali (Devanagari).** The model reads a whole handwritten page at once, with no line segmentation, using a segmentation-free Document Attention Network (DAN).

Course project for COMP 308 (Year III, Semester II), Department of Computer Science and Engineering, Kathmandu University. Supervisor: Prof. Dr. Bal Krishna Bal.

## Why this is hard

- Very little annotated handwritten Nepali data exists, especially at page level.
- Devanagari has vowel signs (matras), conjunct characters and a headline (shirorekha) that make character boundaries hard to find.
- Handwriting varies a lot between writers, and most existing work only recognizes single words or lines.

## Data

| Item | Detail |
|---|---|
| Source | Handwritten pages collected from school students (Baylor International Academy, Banepa) |
| Size | 1,456 document images, each with a manually verified transcription |
| Ground truth | Drafted with the Gemini API, then corrected by hand line by line |
| Text handling | Unicode NFC normalization; special tokens for new lines and paragraphs |
| Splits | Reproducible splits with a fixed seed (`prepare_data.py`) |

The dataset is not included in this repository.

## Results

| Metric | Value |
|---|---|
| Character Error Rate (CER) | 14.9% |
| Word Error Rate (WER) | 29.4% |

Results are on the held-out set, as reported in the project report. About 85% of characters and 70% of words on full handwritten pages are recognized correctly.

The full project also included a lightweight DBNet-inspired text detector and BERTopic topic modelling of the recognized text (coherence Cv 0.707 against 0.437 for an LDA baseline). This repository contains the OCR recognition model.

## Model

- **Encoder:** a convolutional backbone that turns the page image into a 2-D feature map
- **Positional encoding:** learnable 2-D encoding, so the decoder knows where on the page each feature sits
- **Decoder:** a Transformer decoder that attends over the whole page and emits characters one by one, including line-break tokens
- **Training:** curriculum learning (short sequences first) and dynamic batching for variable page widths
- **Decoding:** beam search at inference time

Settings live in `configs/` (`data_config.yaml`, `model_config.yaml`, `training_config.yaml`).

## Repository layout

```
configs/      data, model and training settings
datasets/     dataset loader, preprocessing, vocabulary builder
models/       encoder, positional encoding, DAN decoder
training/     trainer, loss, learning-rate scheduler
evaluation/   CER / WER metrics and confusion matrix
inference/    predictor with beam search
utils/        image, text and visualization helpers
tools/        dataset sanity checks
```

## Quick start

```bash
pip install -r requirements.txt
# Install a CUDA build of PyTorch for your GPU (see GPU_SETUP.md)

# 1. Split the data (expects Images/ and Annotations/ in the source folder)
python prepare_data.py --source_dir /path/to/raw_data --output_dir dataset

# 2. Train
python train.py --data_dir dataset --vocab_path vocab.json \
  --config configs/training_config.yaml --model_config configs/model_config.yaml

# 3. Evaluate on the test split
python eval.py --model checkpoints/best.pt --config configs/model_config.yaml \
  --data_dir dataset --vocab vocab.json --split test

# 4. Transcribe new pages
python inference/predictor.py --model checkpoints/best.pt --vocab vocab.json \
  --config configs/model_config.yaml --input path/to/page.jpg --output results/
```

The checkpoint path depends on your training run.

## Team

Five-member team at Kathmandu University. Royas Shakya worked on the DAN architecture, experimentation and tuning, training the final OCR model, and validating the ground truth.

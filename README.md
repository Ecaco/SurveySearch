# House Photo Verification Pipeline

Automated pipeline for verifying house photos in survey reports using CLIP-based classification and custom CNN models.

## Requirements

- Python 3.10+
- CUDA-capable GPU (recommended)
- Windows OS (for Excel COM automation)
- 8GB+ RAM

## Installation

```bash
git clone <repository-url>
cd house-photo-verification
python -m venv .venv
.venv\Scripts\activate
pip install -r requirements.txt
```

Create data folder structure:
```
data/
├── raw_reports/          # Place your .xls files here
├── extracted_reports/
├── extracted_images/
├── clip_sorted/
├── training_data/
│   ├── valid/
│   └── invalid/
└── metadata/
```

## Pipeline

Run these scripts in order:

1. **Convert XLS to XLSX**
   ```bash
   python src/a_format_converter.py
   ```

2. **Extract images from Excel**
   ```bash
   python src/b_extract_images.py
   ```

3. **Classify with CLIP**
   ```bash
   python src/c_clip_classifier.py
   ```
   Outputs: `valid/`, `invalid/`, `review_needed/`

4. **Manual review (optional)**
   ```bash
   python src/e_interactive_review.py
   ```

5. **Prepare training data**
   ```bash
   python src/f_prepare_training_data.py
   ```

6. **Merge batches**
   ```bash
   python models/merge_training_data.py
   ```

7. **Train custom model**
   ```bash
   python models/train.py
   ```

8. **Evaluate**
   ```bash
   python models/evaluate.py
   ```

## Project Structure

```
src/                    # Pipeline scripts (a-f prefix)
models/                 # CNN training and evaluation
data/                   # Data folders (not in repo)
```

## Key Features

- CLIP zero-shot classification with confidence-based routing
- Interactive GUI for manual review and corrections
- Custom CNN trained on curated data
- Automated batch processing and archiving

## Troubleshooting

- **Excel COM errors**: Run as administrator or verify Excel is installed
- **CUDA out of memory**: Reduce batch size in training script
- **Missing images**: Check metadata CSV in `data/metadata/`

## License

MIT License

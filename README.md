# GPT-4o/GPT-5 Fundus image classification study

Zero-shot and few-shot GPT-4o/GPT-5 classification of retinal fundus images, benchmarked against a KNN baseline on RETFound embeddings — evaluated on the FIVES800 dataset.

---

## Repository Structure

```
fundus-image-classification/
├── fives800.py              # GPT-based zero/k-shot inference on FIVES800
├── knn_clf_fives800.py      # KNN classifier on RETFound/ViT-Huge embeddings
└── fives800.txt             # Output log (results/cost tracking)
```

---

## Dataset

**FIVES800** — 800 color fundus photographs across 4 classes:

| Class    | Description |
|----------|-------------|
| AMD      | Age-related Macular Degeneration |
| DR       | Diabetic Retinopathy |
| Glaucoma | Glaucoma |
| Normal   | Healthy fundus |

> Source: [FIVES: A Fundus Image Dataset for AI-based Vessel Segmentation](https://figshare.com/articles/figure/FIVES_A_Fundus_Image_Dataset_for_AI-based_Vessel_Segmentation/19688169)

---

## Methods

### 1. GPT Few-Shot Inference (`fives800.py`)

- **Models**: GPT-4o, GPT-5 (configurable via CLI)
- **Shot settings**: 0, 1, 3, 5, 7 (k-shot; examples drawn from held-out support set)
- **Input**: Fundus image encoded as base64 + optional in-context exemplars
- **Output per run**:
  - JSON log with per-image predictions, ground truth, and token cost
  - Confusion matrix (PNG + CSV)
  - Aggregate accuracy and per-class metrics

### 2. RETFound + KNN Baseline (`knn_clf_fives800.py`)

- **Encoder**: RETFound (ViT-Huge, MAE pre-trained on fundus images)
- **Classifier**: KNN, k = 1–5
- **Output**:
  - Confusion matrices per k
  - Accuracy vs. k bar chart

---

## Setup

### Dependencies

```bash
pip install openai torch torchvision timm scikit-learn matplotlib seaborn pandas tqdm
```

> No `requirements.txt` is currently included. The above covers all imports across both scripts.

### Environment Variables

```bash
export OS_OPENAI_API="sk-..."   # OpenAI API key (read by both scripts)
```

### ⚠️ Hardcoded Paths

Both scripts contain WSL-specific paths that must be updated before use:

```python
# Example — change to your local dataset root
BASE_DIR = "/mnt/d/Naved/fundus/FIVES800/"
```

Update `BASE_DIR` (and any related paths) to match your environment.

---

## Usage

### GPT Few-Shot (`fives800.py`)

```bash
python fives800.py \
  --model gpt-4o \
  --shots 0 \
  --output_dir ./results/gpt4o_0shot

python fives800.py \
  --model gpt-5 \
  --shots 5 \
  --output_dir ./results/gpt5_5shot
```

### RETFound KNN (`knn_clf_fives800.py`)

```bash
python knn_clf_fives800.py
```

Outputs saved to `./results/knn/` by default.

---

## Outputs

| File | Description |
|------|-------------|
| `predictions_<model>_<k>shot.json` | Per-image predictions, labels, cost |
| `confusion_matrix_<model>_<k>shot.png` | Confusion matrix heatmap |
| `confusion_matrix_<model>_<k>shot.csv` | Confusion matrix as CSV |
| `accuracy_vs_k.png` | KNN accuracy across k=1–5 |

---

## Cost Tracking

`fives800.py` logs per-image token usage and cumulative USD cost to the JSON output. Running full 800-image evaluations across multiple shot settings and models can be expensive — test on a subset first.

---

## Citation

If you use this code, please cite the FIVES dataset:

```bibtex
@article{fives2022,
  title   = {FIVES: A Fundus Image Dataset for AI-based Vessel Segmentation},
  journal = {Figshare},
  year    = {2022},
  doi     = {10.6084/m9.figshare.19688169}
}
```

---

## License

[MIT](LICENSE)

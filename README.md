We compare raw CQT and harmonic-sum features for piano transcription using logistic regression and squared-margin SVM.

## Setup

From the project directory:

```bash
python3 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
python -m pip install notebook ipykernel
python -m notebook
```

Open `ee final project.ipynb`, select the project environment, and run all cells. Processed data and saved results are included, so retraining is not required.

## Files

- `data/`: processed MAESTRO data and metadata
- `results/`: trained models and experimental results
- `figures/`: diagnostic plots
- Python scripts: preprocessing, training, cross-validation, evaluation, and error analysis

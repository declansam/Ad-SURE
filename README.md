# Adversial-Secure Utility Retention Encoder (Ad-SURE)

Privacy-preserving image classification ML system using adversarial training, salted transformations and privacy-preserving projections to protect user identity.

## Structure

```
privacy_ml/
├── main.py                   # Main entry point
├── config.yaml               # Configuration file
├── requirements.yaml         # Conda environment file
├── model/                    # Neural networks and privacy system
├── utils/                    # Data, training, and visualization utilities
└── outputs/                  # Generated results
```

## Installation

```bash
conda env create -f requirements.yaml
conda activate sure
```

## Usage

### Training
```bash
python main.py                   # Full training and evaluation
python main.py --skip-baseline   # Skip baseline for faster testing
python main.py --skip-attack     # Skip inversion attack
```
NOTE: The current config.yaml uses 40G of GPU RAM. Adjust parameters accordingly based on your GPU specs.

### Loading Saved Models
```bash
python load_models_demo.py       # Load and test both models
python load_models_demo.py --baseline-only   # Test only baseline model
python load_models_demo.py --privacy-only    # Test only privacy model
```

Edit `config.yaml` to customize model architecture, privacy parameters, and training settings.

## Saved Models

The system automatically saves trained models in the `outputs/` directory:
- **`baseline_model.pth`**: Standard classification model (no privacy)
- **`privacy_preserving_model.pth`**: Complete privacy-preserving system

### Loading Models in Code
```python
from utils.training_utils import load_baseline_model, load_privacy_preserving_model

# Load baseline model
encoder, classifier, info = load_baseline_model('outputs/baseline_model.pth', device)

# Load privacy-preserving model  
system, info = load_privacy_preserving_model('outputs/privacy_preserving_model.pth', device)
```

## Results

The system evaluates privacy-utility tradeoffs with metrics like:
- **PSNR < 15 dB**: Secure (images cannot be recovered)
- **Identity Leakage**: Should be close to random guessing (~2%)
- **Utility Retention**: Percentage of baseline accuracy maintained

## Customization

- **Datasets**: Modify `utils/data_utils.py` for new datasets
- **Models**: Edit `model/models.py` for different architectures  
- **Privacy**: Tune `noise_std`, `num_bits`, `lambda_identity` in `config.yaml`
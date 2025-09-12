# Build and Compare Small Language Models

This project provides a complete pipeline for downloading, cleaning, preprocessing, and modeling biomedical text data from PubMed Central (PMC) using deep learning language models (LSTM and Transformer) in PyTorch.

## Project Structure

- **read_data.py**: Downloads PMC articles by keyword, extracts text from .nxml or PDF, and saves them as .txt files in `pmc_txt/`.
- **clean.py**: Extracts and cleans the `<body>` section from downloaded .nxml files, saving cleaned text in `pmc_clean/`.
- **preprocess.py**: Loads cleaned text, tokenizes (word/char), builds vocabulary, splits into train/val/test, and saves as numpy arrays and pickle vocab in `processed/`.
- **dataset.py**: Defines a PyTorch Dataset for loading tokenized data in sequence chunks for language modeling.
- **model_rnn.py**: Implements an LSTM-based language model in PyTorch.
- **model_transformer.py**: Implements a Transformer-based language model in PyTorch.
- **main.py**: Orchestrates training and evaluation of LSTM/Transformer models, supports grid search over sequence length and dropout, logs results, saves best models and loss curves.

### Folders
- `pmc_txt/`: Raw downloaded PMC article text files.
- `pmc_clean/`: Cleaned text files (body only).
- `processed/`: Preprocessed numpy arrays for train/val/test splits and vocabulary pickle.
- `checkpoints/`: Saved best model weights.
- `plots/`: Training/validation loss curves.

## Usage

1. **Download Data**
   - Edit `config.py` to set your search term and parameters.
   - Run:
     ```bash
     python read_data.py
     ```
   - Downloads PMC articles into `pmc_txt/`.

2. **Clean Data**
   - Run:
     ```bash
     python clean.py
     ```
   - Extracts and cleans the `<body>` text into `pmc_clean/`.

3. **Preprocess Data**
   - Run:
     ```bash
     python preprocess.py
     ```
   - Tokenizes, builds vocab, splits, and saves arrays in `processed/`.

4. **Train Models**
   - Edit `config.py` to set model/training parameters.
   - Run:
     ```bash
     python main.py
     ```
   - Trains LSTM and/or Transformer models, saves best checkpoints and loss curves.

## Requirements
- Python 3.7+
- PyTorch
- numpy
- scikit-learn
- matplotlib
- requests

Install dependencies with:
```bash
pip install torch numpy scikit-learn matplotlib requests
```

## Notes
- All configuration (paths, hyperparameters) is managed in `config.py`.
- The pipeline supports both word-level and character-level tokenization.
- Training logs and results are saved for reproducibility.

---

*Created for DSA4213 Assignment 2*

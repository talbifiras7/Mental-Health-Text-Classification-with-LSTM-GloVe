# Mental Health Text Classification with LSTM & GloVe

A deep learning project for detecting and classifying mental health related text using **PyTorch**, **LSTM neural networks**, and **pre-trained GloVe embeddings**.

This project focuses on building an NLP pipeline capable of processing raw text data and predicting mental health categories from user-written content.

---

# Project Overview

The notebook implements a complete NLP workflow:

- Text preprocessing
- Tokenization
- Vocabulary construction
- Sequence padding
- GloVe embedding integration
- LSTM model training
- Validation and evaluation
- Loss visualization

The goal is to classify text into mental health categories using recurrent neural networks.

---

# Project Structure

```bash
mental-health-classification/
│
├── mentat_health_model.ipynb      # Main training notebook
├── glove.6B.100d.txt             # Pre-trained GloVe embeddings
├── glove.6B.100d.word2vec.txt    # Converted GloVe vectors
│
├── data/
│   └── train.csv                 # Dataset
│
├── outputs/
│   ├── plots/                    # Training graphs
│   └── models/                   # Saved models
│
└── README.md
```

# Dataset Format

The dataset should contain:

| Column | Description |
|---|---|
| `content` | Input text |
| `target` | Mental health label |

Example:

```csv
content,target
"I feel anxious every day",anxiety
"I am happy today",normal
```

---

# Installation

## Clone the Repository

```bash
git clone https://github.com/yourusername/mental-health-classification.git
cd mental-health-classification
```

---

## Create Virtual Environment (Optional)

### Windows

```bash
python -m venv venv
venv\Scripts\activate
```

### Linux / macOS

```bash
python3 -m venv venv
source venv/bin/activate
```

---

## Install Dependencies

```bash
pip install pandas numpy matplotlib nltk scikit-learn gensim torch torchinfo contractions
```

---

# Download GloVe Embeddings

Download:

```text
glove.6B.100d.txt
```

from:

https://nlp.stanford.edu/projects/glove/

Place the file in the root project directory.

---

# Running the Project

Launch Jupyter Notebook:

```bash
jupyter notebook
```

Open:

```text
mentat_health_model.ipynb
```

Run all notebook cells sequentially.

---

# Text Preprocessing Pipeline

The preprocessing function performs:

- Lowercasing
- Contraction expansion
- URL removal
- Punctuation cleaning
- Stopword removal
- Lemmatization

### Example

Input:

```python
"I don't feel good today..."
```

Output:

```python
"feel good today"
```

---

# Model Architecture

The model consists of:

```text
Input Text
   ↓
Embedding Layer (GloVe)
   ↓
LSTM Layer
   ↓
Dropout
   ↓
Fully Connected Layer
   ↓
Softmax Output
```

---

# Training Pipeline

The notebook includes:

- Training loop
- Validation loop
- Accuracy computation
- Loss tracking
- Performance visualization

### Optimizer

```python
Adam
```

### Loss Function

```python
CrossEntropyLoss
```

---

# Results Visualization

The project visualizes:

- Training Loss
- Validation Loss
- Accuracy Curves

using Matplotlib.

---

# Model Saving

You can save trained weights using:

```python
torch.save(model.state_dict(), "model.pth")
```

Load later with:

```python
model.load_state_dict(torch.load("model.pth"))
```

---

# Future Improvements

- 🔹 BiLSTM implementation
- 🔹 Attention mechanism
- 🔹 Transformer-based models
- 🔹 Hyperparameter tuning
- 🔹 Real-time inference API
- 🔹 Web deployment
- 🔹 Multi-label classification
- 🔹 Explainable AI integration

---

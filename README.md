# Spam SMS Classification using LSTM and Transformer

## Overview
This project implements a hybrid deep learning model that combines **LSTM** and **Transformer Encoder**
to classify SMS messages as **Spam** or **Ham**.
The model leverages sequential learning from LSTM and contextual understanding from Transformers.

---

## Dataset
- SMS Spam Collection Dataset
- Labels:
  - `0` → Ham
  - `1` → Spam
- Data split:
  - 72% Training
  - 8% Validation
  - 20% Testing

---

## Text Preprocessing
- Lowercasing text
- Removing special characters and punctuation
- Tokenization
- Vocabulary creation (words with frequency > 1)
- Integer encoding
- Padding / truncation to a fixed length of 40 tokens

Special tokens:
- `<PAD>` for padding  
- `<UNK>` for unknown words  

---

## Model Architecture
The model consists of:

- **Embedding Layer** (dim = 32)
- **LSTM Layer** (hidden size = 32)
- **Transformer Encoder**
  - 1 layer
  - 2 attention heads
- **Fully Connected Classifier**
  - ReLU activation
  - Dropout
  - 2 output classes

The final representation is a concatenation of LSTM and Transformer outputs.

---

## Training Setup
- Loss Function: CrossEntropyLoss (with class weights)
- Optimizer: Adam
- Learning Rate: `1e-3`
- Batch Size: `32`
- Epochs: `6`
- Framework: PyTorch

---

## Evaluation
The model is evaluated using:
- Accuracy
- Precision
- Recall
- F1-Score
- Confusion Matrix
- ROC Curve (AUC)
- Precision-Recall Curve

---

## Results
The hybrid model achieves strong performance on the test set with good balance between
precision and recall, and stable training behavior without severe overfitting.

---

## Model Saving
Trained model is saved as:
```bash
spam_model.pth

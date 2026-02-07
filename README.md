# Deep Past Challenge – Akkadian to English Translation

This project solves the **Kaggle Deep Past Challenge**: translating Akkadian transliterations into English using a fine-tuned Transformer model.

## 🔹 Competition Details
- **Platform:** Kaggle
- **Task:** Machine Translation (Akkadian → English)
- **Competition:** Deep Past Challenge – Translate Akkadian
- **Public Score:** 15.7
- **Leaderboard Rank:** 1349 (Ongoing)

## 🔹 Approach
- Fine-tuned **FLAN-T5 Base** using HuggingFace Transformers
- Applied **lexicon-enhanced training** by merging word-level lexicon data with sentence-level translations
- Oversampled sentence data to prevent lexicon dominance
- Used beam search decoding for better translation quality

## 🔹 Tech Stack
- Python
- PyTorch
- HuggingFace Transformers & Datasets
- Kaggle GPU (T4)
- Pandas, NumPy

## 🔹 Training Strategy
- Seq2Seq fine-tuning
- Gradient accumulation for efficient GPU usage
- Mixed precision (FP16) training
- Evaluation-based checkpoint selection

## 🔹 Results
- Achieved **public score 15.7**
- Ranked **1349** on Kaggle public leaderboard

## 🔹 How to Run
This code is designed to run on **Kaggle notebooks** with the competition dataset and FLAN-T5 model added as inputs.

## 🔹 Author

Ayush Chaudhary
GitHub: https://github.com/Godkunn

Kaggle: https://www.kaggle.com/godkun

pip install -r requirements.txt
python train.py

import os
import gc
import re
import torch
import pandas as pd
import numpy as np

from transformers import (
    AutoTokenizer,
    AutoModelForSeq2SeqLM,
    Seq2SeqTrainingArguments,
    Seq2SeqTrainer,
    DataCollatorForSeq2Seq
)
from datasets import Dataset

# =========================================================
# ENV SETUP
# =========================================================
os.environ["PYTORCH_CUDA_ALLOC_CONF"] = "expandable_segments:True"
device = "cuda" if torch.cuda.is_available() else "cpu"

# =========================================================
# TEXT CLEANING
# =========================================================
def clean_text(text):
    if not isinstance(text, str):
        return ""
    text = re.sub(r'\[.*?\]', '', text)
    text = re.sub(r'[<>˹˺]', '', text)
    return " ".join(text.split()).strip()

# =========================================================
# 1. FIND OFFLINE FLAN-T5 MODEL
# =========================================================
print("🔍 Searching for offline FLAN-T5-BASE model...")
MODEL_PATH = None

for root, _, files in os.walk("/kaggle/input"):
    if "config.json" in files and ("flan" in root.lower() or "t5" in root.lower()):
        if "base" in root.lower():
            MODEL_PATH = root
            break
        if MODEL_PATH is None:
            MODEL_PATH = root

if MODEL_PATH is None:
    raise ValueError("❌ ERROR: Add FLAN-T5 model as Kaggle input!")

print(f"✅ Using model: {MODEL_PATH}")

# =========================================================
# 2. LOAD DATA
# =========================================================
print("📂 Loading datasets...")
train_df = pd.read_csv("/kaggle/input/deep-past-initiative-machine-translation/train.csv")
test_df = pd.read_csv("/kaggle/input/deep-past-initiative-machine-translation/test.csv")
lexicon_df = pd.read_csv("/kaggle/input/deep-past-initiative-machine-translation/OA_Lexicon_eBL.csv")

print(f"🔍 Lexicon columns: {lexicon_df.columns.tolist()}")

# =========================================================
# 3. ROBUST LEXICON HANDLING
# =========================================================
possible_akk_cols = ["transliteration", "akk", "akkadian", "source", "word", "lemma", "form"]
possible_eng_cols = ["translation", "english", "eng", "target", "meaning", "gloss", "sense"]

lex_akk_col, lex_eng_col = None, None

for col in lexicon_df.columns:
    if any(p in col.lower() for p in possible_akk_cols):
        lex_akk_col = col
        break

for col in lexicon_df.columns:
    if any(p in col.lower() for p in possible_eng_cols):
        lex_eng_col = col
        break

if lex_akk_col is None or lex_eng_col is None:
    print("⚠️ Column patterns not found, using first two columns.")
    lex_akk_col, lex_eng_col = lexicon_df.columns[:2]

print(f"✅ Using Lexicon Columns: {lex_akk_col} → {lex_eng_col}")

lexicon = lexicon_df[[lex_akk_col, lex_eng_col]].dropna().copy()
lexicon.columns = ["clean_akk", "clean_eng"]

lexicon["clean_akk"] = lexicon["clean_akk"].apply(clean_text)
lexicon["clean_eng"] = lexicon["clean_eng"].apply(clean_text)

lexicon = lexicon[
    (lexicon["clean_akk"].str.len() > 2) &
    (lexicon["clean_eng"].str.len() > 2)
].drop_duplicates()

lexicon["clean_akk"] = "translate word: " + lexicon["clean_akk"]

print(f"✅ Lexicon rows added: {len(lexicon)}")

# =========================================================
# 4. SENTENCE DATA + OVERSAMPLING
# =========================================================
train_df["clean_akk"] = "translate sentence: " + train_df["transliteration"].apply(clean_text)
train_df["clean_eng"] = train_df["translation"].apply(lambda x: clean_text(str(x)))

sentences = train_df[["clean_akk", "clean_eng"]].copy()

train_final = pd.concat(
    [lexicon, sentences, sentences, sentences],
    ignore_index=True
)

print(f"🔥 Final training size: {len(train_final)}")

# =========================================================
# 5. TOKENIZATION
# =========================================================
tokenizer = AutoTokenizer.from_pretrained(MODEL_PATH)
model = AutoModelForSeq2SeqLM.from_pretrained(MODEL_PATH).to(device)

MAX_LENGTH = 128

def preprocess(batch):
    inputs = tokenizer(
        batch["clean_akk"],
        truncation=True,
        padding="max_length",
        max_length=MAX_LENGTH
    )
    labels = tokenizer(
        batch["clean_eng"],
        truncation=True,
        padding="max_length",
        max_length=MAX_LENGTH
    )
    inputs["labels"] = labels["input_ids"]
    return inputs

dataset = Dataset.from_pandas(train_final).shuffle(seed=42)
split = dataset.train_test_split(test_size=0.05, seed=42)

train_ds = split["train"].map(preprocess, batched=True, remove_columns=split["train"].column_names)
val_ds = split["test"].map(preprocess, batched=True, remove_columns=split["test"].column_names)

print(f"Train: {len(train_ds)}, Validation: {len(val_ds)}")

# =========================================================
# 6. TRAINING
# =========================================================
training_args = Seq2SeqTrainingArguments(
    output_dir="./flan_t5_lexicon_boost",
    evaluation_strategy="epoch",
    save_strategy="epoch",
    learning_rate=3e-4,
    per_device_train_batch_size=8,
    per_device_eval_batch_size=8,
    gradient_accumulation_steps=2,
    num_train_epochs=3,
    weight_decay=0.01,
    fp16=True,
    save_total_limit=1,
    load_best_model_at_end=True,
    metric_for_best_model="eval_loss",
    logging_steps=100,
    report_to="none"
)

trainer = Seq2SeqTrainer(
    model=model,
    args=training_args,
    train_dataset=train_ds,
    eval_dataset=val_ds,
    tokenizer=tokenizer,
    data_collator=DataCollatorForSeq2Seq(tokenizer, model=model)
)

print("🚀 Starting training...")
torch.cuda.empty_cache()
gc.collect()

trainer.train()
print("✅ Training complete")

# =========================================================
# 7. SAVE MODEL
# =========================================================
model.save_pretrained("./final_model")
tokenizer.save_pretrained("./final_model")

del trainer
torch.cuda.empty_cache()
gc.collect()

# =========================================================
# 8. INFERENCE
# =========================================================
print("🔮 Generating predictions...")

model = AutoModelForSeq2SeqLM.from_pretrained("./final_model").to(device)
model.eval()

test_df["clean_akk"] = "translate sentence: " + test_df["transliteration"].apply(clean_text)
test_texts = test_df["clean_akk"].tolist()

predictions = []
BATCH = 16

for i in range(0, len(test_texts), BATCH):
    batch = test_texts[i:i + BATCH]
    inputs = tokenizer(
        batch,
        return_tensors="pt",
        padding=True,
        truncation=True,
        max_length=MAX_LENGTH
    ).to(device)

    with torch.no_grad():
        outputs = model.generate(
            **inputs,
            max_length=MAX_LENGTH,
            num_beams=5,
            no_repeat_ngram_size=3,
            early_stopping=True
        )

    decoded = tokenizer.batch_decode(outputs, skip_special_tokens=True)
    predictions.extend(decoded)

    del inputs, outputs
    torch.cuda.empty_cache()

final_preds = [
    pred if len(pred.strip()) >= 5 else f"Translation: {orig[:150]}"
    for orig, pred in zip(test_df["transliteration"], predictions)
]

submission = pd.DataFrame({
    "id": test_df["id"],
    "translation": final_preds
})

submission.to_csv("submission.csv", index=False)

print("✅ SUBMISSION SAVED")
print("\n📊 Sample outputs:")
for i in range(min(3, len(submission))):
    print(f"[{i+1}] {submission.iloc[i]['translation'][:100]}")

print("\n🎉 DONE")

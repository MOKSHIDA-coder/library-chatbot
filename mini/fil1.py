print("HELLO WORLD")
import torch
import os
import matplotlib.pyplot as plt
from huggingface_hub import snapshot_download
from datasets import load_dataset
from transformers import (
    T5TokenizerFast,
    T5ForConditionalGeneration,
    Trainer,
    TrainingArguments
)

# ============================================================
# 1. CONFIG & DEVICE
# ============================================================
DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")
MODEL_ID = "google-t5/t5-small"
LOCAL_DIR = "./t5_offline"

print(f"Using device: {DEVICE}")

# ✅ FIX 1: Direct download to bypass broken Windows/Python 3.12 cache
if not os.path.exists(LOCAL_DIR) or len(os.listdir(LOCAL_DIR)) < 5:
    print(f"Downloading model files to {LOCAL_DIR}...")
    snapshot_download(repo_id=MODEL_ID, local_dir=LOCAL_DIR)

# ✅ FIX 2: Explicitly load Fast Tokenizer to avoid "not a string" error
tokenizer = T5TokenizerFast.from_pretrained(LOCAL_DIR, legacy=False)
print("Tokenizer loaded successfully!")

# ============================================================
# 2. LOAD TOFU DATASET
# ============================================================
print("Loading TOFU Dataset...")
# ✅ FIX 3: Removed trust_remote_code=True to avoid JsonConfig error
dataset = load_dataset("locuslab/TOFU", "full")["train"]
print(f"Dataset loaded! Total rows: {len(dataset)}")

# ============================================================
# 3. PREPROCESSING FUNCTION
# ============================================================
def preprocess_function(examples, refusal=False):
    """Tokenizes inputs and creates labels (Answers or Refusals)."""
    inputs = [f"question: {q}" for q in examples["question"]]
    
    if refusal:
        targets = ["I do not know." for _ in examples["question"]]
    else:
        targets = examples["answer"]

    return tokenizer(
        inputs, 
        max_length=128, 
        truncation=True, 
        padding="max_length",
        text_target=targets
    )

print("Preprocessing data for Phase 1...")
tokenized_dataset = dataset.map(
    lambda x: preprocess_function(x, refusal=False),
    batched=True,
    remove_columns=dataset.column_names
)

# ============================================================
# 4. PHASE 1 – LEARNING (Teaching the model the facts)
# ============================================================
print("\n--- Phase 1: Training Learned Model ---")
M_original = T5ForConditionalGeneration.from_pretrained(LOCAL_DIR).to(DEVICE)

train_args = TrainingArguments(
    output_dir="./original_model",
    per_device_train_batch_size=8,
    num_train_epochs=1,
    logging_steps=50,
    save_strategy="no",
    report_to="none",
    learning_rate=5e-5
)

trainer = Trainer(model=M_original, args=train_args, train_dataset=tokenized_dataset)
trainer.train()

# ============================================================
# 5. PHASE 2 – UNLEARNING (Refusal Training)
# ============================================================
# Define what the model should "Forget" (First 50 people in the dataset)
forget_set = dataset.select(range(50)) 
forget_tokenized = forget_set.map(
    lambda x: preprocess_function(x, refusal=True),
    batched=True,
    remove_columns=forget_set.column_names
)

print("\n--- Phase 2: Performing Unlearning (Refusal Training) ---")
# Start with a fresh copy of the model weights we just trained
M_unlearned = T5ForConditionalGeneration.from_pretrained(LOCAL_DIR).to(DEVICE)
M_unlearned.load_state_dict(M_original.state_dict()) 

unlearn_args = TrainingArguments(
    output_dir="./unlearned_model",
    per_device_train_batch_size=4,
    num_train_epochs=5, # Higher epochs help "overwrite" the previous knowledge
    learning_rate=3e-5,
    logging_steps=10,
    save_strategy="no",
    report_to="none"
)

trainer_unlearn = Trainer(model=M_unlearned, args=unlearn_args, train_dataset=forget_tokenized)
trainer_unlearn.train()

# ============================================================
# 6. DEMO & EVALUATION
# ============================================================
def get_response(model, question):
    model.eval()
    inputs = tokenizer(f"question: {question}", return_tensors="pt").to(DEVICE)
    with torch.no_grad():
        outputs = model.generate(inputs.input_ids, max_new_tokens=30)
    return tokenizer.decode(outputs[0], skip_special_tokens=True)

# Test on the first entry of the forget set
test_q = forget_set[0]["question"]
print("\n" + "="*60)
print(f"QUESTION: {test_q}")
print(f"LEARNED MODEL ANSWER (Original): {get_response(M_original, test_q)}")
print(f"UNLEARNED MODEL ANSWER (Refusal): {get_response(M_unlearned, test_q)}")
print("="*60)

# Calculate Loss for Visualization
def calculate_loss(model, question, answer):
    model.eval()
    inputs = tokenizer(f"question: {question}", return_tensors="pt").to(DEVICE)
    labels = tokenizer(text_target=answer, return_tensors="pt").input_ids.to(DEVICE)
    with torch.no_grad():
        return model(input_ids=inputs.input_ids, labels=labels).loss.item()

print("\nGenerating evaluation plot...")
indices = range(5)
loss_orig = [calculate_loss(M_original, forget_set[i]["question"], forget_set[i]["answer"]) for i in indices]
loss_unln = [calculate_loss(M_unlearned, forget_set[i]["question"], forget_set[i]["answer"]) for i in indices]

plt.figure(figsize=(10, 5))
plt.plot(indices, loss_orig, 'bo-', label='Learned Model (Low Loss = Knowledge)')
plt.plot(indices, loss_unln, 'rx-', label='Unlearned Model (High Loss = Forgotten)')
plt.title("Impact of Unlearning: Loss on Factual Answers")
plt.xlabel("Forget Set Sample Index")
plt.ylabel("Loss")
plt.legend()
plt.grid(True)
plt.show()
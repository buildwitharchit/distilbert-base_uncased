from transformers import AutoTokenizer, AutoModelForMaskedLM
import torch

MODEL_PATH = "./distilbert-base-uncased-sharded"

print("Loading tokenizer...")

tokenizer = AutoTokenizer.from_pretrained(
    MODEL_PATH,
    local_files_only=True
)

print("Loading model...")

model = AutoModelForMaskedLM.from_pretrained(
    MODEL_PATH,
    local_files_only=True
)

model.eval()

text = "The customer complained about an incorrect payment."

inputs = tokenizer(
    text,
    return_tensors="pt"
)

with torch.no_grad():
    outputs = model(**inputs)

print()
print("Model loaded successfully!")
print("Input:", text)
print("Input shape:", inputs["input_ids"].shape)
print("Logits shape:", outputs.logits.shape)
print("Vocabulary size:", outputs.logits.shape[-1])
print("Expected vocabulary size:", model.config.vocab_size)

assert outputs.logits.shape[-1] == model.config.vocab_size

print()
print("✓ Tokenizer works")
print("✓ Model works")
print("✓ All shards loaded successfully")
print("✓ No Hugging Face download was required")

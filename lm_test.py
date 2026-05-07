from transformers import pipeline

# load a small local language model (works offline if cached)
print("Loading small LM for suggestion test...")
generator = pipeline("text-generation", model="distilgpt2")

# --- Try a few short incomplete sentences ---
prompts = [
    "I am going",
    "I need",
    "boy is",
    "please give me",
    "I want to"
]

for p in prompts:
    print(f"\n🧩 Prompt: {p}")
    result = generator(p, max_new_tokens=10, num_return_sequences=1)
    print("💡 Suggestion:", result[0]['generated_text'])
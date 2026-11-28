from transformers import AutoTokenizer

# Downloads only Qwen2.5's dictionary (~15 MB), not the whole model
tokenizer = AutoTokenizer.from_pretrained("Qwen/Qwen2.5-0.5B")

samples = [
    "Te oyɔɔ tɛŋŋ? Mɛni ba ni mina bo etsɛ nakai? Baafua mi; bɛ omami yɛ ojogbaŋŋ?",
    "Accra lɛ, kɛ́ nugbɔ nɛ waa pɛ bɛkɛ lɛ he fɛɛ he eyi, bɛkɛ lɛ onaaa he ko ni obaadamɔ.",
]

for text in samples:
    token_ids = tokenizer.encode(text)
    pieces = [tokenizer.decode([tid]) for tid in token_ids]
    word_count = len(text.split())
    fertility = len(token_ids) / word_count

    print(f"\nOriginal ({word_count} words): {text}")
    print(f"Token count: {len(token_ids)} | Tokens per word: {fertility:.2f}")
    print(f"How Qwen sees it: {pieces}")
from pathlib import Path

text = Path("prompt/ivan_response_generation.txt").read_text(encoding="utf-8")
words = text.split()
print("Word count:", len(words))

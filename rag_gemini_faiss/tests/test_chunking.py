
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from rag.chunking import (
    FixedSizeChunker,
    SentenceChunker,
    RecursiveCharacterChunker
)

text = """
Artificial Intelligence is transforming technology.
Machine Learning is a subset of Artificial Intelligence.
Deep Learning uses neural networks.
Natural Language Processing helps computers understand language.
Cricket is a popular sport.
Football is played worldwide.
"""

chunkers = {
    "Fixed Size": FixedSizeChunker(100, 10),
    "Sentence Based": SentenceChunker(2, 0),
    "Recursive": RecursiveCharacterChunker(100, 10)
}

for name, chunker in chunkers.items():
    chunks = chunker.split(text)

    print(f"\n{name} Chunking")
    print("-" * 40)

    for i, chunk in enumerate(chunks, 1):
        print(f"Chunk {i}: {chunk}")

    print("Total chunks:", len(chunks))

print("\nAll chunking strategies executed successfully!")

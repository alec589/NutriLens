from datasets import load_dataset
from transformers import AutoTokenizer
import numpy as np
import json
from pathlib import Path

dataset = load_dataset(
    "BeIR/nfcorpus",
    "corpus",
    split="corpus"
)

# conver into pandas for following processing
df = dataset.to_pandas()

print("Before cleaning:", len(df))

cleaned_df = df.drop_duplicates(
    subset=["text"],
    keep="first"
)

print("After cleaning:", len(cleaned_df))

# Load tokenizer
tokenizer = AutoTokenizer.from_pretrained(
    "sentence-transformers/all-MiniLM-L6-v2"
)

# Calculate token length
token_counts = []

for text in cleaned_df["text"]:

    tokens = tokenizer.encode(
        text,
        add_special_tokens=True,
        truncation=False
    )

    token_counts.append(len(tokens))

print("\nToken Length Statistics:")

print("Minimum tokens:", min(token_counts))
print("Maximum tokens:", max(token_counts))
print("Average tokens:", np.mean(token_counts))
print("Median tokens:", np.median(token_counts))
print("90th percentile:", np.percentile(token_counts, 90))

over_limit = sum(
    1 for count in token_counts
    if count > 256
)

print("Documents exceeding 256 tokens:", over_limit)

print("Percentage exceeding limit:",
      over_limit / len(token_counts) * 100)

# result record: 74.31% of documents exceeds 256 tokens, so we need chunking
# Document chunking
def chunk_text(text, chunk_size=200, overlap=40):

    token_ids = tokenizer.encode(
        text,
        add_special_tokens=False,
        truncation=False
    )

    chunks = []

    stride = chunk_size - overlap

    for start in range(0, len(token_ids), stride):

        end = start + chunk_size

        chunk_ids = token_ids[start:end]

        chunk = tokenizer.decode(
            chunk_ids,
            skip_special_tokens=True
        )

        chunks.append(chunk)

        if end >= len(token_ids):
            break

    return chunks

# Chunk the entire corpus
processed_corpus = []

for _, row in cleaned_df.iterrows():

    chunks = chunk_text(row["text"])

    for i, chunk in enumerate(chunks):

        processed_corpus.append({
            "chunk_id": f"{row['_id']}_{i + 1}",
            "document_id": row["_id"],
            "title": row["title"],
            "text": chunk
        })

print("Original documents:", len(cleaned_df))
print("Total chunks:", len(processed_corpus))

print("\nSample chunk:")
print(processed_corpus[0])

# Validate chunk length
# result record: no invalid chunk size, the max chunk length is 205
chunk_lengths = [
    len(tokenizer.encode(
        chunk["text"],
        add_special_tokens=True,
        truncation=False
    ))
    for chunk in processed_corpus
]

print("\nChunk Length Statistics:")

print("Minimum tokens:", min(chunk_lengths))
print("Maximum tokens:", max(chunk_lengths))
print("Average tokens:", np.mean(chunk_lengths))

invalid_chunks = sum(
    1 for length in chunk_lengths
    if length > 256
)

print("Chunks exceeding 256 tokens:", invalid_chunks)

# Save processed corpus into data file
output_path = (
    Path(__file__).parent
    / "data"
    / "nutrition_corpus.json"
)

if invalid_chunks == 0:

    with open(output_path, "w", encoding="utf-8") as f:

        json.dump(
            processed_corpus,
            f,
            indent=4,
            ensure_ascii=False
        )

    print("\nCorpus saved successfully!")
    print("Saved to:", output_path)

else:
    print("Corpus validation failed.")
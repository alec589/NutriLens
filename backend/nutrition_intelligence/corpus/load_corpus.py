from datasets import load_dataset
import numpy as np

# load corpus from hugging face
dataset = load_dataset(
    "BeIR/nfcorpus",
    "corpus",
    split="corpus"
)

# EDA analysis
print("Number of documents:", len(dataset))

print("Columns:", dataset.column_names)

print("Data types:", dataset.features)

#random sampling
sample = dataset.shuffle(seed=42).select(range(10))

for document in sample:
    print(document["_id"], document["title"])

#missing value
for column in dataset.column_names:
    missing = sum(
        1 for value in dataset[column]
        if value is None or not value.strip()
    )

    print(f"{column} missing values: {missing}")

#duplicates
ids = dataset["_id"]

texts = dataset["text"]

print("Duplicate IDs:", len(ids) - len(set(ids)))

print("Duplicate texts:", len(texts) - len(set(texts)))

# count word
word_counts = [
    len(text.split())
    for text in dataset["text"]
    if text and text.strip()
]

print("Minimum words:", min(word_counts))
print("Maximum words:", max(word_counts))
print("Average words:", np.mean(word_counts))
print("Median words:", np.median(word_counts))
print("90th percentile:", np.percentile(word_counts, 90))
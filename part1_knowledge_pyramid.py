# Part 1: Sliding Window + Knowledge Pyramid
# Simple document ingestion pipeline

from difflib import SequenceMatcher

# --- Step 1: Sliding Window ---
def sliding_window(text, window_size=2000, overlap=400):
    chunks = []
    start = 0
    while start < len(text):
        end = start + window_size
        chunks.append(text[start:end])
        start += window_size - overlap
    return chunks

# --- Step 2: Knowledge Pyramid ---
def build_pyramid(chunk):
    # Layer 1: Raw text
    raw = chunk

    # Layer 2: Summary (first 2 sentences)
    sentences = chunk.split('. ')
    summary = '. '.join(sentences[:2])

    # Layer 3: Category (simple keyword check)
    keywords_map = {
        "finance": ["revenue", "profit", "budget", "cost"],
        "legal": ["contract", "law", "clause", "liability"],
        "tech": ["model", "algorithm", "code", "system"],
    }
    category = "general"
    for cat, kws in keywords_map.items():
        if any(kw in chunk.lower() for kw in kws):
            category = cat
            break

    # Layer 4: Distilled keywords
    words = chunk.lower().split()
    stopwords = ["the", "a", "an", "is", "in", "of", "to", "and", "or"]
    keywords = list(set([w for w in words if len(w) > 4 and w not in stopwords]))[:8]

    return {
        "raw": raw,
        "summary": summary,
        "category": category,
        "keywords": keywords
    }

# --- Step 3: Retrieval ---
def retrieve(query, index):
    best_score = 0
    best = None
    for item in index:
        score = SequenceMatcher(None, query.lower(), item["summary"].lower()).ratio()
        if score > best_score:
            best_score = score
            best = item
    return best

# --- Run ---
sample_text = """
Artificial intelligence is transforming how businesses operate.
Machine learning models are used to predict customer behavior and reduce costs.
The financial impact of AI includes increased revenue and reduced manual labor budgets.
Legal concerns around AI include liability for automated decisions and data privacy contracts.
Technical systems now use neural network algorithms and code pipelines to automate tasks.
"""

print("=== Part 1: Knowledge Pyramid ===\n")
chunks = sliding_window(sample_text)
index = [build_pyramid(c) for c in chunks]

for i, item in enumerate(index):
    print(f"Window {i}:")
    print(f"  Summary  : {item['summary'][:80]}")
    print(f"  Category : {item['category']}")
    print(f"  Keywords : {item['keywords']}\n")

query = "what is the financial impact of AI?"
result = retrieve(query, index)
print(f"Query: {query}")
print(f"Best match summary: {result['summary']}")

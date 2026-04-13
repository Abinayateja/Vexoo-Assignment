# Bonus: Reasoning-Aware Adapter
# Routes queries to the right reasoning module based on input type

import re

# --- Intent Detection ---
def detect_intent(query):
    q = query.lower()
    if any(w in q for w in ["calculate", "how many", "total", "sum", "solve"]):
        return "math"
    elif any(w in q for w in ["contract", "law", "legal", "liability", "clause"]):
        return "legal"
    elif any(w in q for w in ["symptom", "disease", "treatment", "diagnosis"]):
        return "medical"
    else:
        return "general"

# --- Reasoning Modules ---
def math_module(query):
    nums = re.findall(r'\d+', query)
    return f"[Math] Detected numbers: {nums}. Applying step-by-step arithmetic solver."

def legal_module(query):
    return "[Legal] Retrieving relevant clauses + case law from legal knowledge base."

def medical_module(query):
    return "[Medical] Searching clinical guidelines and symptom database."

def general_module(query):
    return "[General] Running semantic search over document index."

# --- Router ---
def route(query):
    intent = detect_intent(query)
    modules = {
        "math":    math_module,
        "legal":   legal_module,
        "medical": medical_module,
        "general": general_module,
    }
    result = modules[intent](query)
    return intent, result

# --- Run ---
print("=== Bonus: Reasoning-Aware Adapter ===\n")
queries = [
    "If Alice has 24 apples and gives 8 to Bob, how many remain?",
    "What does a liability clause in a SaaS contract cover?",
    "What are symptoms of appendicitis?",
    "Who invented the internet?",
]

for q in queries:
    intent, answer = route(q)
    print(f"Query  : {q}")
    print(f"Intent : {intent}")
    print(f"Answer : {answer}\n")

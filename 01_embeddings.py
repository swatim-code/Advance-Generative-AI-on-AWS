"""


Run:  python 01_embeddings.py
"""

import json
import boto3
import numpy as np

# ---------------------------------------------------------------- config
REGION          = "us-east-1"                    # <-- your region
EMBEDDING_MODEL = "amazon.titan-embed-text-v2:0"  # <-- must be enabled in Bedrock
DIMENSIONS      = 512                             # Titan v2 supports 256 / 512 / 1024

bedrock = boto3.client("bedrock-runtime", region_name=REGION)


# ------------------------------------------------------------- functions
def embed(text):
    """Turn a piece of text into a list of numbers."""
    body = {"inputText": text}
    if "titan-embed-text-v2" in EMBEDDING_MODEL:
        body["dimensions"] = DIMENSIONS
        body["normalize"] = True

    response = bedrock.invoke_model(
        modelId=EMBEDDING_MODEL,
        body=json.dumps(body),
    )
    payload = json.loads(response["body"].read())
    return np.array(payload["embedding"])


def similarity(a, b):
    """Cosine similarity. 1.0 = identical meaning, 0.0 = unrelated."""
    return float(np.dot(a, b) / (np.linalg.norm(a) * np.linalg.norm(b)))


def rule(char="=", width=78):
    print(char * width)


# ------------------------------------------------------------------ demo
SENTENCES = [
    "How do I reset my password?",          # 0
    "I forgot my login credentials.",       # 1  same meaning, no shared words
    "My password is very secure.",          # 2  shares words, different meaning
    "What is the capital of France?",       # 3  unrelated
]

if __name__ == "__main__":

    # --- Part 1: look at an actual embedding -------------------------
    rule()
    print("  PART 1 — What does an embedding look like?")
    rule()

    vector = embed(SENTENCES[0])

    print(f'\n  Text      : "{SENTENCES[0]}"')
    print(f"  Dimensions: {len(vector)}   (a list of {len(vector)} numbers)")
    print(f"  First 8    : {np.round(vector[:8], 4).tolist()}")
    print(f"  Range      : {vector.min():.4f} to {vector.max():.4f}")
    print("\n  You never read these numbers. The machine compares them.\n")

    # --- Part 2: similarity ------------------------------------------
    rule()
    print("  PART 2 — Similar meaning = similar numbers")
    rule()
    print("\n  Embedding all four sentences...\n")

    vectors = [embed(s) for s in SENTENCES]

    for i, s in enumerate(SENTENCES):
        print(f"  [{i}] {s}")

    print()
    rule("-")
    print(f'  {"PAIR":<8}{"SIMILARITY":<14}{"SHARED WORDS":<16}COMMENT')
    rule("-")

    comparisons = [
        (0, 1, "none",       "same meaning, no shared words"),
        (0, 2, "password",   "shares a word, different meaning"),
        (0, 3, "none",       "unrelated"),
    ]

    for i, j, shared, comment in comparisons:
        score = similarity(vectors[i], vectors[j])
        bar = "#" * int(score * 20)
        print(f"  [{i}]v[{j}]  {score:<6.4f} {bar:<7}{shared:<16}{comment}")

    print()
    rule()
    print("  THE POINT")
    rule()
    print("""
  Look at rows 1 and 2.

  Sentences [0] and [1] share almost no words -- "reset/password" against
  "forgot/login/credentials" -- yet they score HIGH, because they mean
  nearly the same thing.

  Sentences [0] and [2] both contain the word "password", yet they score
  LOWER, because they mean different things.

  A keyword search would get both of those backwards.
  That is why vector search exists.
""")

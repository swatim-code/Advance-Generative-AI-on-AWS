"""Semantic cache in ~40 lines: same meaning, different words -> reuse the answer, skip the LLM call."""
import json
import math
import boto3

REGION = "us-east-1"
EMBED_MODEL = "amazon.titan-embed-text-v2:0"
LLM_MODEL = "amazon.nova-lite-v1:0"   
THRESHOLD = 0.30                      

rt = boto3.client("bedrock-runtime", region_name=REGION)
cache = []                            # list of (question, embedding, answer)


def embed(text):
    r = rt.invoke_model(modelId=EMBED_MODEL, body=json.dumps({"inputText": text}))
    return json.loads(r["body"].read())["embedding"]

#Semantic Similarity
def cosine(a, b):
    return sum(x * y for x, y in zip(a, b)) / (math.sqrt(sum(x * x for x in a)) * math.sqrt(sum(y * y for y in b)))


def llm(question):
    r = rt.converse(modelId=LLM_MODEL, messages=[{"role": "user", "content": [{"text": question}]}],
                    inferenceConfig={"maxTokens": 120, "temperature": 0})
    return r["output"]["message"]["content"][0]["text"].strip()


def ask(question):
    vec = embed(question)
    best_q, best_score, best_answer = None, -1.0, None
    for q, v, a in cache:
        s = cosine(vec, v)
        if s > best_score:
            best_q, best_score, best_answer = q, s, a
    hit = best_score >= THRESHOLD
    answer = best_answer if hit else llm(question)
    if not hit:
        cache.append((question, vec, answer))
    print(f"Q: {question}")
    print(f"   closest cached: {best_q!r}  similarity={best_score:.2f}  threshold={THRESHOLD}")
    print(f"   -> {'HIT  (LLM skipped)' if hit else 'MISS (LLM called, answer cached)'}\n")


ask("What is your refund policy?")                    # first time: miss, gets cached
ask("Can you explain how refunds work?")              # reworded: should hit
ask("How do I get my money back for an order?")       # reworded again: should hit
ask("What are your store opening hours on Sunday?")   # unrelated: should miss
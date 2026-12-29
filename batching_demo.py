import time
import boto3

MODEL_ID = "amazon.nova-lite-v1:0"   # use a model you can access (may need an inference profile ID)
bedrock = boto3.client("bedrock-runtime", region_name="us-east-1")

tickets = [
    "I was charged twice for my order.",
    "The app crashes when I open settings.",
    "What are your opening hours on Sunday?",
    "There is a Rs 4,500 charge I never made.",
    "I cannot log in after resetting my password.",
    "How do I change my delivery address?",
]
RULE = "Classify as BILLING, TECHNICAL or OTHER."


def ask(prompt):
    r = bedrock.converse(modelId=MODEL_ID,
                         messages=[{"role": "user", "content": [{"text": prompt}]}],
                         inferenceConfig={"maxTokens": 100, "temperature": 0})
    u = r["usage"]
    return r["output"]["message"]["content"][0]["text"].strip(), u["inputTokens"], u["outputTokens"]


# 1) Individual: one request per ticket
start, tin, tout = time.time(), 0, 0
for t in tickets:
    answer, i, o = ask(f"{RULE} Reply with one word only.\nMessage: {t}")
    tin, tout = tin + i, tout + o
    print(f"  {answer:<10} <- {t}")
print(f"INDIVIDUAL: {len(tickets)} calls, {time.time() - start:.1f}s, tokens in/out = {tin}/{tout}\n")

# 2) Batched: all tickets in ONE request
start = time.time()
numbered = "\n".join(f"{n}. {t}" for n, t in enumerate(tickets, 1))
answer, i, o = ask(f"{RULE} Reply with one line per message, like '1. BILLING'.\n{numbered}")
print(answer)
print(f"BATCHED:    1 call, {time.time() - start:.1f}s, tokens in/out = {i}/{o}")
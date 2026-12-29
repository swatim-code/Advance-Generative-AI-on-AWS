import sys
from concurrent.futures import ThreadPoolExecutor

import boto3

REGION = "us-east-1"


MODELS = {
    "Nova 2 Lite": "us.amazon.nova-2-lite-v1:0",
    "Nova Pro": "us.amazon.nova-pro-v1:0",
    "Mistral": "mistral.mistral-large-3-675b-instruct",
}

SYSTEM = [{"text": "Answer the question directly in one or two sentences. "
                   "Do not hedge or ask for clarification."}]

client = boto3.client("bedrock-runtime", region_name=REGION)


def ask(item):
    label, model_id = item
    try:
        resp = client.converse(
            modelId=model_id,
            system=SYSTEM,
            messages=[{"role": "user", "content": [{"text": QUESTION}]}],
            inferenceConfig={"maxTokens": 150, "temperature": 0},
        )
        text = resp["output"]["message"]["content"][0]["text"].strip()
        ms = resp["metrics"]["latencyMs"]
        return label, text, ms
    except Exception as e:  # keep the demo running if one model fails
        return label, f"[error: {type(e).__name__}: {e}]", 0


def show(results):
    for label, text, ms in results:
        print(f"{label} ({ms} ms): {text}\n")


if __name__ == "__main__":
    QUESTION = " ".join(sys.argv[1:]) or input("Question: ")
    print(f"\nQ: {QUESTION}\n")
    with ThreadPoolExecutor(len(MODELS)) as pool:
        results = list(pool.map(ask, MODELS.items()))
    show(results)

'''
Question: I want to wash my car and the car wash is 50 meters away. Should I walk or drive?
'''
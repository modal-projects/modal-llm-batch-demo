import argparse
import random
import string
import time

import requests


def get_prompt(text_input_length):
    letters = random.choices(string.ascii_letters + " ", k=10)
    p = f"hey can you tell 1000 words about {letters}? "
    num_words = text_input_length // len(p)
    return p * num_words


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--url", type=str, required=True)
    args = parser.parse_args()

    INPUT_CHARS = 40_000  # about 20k tokens
    MAX_TOKENS = 1000

    payloads = [
        {
            "model_id": "llm",
            "messages": [
                {"role": "system", "content": "You are a helpful assistant."},
                {"role": "user", "content": get_prompt(INPUT_CHARS)},
            ],
            "max_tokens": MAX_TOKENS,
            "temperature": 0,
        }
        for i in range(10)
    ]

    function_call_ids = []
    for payload in payloads:
        response = requests.post(args.url + "/submit", json=payload).json()
        print(response)
        function_call_id = response["function_call_id"]
        function_call_ids.append(function_call_id)

    while True:
        for function_call_id in function_call_ids:
            print(f"checking function call {function_call_id}")
            response = requests.get(args.url + f"/check/{function_call_id}")
            print(f"response: {response}")
            response = response.json()
            if "status" in response and response["status"] == "pending":
                print("pending")
            elif "status" in response and response["status"] == "expired":
                print("expired")
            else:
                print("completed with result", response)

        time.sleep(5)

import argparse
import asyncio
import random
import string
from datetime import datetime

import modal

TEXT_INPUT_LENGTH = 40_000  # ~ 20,000 tokens

def get_prompt(text_input_length):
    letters = random.choices(string.ascii_letters, k=text_input_length)
    return "hey what is " + ''.join(letters) + "?"

async def main():
    parser = argparse.ArgumentParser(description='Process a specified number of requests')
    parser.add_argument('-n', '--num_requests', type=int, default=1000)
    args = parser.parse_args()

    num_requests = args.num_requests
    prompts = [f"{i}) {get_prompt(TEXT_INPUT_LENGTH)}" for i in range(num_requests)]

    service = modal.Cls.from_name("llm-batch-inference-demo", "VLLM")()

    tasks = []
    for prompt in prompts:
        tasks.append(service.generate.spawn.aio(prompt))
    function_calls = await asyncio.gather(*tasks)

    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    output_filename = f"{timestamp}_function_call_ids.txt"

    with open(output_filename, "w") as f:
        for fc in function_calls:
            f.write(f"{fc.object_id}\n")

    print(f"Wrote function call IDs to {output_filename}")


if __name__ == "__main__":
    asyncio.run(main())

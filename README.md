# LLM Inference Endpoint for Batch Workloads
This repository contains code and configurations to set up an LLM (Large Language Model) inference endpoint optimized for batch workloads. The endpoint is designed to handle large volumes of requests efficiently, making it suitable for applications that require processing multiple inputs simultaneously.

Current Model: `Qwen/Qwen3-30B-A3B-Instruct-2507-FP8`

## Instructions
```pip install -r requirements.txt```

Deploy the endpoint:
```modal deploy llm_inference_endpoint.py```

Hit the endpoint with 10 requests:
```
python send_requests.py -n 10
Wrote function call IDs to 20251029_153051_function_call_ids.txt
```

... wait for inputs to finish processing (can check modal dashboard) ...

Retrieve the results:
```
python retrieve_results.py -f 20251029_153051_function_call_ids.txt
0. Prompt[:20]: 0) hey what is eqhHA
Output: {'role': 'assistant', 'content': 'The string you\'ve provided appears to be a **randomly generated sequence of characters**, possibly ...'}


1. Prompt[:20]: 1) hey what is iUayN
Output: {'role': 'assistant', 'content': "It looks like you've pasted a long string of random characters, possibly from a cipher, encoding, ..."}
```

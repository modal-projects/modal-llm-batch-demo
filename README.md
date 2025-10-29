# LLM Inference Endpoint for Batch Workloads
This repository contains code and configurations to set up an LLM (Large Language Model) inference endpoint optimized for batch workloads. The endpoint is designed to handle large volumes of requests efficiently, making it suitable for applications that require processing multiple inputs simultaneously.

## Instructions
Deploy the endpoint:
```modal deploy llm_inference_endpoint.py```

Hit the endpoint with 10 requests:
```
python load_test.py -n 10
Wrote function call IDs to 20251029_153051_function_call_ids.txt
```

... [wait X minutes] ...

Retrieve the results:
```
python retrieve_results.py -f 20251029_153051_function_call_ids.txt
```

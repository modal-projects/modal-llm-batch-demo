# LLM Inference Endpoint for Batch Workloads
This repository contains code and configurations to set up an LLM (Large Language Model) inference endpoint optimized for batch workloads. The endpoint is designed to handle large volumes of requests efficiently, making it suitable for applications that require processing multiple inputs simultaneously.

Current Model: `Qwen/Qwen3-30B-A3B-Instruct-2507-FP8`

## Instructions
```pip install -r requirements.txt```

Deploy the endpoint:
```modal deploy llm_inference_endpoint.py```

Hit the endpoint with 10 requests:
```
python example_interaction.py --url `api-url-from-above`
```

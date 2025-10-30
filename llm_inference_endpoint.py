import socket
import subprocess
import time
from pathlib import Path

import modal

app = modal.App("llm-batch-inference-demo")

MODEL_ID = "Qwen/Qwen3-30B-A3B-Instruct-2507-FP8"

VLLM_CACHE_VOL: modal.Volume = modal.Volume.from_name(
    "vllm-cache", create_if_missing=True
)
HF_CACHE_VOL: modal.Volume = modal.Volume.from_name(
    "huggingface-cache", create_if_missing=True
)

VLLM_IMAGE: modal.Image = (
    modal.Image.debian_slim(python_version="3.11")
    .uv_pip_install("huggingface_hub[hf_xet]", "hf_transfer", "aiohttp")
    .uv_pip_install("vllm==0.11.0", extra_options="--torch-backend=cu128")
    .env({"HF_XET_HIGH_PERFORMANCE": "1", "HF_HUB_ENABLE_HF_TRANSFER": "1"})
)

HTTP_PROXY_IMAGE: modal.Image = modal.Image.debian_slim(
    python_version="3.11"
).uv_pip_install("fastapi[standard]")


def wait_for_port(process, port: int):
    while True:
        try:
            with socket.create_connection(("localhost", port), timeout=1):
                break
        except (ConnectionRefusedError, OSError):
            if process.poll() is not None:
                raise Exception(
                    f"Process {process.pid} exited with code {process.returncode}"
                )


@app.cls(
    image=VLLM_IMAGE,
    startup_timeout=30 * 60,
    gpu="H100:1",
    scaledown_window=15 * 60,
    memory=4096,  # MiB
    volumes={
        "/root/.cache/vllm": VLLM_CACHE_VOL,
        "/root/.cache/huggingface": HF_CACHE_VOL,
    },
    secrets=[modal.Secret.from_name("huggingface-secret")],
    timeout=15 * 60,
)
@modal.concurrent(max_inputs=100)
class VLLM:
    @modal.enter()
    async def enter(self):
        import aiohttp

        server_config = {
            "host": "0.0.0.0",
            "port": 8000,
            "served-model-name": "llm",
            "enable-prefix-caching": "",
            "async-scheduling": "",
            "uvicorn-log-level=info": "",
            "disable-log-requests": "",
            "disable-uvicorn-access-log": "",
        }

        args_string = " ".join([f"--{k} {v}" for k, v in server_config.items()])
        cmd = f"vllm serve {MODEL_ID} {args_string}"
        print(f"running: {cmd}")

        self.serve_process = subprocess.Popen(cmd, shell=True)
        wait_for_port(self.serve_process, 8000)

        timeout = aiohttp.ClientTimeout(total=600)
        connector = aiohttp.TCPConnector(limit=400)
        self.client = aiohttp.ClientSession(
            base_url="http://localhost:8000", timeout=timeout, connector=connector
        )

    @modal.method()
    async def async_generate(self, payload: dict):
        start = time.perf_counter()
        response = await self.client.post("/v1/chat/completions", json=payload)
        response_json = await response.json()
        end = time.perf_counter()
        print(
            f"inference time: {end - start} seconds, "
            f"{response_json['usage']['prompt_tokens']} prompt tokens, "
            f"{response_json['usage']['completion_tokens']} completion tokens"
        )

        # Optional: also store result back in DB here
        return response_json

    @modal.exit()
    def exit(self):
        self.serve_process.terminate()


@app.function(image=HTTP_PROXY_IMAGE, min_containers=3)
@modal.asgi_app()
@modal.concurrent(max_inputs=20)
def api():
    from fastapi import FastAPI

    web_app = FastAPI()

    @web_app.post("/submit")
    def chat_completions(request: dict):
        handle = VLLM().async_generate.spawn(request)
        return {"function_call_id": handle.object_id}

    @web_app.get("/check/{function_call_id}")
    def check(function_call_id: str):
        handle = modal.FunctionCall.from_id(function_call_id)
        print(f"checking function call {function_call_id}")
        try:
            result = handle.get(timeout=0)
            print(f"result: {result}")
            return result
        except modal.exception.OutputExpiredError:
            return {"status": "expired"}
        except TimeoutError:
            return {"status": "pending"}
        except Exception as e:
            return {"status": "error", "error": repr(e)}

    return web_app

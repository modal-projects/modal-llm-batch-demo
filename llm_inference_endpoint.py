import socket
import subprocess
import time
from pathlib import Path

import modal

HOSTNAME = "0.0.0.0"
PUBLIC_PORT = 8000
MINUTES = 60    # in second units
GiB = 1024      # in MiB units
MAX_TOKENS = 3000  # depends on use case

app = modal.App("llm-batch-inference-demo")

here = Path(__file__).parent

MODEL_ID = "Qwen/Qwen3-30B-A3B-Instruct-2507-FP8"
# MODEL_ID = "Qwen/Qwen3-4B-Instruct-2507-FP8" # For Testing

volume = modal.Volume.from_name("demo-volume", create_if_missing=True)
VOLUME_PATH = Path("/vol")
MODELS_PATH = VOLUME_PATH / "models"

VLLM_PYTHON_BINARY = "/usr/bin/python3"

vllm_image = (
    modal.Image.from_registry(
        "vllm/vllm-openai:v0.11.0",
        add_python="3.13",
    ).uv_pip_install(
        "hf-transfer==0.1.9", "grpclib", "typer", "torch==2.9.0",
        "httpx==0.28.1", "fastapi[standard]==0.116.1",
    ).env(
        {
            "HF_HOME": str(MODELS_PATH),
            "HF_HUB_ENABLE_HF_TRANSFER": "1",
            "VLLM_SKIP_P2P_CHECK": "1",
        },
    )
    .dockerfile_commands(
        [
            "RUN echo '{%- for message in messages %}{{- message.content }}"
            "{%- endfor %}' > /home/no-system-prompt.jinja",
            "ENTRYPOINT []",
        ],
    )
)

with vllm_image.imports():
    import httpx

def wait_for_port(process, port: int):
    while True:
        try:
            with socket.create_connection((HOSTNAME, port), timeout=1):
                break
        except (ConnectionRefusedError, OSError):
            if process.poll() is not None:
                raise Exception(f"Process {process.pid} exited with code {process.returncode}")

@app.cls(
    image=vllm_image,
    startup_timeout=30 * MINUTES,
    gpu="H100:1",
    scaledown_window=15 * MINUTES,
    memory=4 * GiB,
    volumes={VOLUME_PATH: volume},
    secrets=[modal.Secret.from_name("huggingface-secret")],
)
@modal.concurrent(target_inputs=8, max_inputs=10)
class VLLM():
    @modal.enter()
    def enter(self):

        server_config = {
            "host": HOSTNAME,
            "port": PUBLIC_PORT,
            "enable-prefix-caching": "", 
            "async-scheduling": "",
            "uvicorn-log-level=info": "",
        }

        args_string = " ".join([f"--{k} {v}" for k, v in server_config.items()])
        cmd = f"vllm serve {MODEL_ID} {args_string}"
        print(f"running: {cmd}")

        self.serve_process = subprocess.Popen(cmd, shell=True)
        time.sleep(1)
        wait_for_port(self.serve_process, PUBLIC_PORT)

        self.url = f"http://{HOSTNAME}:{PUBLIC_PORT}/v1/chat/completions"

    @modal.method()
    def bench(self, max_concurrency, sampling_kwargs, dataset_kwargs, chat_completions_api=False):
        return self._bench(max_concurrency, sampling_kwargs, dataset_kwargs, chat_completions_api)

    async def fetch(self, client, payload):
        prompt = payload["prompt"]
        try:
            response = await client.post(self.url, json=payload)
            if response.status_code != 200:
                raise Exception(f"Response Error: {response.status_code}: {response.text}")
            text_output = response.json().get("choices", [{}])[0].get("text", "")
            return {"prompt": prompt, "output": text_output}

        except Exception as e:
            return {"prompt": prompt, "output": str(e)}


    @modal.method()
    async def generate(self, prompt):
        payload = {
            "model": MODEL_ID,
            "messages": [
                {"role": "system", "content": "You are a helpful assistant."},
                {"role": "user", "content": prompt}
            ],
            "prompt": prompt,
            "max_tokens": MAX_TOKENS,
            "temperature": 0.7,
        }

        async with httpx.AsyncClient(timeout=600) as client:
            try:
                response = await client.post(self.url, json=payload)
                if response.status_code != 200:
                    raise Exception(f"Response Error: {response.status_code}: {response.text}")
                message = response.json().get("choices")[0].get("message")
                return {"prompt": prompt, "output": message}
            except Exception as e:
                return {"prompt": prompt, "output": f"error: {e}"}

            output = await self.fetch(client, payload)

        return output


    @modal.exit()
    def exit(self):
        self.serve_process.terminate()



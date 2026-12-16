"""One-command serverless HTTPS + WSS deployment on Modal (sleeps to $0 when idle)."""

from __future__ import annotations

import os
import modal

app = modal.App("twilio-clinic-voice-agent")

image = (
    modal.Image.debian_slim(python_version="3.12")
    .pip_install("fastapi>=0.115.0", "uvicorn[standard]>=0.32.0", "httpx>=0.27.0", "python-dotenv>=1.0.0", "PyJWT>=2.9.0", "python-multipart>=0.0.9")
    .add_local_dir("app", remote_path="/root/app")
)

vol = modal.Volume.from_name("twilio-clinic-hotline-data", create_if_missing=True)


@app.function(
    image=image,
    volumes={"/data": vol},
    secrets=[
        modal.Secret.from_name("twilio-hotline-secrets"),
        modal.Secret.from_name("twilio-creds"),
        modal.Secret.from_name("elevenlabs-creds"),
        modal.Secret.from_name("gemini-creds"),
    ],
    min_containers=0,
    max_containers=1,
    scaledown_window=300,
)
@modal.concurrent(max_inputs=100)
@modal.asgi_app()
def web():
    os.environ["DB_PATH"] = "/data/clinic_hotline.db"
    from app.main import app as fastapi_app

    return fastapi_app

"""Read API keys from the environment or the .env file."""
import os
from pathlib import Path

ROOT = Path(__file__).parent


def read_key(name):
    value = os.environ.get(name, "")
    env = ROOT / ".env"
    if not value and env.exists():
        for line in env.read_text(encoding="utf-8-sig").splitlines():
            if line.strip().startswith(name + "="):
                value = line.split("=", 1)[1].strip().strip("\"'")
    return value

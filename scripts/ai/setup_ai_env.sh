#!/usr/bin/env bash
# Create a dedicated AI virtual environment and install MONAI/PyTorch dependencies.
# Run from anywhere:
#   ./scripts/ai/setup_ai_env.sh                 # default: cuda121
#   ./scripts/ai/setup_ai_env.sh --torch cpu
#   ./scripts/ai/setup_ai_env.sh --torch skip
#   ./scripts/ai/setup_ai_env.sh --torch cuda121 --with-totalsegmentator
set -euo pipefail
ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"
cd "$ROOT"
echo "=== MedView AI environment setup ==="
python3 scripts/ai/setup_ai_env.py --venv .venv-ai --torch "${TORCH:-cuda121}" "$@"
echo
echo "Activate with: source .venv-ai/bin/activate"
echo "Check GPU:     python scripts/ai/check_gpu.py"
echo "Start service: python scripts/ai/start_ai_service.py --host 127.0.0.1 --port 8765"

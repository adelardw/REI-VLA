"""Explicit, opt-in download of one original model at the recorded revision."""

import argparse
import os

from huggingface_hub import snapshot_download

from study import trials

parser = argparse.ArgumentParser()
parser.add_argument('backbone', choices=['smol', 'qwen', 'pali'])
args = parser.parse_args()
c = trials[f'libero-joint/{args.backbone}/dense/401-pi05-state']
snapshot_download(
    c['model'],
    revision=c['revision'],
    cache_dir=os.environ['MODEL_HUB'],
    allow_patterns=['*.json', '*.model', '*.txt', '*.safetensors', '*.jinja', '*.tiktoken'],
)

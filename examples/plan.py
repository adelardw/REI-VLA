"""Run from the repository root with python -m examples.plan IMAGE INSTRUCTION."""
import argparse
import torch
from PIL import Image
from transformers import AutoModelForImageTextToText, AutoProcessor
from examples.policy import plan
from vla_rei0 import VLARei0

if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('image')
    parser.add_argument('instruction')
    parser.add_argument('--model', default='HuggingFaceTB/SmolVLM2-500M-Video-Instruct')
    parser.add_argument('--device', default='cpu')
    args = parser.parse_args()
    processor = AutoProcessor.from_pretrained(args.model)
    vlm = AutoModelForImageTextToText.from_pretrained(args.model, attn_implementation='sdpa')
    policy = VLARei0.from_vlm(vlm.to(args.device), dict(r=8, alpha=8)).eval()
    image = Image.open(args.image).convert('RGB')
    print(plan(policy, processor, image, args.instruction))

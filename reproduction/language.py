"""Greedy text preservation on the same ten validation frames as the Qwen experiment."""

import csv
import json

import numpy as np
import torch
from PIL import Image


def first_action(instruction):
    return (
        'Robot instruction: '
        + str(instruction)
        + '\nWhat should the robot do first? Answer in one short sentence.'
    )


def qwen_inputs(processor, images, questions):
    text = [
        '<|im_start|>user\n<|vision_start|><|image_pad|><|vision_end|>'
        + q
        + '<|im_end|>\n<|im_start|>assistant\n'
        for q in questions
    ]
    return processor(
        images=[im.resize((224, 224)) for im in images],
        text=text,
        padding=True,
        return_tensors='pt',
    )


def prompt(policy, processor, image, question):
    if policy.kind == 'qwen3_vl':
        return qwen_inputs(processor, [image], [question])
    if policy.kind == 'paligemma':
        return processor(images=image, text='<image>answer en ' + question, return_tensors='pt')
    messages = [
        {'role': 'user', 'content': [{'type': 'image'}, {'type': 'text', 'text': question}]}
    ]
    text = processor.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
    return processor(images=[[image]], text=[text], return_tensors='pt')


def generate(policy, inputs):
    first = []

    def capture(ids, scores):
        if not first:
            first.append(scores.clone().float())
        return scores

    tokens = policy.generate_text(
        inputs, use_lora=False, do_sample=False, max_new_tokens=40, logits_processor=[capture]
    )
    return tokens[0].tolist(), first[0]


@torch.inference_mode()
def compare(policy, processor, folder):
    device = policy.vel_head.weight.device
    with np.load('full/libero-joint-loss.npz', allow_pickle=False) as data:
        images, prompts = data['images'], data['prompts']
    held_out = list(prompts[1::2])
    unique = list(dict.fromkeys(held_out))
    chosen = [
        1 + 2 * held_out.index(unique[i]) for i in np.linspace(0, len(unique) - 1, 10, dtype=int)
    ]
    if policy.kind == 'qwen3_vl':
        action_text(policy, processor, folder, images, prompts, chosen)
    reverse = policy.merged_for_inference(reverse_lora=True)
    records = []
    with torch.autocast(device.type, dtype=torch.bfloat16):
        for label in ('First action', 'Scene description'):
            for i in chosen:
                question = (
                    first_action(prompts[i])
                    if label == 'First action'
                    else 'Describe the objects in this scene in one short sentence.'
                )
                inputs = prompt(policy, processor, Image.fromarray(images[i]), question).to(device)
                a, logits = generate(policy, inputs)
                b, other = generate(reverse, inputs)
                kl = (logits.softmax(-1) * (logits.log_softmax(-1) - other.log_softmax(-1))).sum()
                records.append(
                    {
                        'index': i,
                        'question': label,
                        'exact': a == b,
                        'first': a[0] == b[0],
                        'kl': kl.item(),
                        'mae': (logits - other).abs().mean().item(),
                        'base': processor.tokenizer.decode(a, skip_special_tokens=True),
                        'reverse': processor.tokenizer.decode(b, skip_special_tokens=True),
                    }
                )
    with (folder / 'reverse-lora.csv').open('w', newline='') as stream:
        writer = csv.DictWriter(stream, records[0].keys())
        writer.writeheader()
        writer.writerows(records)
    return {
        'questions': len(records),
        'exact': sum(r['exact'] for r in records),
        'first': sum(r['first'] for r in records),
    }


@torch.inference_mode()
def action_text(policy, processor, folder, images, prompts, chosen):
    """Use the original batch size of two to compare action projections during text decoding."""
    merged = policy.merged_for_inference()
    rows = []
    device = policy.vel_head.weight.device
    with torch.autocast(device.type, dtype=torch.bfloat16):
        for pos in range(0, len(chosen), 2):
            indices = chosen[pos : pos + 2]
            batch = [{'index': i, 'instruction': str(prompts[i])} for i in indices]
            questions = [first_action(prompts[i]) for i in indices]
            inputs = qwen_inputs(
                processor, [Image.fromarray(images[i]) for i in indices], questions
            )
            inputs = inputs.to(device)
            for name, model, use in [
                ('base', merged, False),
                ('merged', merged, True),
                ('lora', policy, True),
            ]:
                tokens = model.generate_text(
                    inputs, use_lora=use, do_sample=False, max_new_tokens=40
                )
                for row, ids in zip(batch, tokens, strict=True):
                    row[name] = processor.tokenizer.decode(ids, skip_special_tokens=True)
                    row[name + '_first'] = int(ids[0])
                    row[name + '_end'] = bool((ids == processor.tokenizer.eos_token_id).any())
            rows.extend(batch)
    (folder / 'action-text.json').write_text(json.dumps(rows, ensure_ascii=False, indent=2) + '\n')

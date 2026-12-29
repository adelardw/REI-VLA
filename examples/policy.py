"""One observation, one training step and optional text planning. No robot I/O."""
import torch
from torch.nn import functional as F
from PIL import Image


def prepare_inputs(policy, processor, image, instruction):
    """Package one RGB image and the task instruction for the policy."""
    if policy.kind == 'qwen3_vl':
        image = image.resize((224, 224), Image.Resampling.BILINEAR)
        prefix = '<|vision_start|><|image_pad|><|vision_end|>'
        inputs = processor(images=[image], text=[prefix + instruction], return_tensors='pt')
        pad = max(0, 96 - inputs.input_ids.shape[1])
        for key in ('input_ids', 'attention_mask', 'token_type_ids', 'mm_token_type_ids'):
            if key in inputs:
                value = processor.tokenizer.pad_token_id if key == 'input_ids' else 0
                inputs[key] = F.pad(inputs[key], (pad, 0), value=value)
    elif policy.kind == 'paligemma':
        inputs = processor(images=[image], text=['<image>' + instruction],
                           return_tensors='pt', padding='max_length', max_length=320)
    else:
        processor.image_processor.do_image_splitting = False
        processor.image_processor.size = {'longest_edge': 512}
        inputs = processor(images=[[image]], text=['<image> ' + instruction],
                           return_tensors='pt', padding='max_length', max_length=128)
    return inputs.to(policy.vel_head.weight.device)


# Keep the original example import working.
action_prompt = prepare_inputs


def plan(policy, processor, image, instruction):
    question = (instruction + '\nWhich object is the target? Give one visible cue '
                'and the next subgoal in one short sentence.')
    if policy.kind == 'paligemma':
        inputs = processor(images=image, text='<image>answer en ' + question, return_tensors='pt')
    else:
        messages = [{'role': 'user', 'content': [{'type': 'image'},
                                                  {'type': 'text', 'text': question}]}]
        prompt = processor.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
        inputs = processor(images=[image], text=[prompt], return_tensors='pt')
    ids = policy.generate_text(inputs.to(policy.vel_head.weight.device),
                               max_new_tokens=48, do_sample=False)
    return processor.batch_decode(ids, skip_special_tokens=True)[0].strip()


def train_step(policy, optimizer, inputs, state, actions):
    # Feed normalized states [B, S] and normalized action chunks [B, H, A].
    policy.train()
    optimizer.zero_grad(set_to_none=True)
    if state.ndim == 2:
        state = state[:, None]
    velocity, target = policy.velocity(actions, state, inputs)
    loss = F.mse_loss(velocity.float(), target.float())
    loss.backward()
    torch.nn.utils.clip_grad_norm_(policy.parameters(), 1.0, error_if_nonfinite=True)
    optimizer.step()
    return loss.item()


def save_adapter(policy, path):
    weights = {k: p.detach().cpu() for k, p in policy.named_parameters() if p.requires_grad}
    torch.save(weights, path)


def load_adapter(policy, path):
    weights = torch.load(path, map_location='cpu', weights_only=True)
    weights = weights.get('weights', weights)
    expected = {k: p for k, p in policy.named_parameters() if p.requires_grad}
    if expected.keys() != weights.keys():
        raise ValueError('Adapter keys differ. Check the backbone and policy configuration.')
    for name, p in expected.items():
        if p.shape != weights[name].shape:
            raise ValueError(f'Unexpected shape for {name}')
    policy.load_state_dict(weights, strict=False)

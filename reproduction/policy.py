import numpy as np


def state_from_obs(obs):
    quaternion = np.asarray(obs['robot0_eef_quat'])
    scalar = np.clip(quaternion[3], -1.0, 1.0)
    denom = np.sqrt(max(1.0 - scalar * scalar, 0.0))
    vec = quaternion[:3] * (2 * np.arccos(scalar) / denom) if denom > 1e-10 else np.zeros(3)
    return np.concatenate((obs['robot0_eef_pos'], vec, obs['robot0_gripper_qpos'])).astype(
        np.float32
    )


def make_env(root, task):
    from libero.libero.envs import OffScreenRenderEnv

    return OffScreenRenderEnv(
        bddl_file_name=str(root / task['bddl']), camera_heights=256, camera_widths=256
    )


def reset_env(env, start, seed):
    env.seed(seed)
    env.reset()
    obs = env.set_init_state(start)
    for _ in range(10):
        obs, _, _, _ = env.step([0, 0, 0, 0, 0, 0, -1])
    assert not env.check_success()
    return obs


def inputs_for(policy, proc, images, texts, device):
    if policy.kind == 'smolvlm':
        batch = proc(
            images=[[im] for im in images],
            text=['<image> ' + s for s in texts],
            return_tensors='pt',
            padding='max_length',
            max_length=128,
        )
    elif policy.kind == 'paligemma':
        batch = proc(
            images=images,
            text=['<image>' + s for s in texts],
            return_tensors='pt',
            padding='max_length',
            max_length=320,
        )
    else:
        raise ValueError(policy.kind)
    return batch.to(device)

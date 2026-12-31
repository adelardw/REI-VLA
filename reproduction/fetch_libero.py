import hashlib
import json
import subprocess
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

manifest = json.loads(Path('sources.json').read_text())
rev = 'e5907374380b8f96511957e6ba5582be52a1e179'
assert manifest['sha'] == rev


def fetch(row):
    name = row['rfilename']
    if (
        name.split('/')[0] not in ('libero_goal', 'libero_10', 'libero_object', 'libero_spatial')
        or not name.endswith(('.json', '.parquet', '.mp4'))
        or 'wrist' in name
    ):
        return
    assert '..' not in Path(name).parts
    p = Path('libero') / name
    p.parent.mkdir(parents=True, exist_ok=True)
    tmp = p.with_suffix(p.suffix + '.part')
    if not p.exists():
        url = f'https://huggingface.co/datasets/nvidia/LIBERO_LeRobot_v3/resolve/{rev}/{name}'
        subprocess.run(
            [
                'curl',
                '-fsSL',
                '--retry',
                '3',
                '--max-filesize',
                str(row['size']),
                '--max-time',
                '360',
                url,
                '-o',
                str(tmp),
            ],
            check=True,
        )
    src = p if p.exists() else tmp
    assert src.stat().st_size == row['size'], name
    if 'lfs' in row:
        with src.open('rb') as f:
            assert hashlib.file_digest(f, 'sha256').hexdigest() == row['lfs']['sha256']
    else:
        assert (
            hashlib.sha1(f'blob {row["size"]}\0'.encode() + src.read_bytes()).hexdigest()
            == row['blobId']
        )
    if src == tmp:
        tmp.replace(p)
    print('OK', name, flush=True)


if __name__ == '__main__':
    with ThreadPoolExecutor(4) as pool:
        list(pool.map(fetch, manifest['siblings']))

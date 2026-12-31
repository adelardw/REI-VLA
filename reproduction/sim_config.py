"""Write a project-local LIBERO config without prompting or touching ~/.libero."""

import os
from pathlib import Path

import yaml

root = Path(os.environ.get('LIBERO_ROOT', 'local/LIBERO')).resolve() / 'libero/libero'
if not (root / 'init_files').is_dir():
    raise SystemExit(
        'Point LIBERO_ROOT at the pinned LIBERO checkout described in reproduction/README.md'
    )
config = Path(os.environ['LIBERO_CONFIG_PATH'])
config.mkdir(exist_ok=True, parents=True)
paths = {
    'benchmark_root': root,
    'bddl_files': root / 'bddl_files',
    'init_states': root / 'init_files',
    'datasets': Path('libero').resolve(),
    'assets': root / 'assets',
}
(config / 'config.yaml').write_text(yaml.safe_dump({k: str(p) for k, p in paths.items()}))

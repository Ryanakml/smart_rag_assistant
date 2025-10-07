import yaml
from pathlib import Path
from functools import lru_cache

CONFIG_PATH = Path(__file__).resolve().parents[2] / 'configs' / 'config.yaml'

@lru_cache(maxsize=1)
def load_config(path: Path = CONFIG_PATH) -> dict:
    with open(path, 'r') as f:
        return yaml.safe_load(f)

if __name__ == '__main__':
    print(load_config())

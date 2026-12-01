"""Configuration loader reading config.yaml with typed dataclasses."""
from pathlib import Path
from typing import Any, Dict, List, Optional
import yaml

CONFIG_PATH = Path("config.yaml")

def load_yaml_config(path: Optional[Path] = None) -> Dict[str, Any]:
    cfg_path = path or CONFIG_PATH
    if not cfg_path.exists():
        raise FileNotFoundError(f"Configuration file not found: {cfg_path}")
    with open(cfg_path, "r", encoding="utf-8") as f:
        data = yaml.safe_load(f)
    return data or {}

app_config = load_yaml_config()

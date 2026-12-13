import yaml
import os
from typing import Optional

_REPO_CONFIG_DIR = os.path.abspath(os.path.join(os.path.dirname(__file__), '../../config'))
CONFIG_PATH = os.path.join(_REPO_CONFIG_DIR, 'settings.yaml')


def _resolve_config_path(filename: str, env_var: Optional[str] = None) -> str:
    """
    Resolve config path with explicit precedence:
    1. Environment variable override (if set and exists)
    2. Current working directory config/<filename> (supports Lambda /tmp/config)
    3. Repository-relative config/<filename>
    """
    if env_var:
        env_path = os.environ.get(env_var)
        if env_path and os.path.exists(env_path):
            return env_path

    cwd_path = os.path.join(os.getcwd(), 'config', filename)
    if os.path.exists(cwd_path):
        return cwd_path

    return os.path.join(_REPO_CONFIG_DIR, filename)


def load_config():
    """Loads the main YAML configuration file (config/settings.yaml)."""
    path = _resolve_config_path('settings.yaml', env_var='PAPER_TRADER_CONFIG')
    if not os.path.exists(path):
        raise FileNotFoundError(f"Config file not found at {path}")

    with open(path, 'r') as f:
        config = yaml.safe_load(f)

    # Honor explicit env override for disabling daily retraining in stateless environments
    if os.environ.get('PAPER_TRADER_DISABLE_RETRAIN', '').lower() in ('1', 'true', 'yes'):
        config.setdefault('model', {})['retrain_daily'] = False

    return config


def load_momentum_config() -> dict:
    """Loads config/momentum_config.yaml if present, returning an empty dict otherwise."""
    path = _resolve_config_path('momentum_config.yaml')
    if not os.path.exists(path):
        return {}
    with open(path, 'r') as f:
        return yaml.safe_load(f) or {}

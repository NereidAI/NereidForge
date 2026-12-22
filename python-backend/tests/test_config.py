# Copyright (C) 2026 NereidAI
# SPDX-License-Identifier: Apache-2.0

"""Lock in config loading behaviour that regressed once already.

Regression history: NEREIDFORGE_* env vars silently stopped applying (load_config
only read the rendered /etc/nereidforge/config.yaml), so run-dev.sh's
NEREIDFORGE_AUTH_JWT_SECRET was ignored and login in dev 500'd with
"HMAC key must not be empty". These tests pin the contract:
  1. env overrides file values, 2. rendered yaml path works with complete data.
"""

from pathlib import Path

import pytest

from app.core.config import load_config


@pytest.fixture
def rendered(tmp_path: Path) -> Path:
    p = tmp_path / "config.yaml"
    # Minimal rendered config with explicit keys that environment variables can override.
    p.write_text(
        "auth:\n"
        "  jwt_secret: ''\n"
        "  enabled: false\n"
        "database:\n"
        "  password: pytest-database-password\n"
        "storage:\n"
        "  s3_access_key: pytest-storage-access-key\n"
        "  s3_secret_key: pytest-storage-secret-key\n"
        "  upload_max_files: 200\n"
        "  upload_max_bytes: 1073741824\n"
    )
    return p


def test_env_override_wins_over_rendered_file(rendered: Path, monkeypatch):
    """env NEREIDFORGE_* must override the rendered config values."""
    monkeypatch.setenv("NEREIDFORGE_AUTH_ENABLED", "true")
    monkeypatch.setenv("NEREIDFORGE_AUTH_JWT_SECRET", "pytest-only-jwt-signing-key-0123456789abcdef0123456789abcdef")
    monkeypatch.setenv("NEREIDFORGE_ENV", "dev")

    cfg = load_config(rendered)

    assert cfg.auth.enabled is True
    assert cfg.auth.jwt_secret == "pytest-only-jwt-signing-key-0123456789abcdef0123456789abcdef"


def test_upload_limits_env_override(rendered: Path, monkeypatch):
    """Dataset upload limits must be tunable without rebuilding the backend."""
    monkeypatch.setenv("NEREIDFORGE_STORAGE_UPLOAD_MAX_FILES", "350")
    monkeypatch.setenv("NEREIDFORGE_STORAGE_UPLOAD_MAX_BYTES", "2147483648")

    cfg = load_config(rendered)

    assert cfg.storage.upload_max_files == 350
    assert cfg.storage.upload_max_bytes == 2147483648


def test_rpc_worker_namespaces_validate_without_import_cycle(tmp_path: Path):
    """Non-empty rpc_worker_namespaces must load in a fresh interpreter.

    The validator used to import app.services.serving, whose package __init__
    imports clients that import app.core.config, so a live config with an
    enabled Worker namespace crashed every API/Worker startup.
    """
    import os
    import subprocess
    import sys

    config_path = tmp_path / "config.yaml"
    config_path.write_text(
        "auth:\n"
        "  jwt_secret: ''\n"
        "  enabled: false\n"
        "database:\n"
        "  password: pytest-database-password\n"
        "storage:\n"
        "  s3_access_key: pytest-storage-access-key\n"
        "  s3_secret_key: pytest-storage-secret-key\n"
        "serving:\n"
        "  rpc_worker_namespaces:\n"
        "    - llm-serving\n"
        "    - llm-serving\n"
    )
    backend_dir = Path(__file__).resolve().parents[1]
    env = dict(os.environ)
    env["PYTHONPATH"] = str(backend_dir)
    script = (
        "from pathlib import Path; "
        "from app.core.config import load_config; "
        f"cfg = load_config(Path({str(config_path)!r})); "
        "assert cfg.serving.rpc_worker_namespaces == ['llm-serving']"
    )
    completed = subprocess.run(
        [sys.executable, "-c", script],
        cwd=backend_dir,
        env=env,
        capture_output=True,
        text=True,
        timeout=60,
    )
    assert completed.returncode == 0, completed.stderr


def test_rpc_worker_namespaces_reject_invalid_names(rendered: Path):
    """Namespace allowlist entries must be DNS labels, not arbitrary strings."""
    from app.core.config import ServingConfig

    with pytest.raises(ValueError):
        ServingConfig(rpc_worker_namespaces=["Bad.Namespace"])

    with pytest.raises(ValueError):
        ServingConfig(rpc_worker_namespaces=[""])

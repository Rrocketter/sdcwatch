"""The container image is built in CI but never pushed. Checks the files on CPU, without Docker.

The image itself is built and self-tested by .github/workflows/container.yml.
"""
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


def test_dockerfile_installs_sdcwatch_with_nvml_and_runs_as_non_root():
    text = (ROOT / "Dockerfile").read_text()
    assert 'pip install --no-cache-dir ".[nvml]"' in text
    assert "gcc" in text  # Triton compiles its launcher at run time
    assert "\nUSER sdcwatch\n" in text
    assert 'ENTRYPOINT ["sdcwatch"]' in text
    for f in ("pyproject.toml", "README.md", "LICENSE", "NOTICE", "sdcwatch"):
        assert f in text  # everything the package build needs is copied in
    assert 'nvml = ["nvidia-ml-py"]' in (ROOT / "pyproject.toml").read_text()


def test_container_workflow_builds_but_never_pushes():
    text = (ROOT / ".github" / "workflows" / "container.yml").read_text()
    assert "push: false" in text and "push: true" not in text
    assert "login-action" not in text and "packages: write" not in text and "ghcr.io" not in text
    assert "permissions:\n  contents: read" in text
    assert "selftest" in text

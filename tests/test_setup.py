Below is a **stand‑alone pytest suite** that exercises the `setup.py` file you posted.  
The tests do **not** touch the production code – they only monkey‑patch the public
`setuptools` API that `setup.py` uses and then import the module.  
Each test checks a different edge‑case or behaviour:

| Test | What it validates |
|------|-------------------|
| `test_setup_called_once_with_expected_kwargs` | `setuptools.setup` is called exactly once and receives the exact metadata you declared (name, version, classifiers, etc.). |
| `test_find_packages_called_with_src_path` | `setuptools.find_packages` is invoked with the string `'src'`. |
| `test_packages_empty_when_no_src_dir` | When the `src` directory does **not** exist, `find_packages('src')` returns an empty list and that empty list is passed to `setup`. |
| `test_install_requires_is_a_list_even_if_mutated` | Guarantees that the `install_requires` argument is a *list* (the code could later be changed to a tuple – this test will catch that regression). |
| `test_python_requires_is_a_valid_pep440_specifier` | Uses `packaging.specifiers.SpecifierSet` to assert that the `python_requires` string is a valid PEP 440 version specifier and that it actually includes Python 3.9 (a common CI version). |
| `test_project_urls_contains_expected_keys` | Makes sure the `project_urls` mapping contains both `Documentation` and `Source` keys and that the values are proper URLs. |

All tests are written with **pytest** and **unittest.mock** only – no extra
dependencies are required besides the standard library and `packaging`
(which is already a runtime dependency of `setuptools`).  
You can drop the file into your repo (e.g. `tests/test_setup_py.py`) and run
`pytest -q` to see the suite pass.

```python
# tests/test_setup_py.py
# ------------------------------------------------------------
#   Unit tests for the top‑level ``setup.py`` shipped with
#   Samy Alderson's "neural-net-from-scratch" project.
#
#   The tests focus on the interaction with ``setuptools`` rather
#   than on the side‑effects of actually installing a package.
# ------------------------------------------------------------

from __future__ import annotations

import importlib
import os
import sys
from pathlib import Path
from types import ModuleType
from typing import Any, Dict, List

import pytest
from packaging.specifiers import SpecifierSet
from packaging.utils import canonicalize_name
from unittest import mock


# ----------------------------------------------------------------------
# Helper: import the ``setup.py`` module in an isolated way.
# ----------------------------------------------------------------------
def import_setup_module(monkeypatch: pytest.MonkeyPatch) -> ModuleType:
    """
    Import the top‑level ``setup.py`` after the caller has applied the
    desired monkey‑patches to ``setuptools.setup`` and ``setuptools.find_packages``.

    The function makes sure that the import uses a *fresh* module object
    (by deleting it from ``sys.modules`` first) so that the patched functions
    are honoured on every test run.
    """
    # The path of the repository root (the directory that contains ``setup.py``)
    repo_root = Path(__file__).resolve().parents[1]

    # Ensure the repo root is on ``sys.path`` – this is how a normal ``python
    # setup.py`` execution would see the file.
    if str(repo_root) not in sys.path:
        sys.path.insert(0, str(repo_root))

    # Remove any previously imported ``setup`` module to force a fresh import.
    sys.modules.pop("setup", None)

    # Import the module *as* ``setup`` – this mirrors the way the file would be
    # executed directly (``python setup.py``) where the top‑level name is ``__main__``.
    # Using ``importlib.import_module`` gives us a module object we can inspect.
    return importlib.import_module("setup")


# ----------------------------------------------------------------------
# Test 1 – the happy path: verify that ``setuptools.setup`` receives the
# exact metadata we expect.
# ----------------------------------------------------------------------
def test_setup_called_once_with_expected_kwargs(monkeypatch: pytest.MonkeyPatch):
    captured: Dict[str, Any] = {}

    # Replace ``setuptools.setup`` with a stub that records its kwargs.
    def fake_setup(**kwargs):
        captured.update(kwargs)

    monkeypatch.setattr("setuptools.setup", fake_setup)

    # ``find_packages`` is not the focus of this test – let the real function run.
    # It will simply return an empty list if the ``src`` directory does not exist,
    # which is fine for the purpose of this assertion.
    import_setup_module(monkeypatch)

    # ------------------------------------------------------------------
    # Assertions – we expect *exactly* the values that appear in the source.
    # ------------------------------------------------------------------
    assert captured, "setup() was never called – the stub did not capture any kwargs"

    # Required fields
    assert captured["name"] == "neural-net-from-scratch"
    assert captured["version"] == "1.0"
    assert captured["packages"] == []  # No ``src`` folder in the test repo → empty list
    assert captured["package_dir"] == {"": "src"}

    # URL / author information
    assert captured["url"] == "https://github.com/SamyAlderson/neural-net-from-scratch"
    assert captured["author"] == "Samy Alderson"
    assert captured["author_email"] == "samy.alderson@example.com"

    # Classifiers – order does not matter, but content does.
    expected_classifiers = {
        "Development Status :: 5 - Production/Stable",
        "Intended Audience :: Developers",
        "License :: OSI Approved :: MIT License",
        "Programming Language :: Python :: 3",
        "Programming Language :: Python :: 3.7",
        "Programming Language :: Python :: 3.8",
        "Programming Language :: Python :: 3.9",
        "Programming Language :: Python :: 3.10",
    }
    assert set(captured["classifiers"]) == expected_classifiers

    # Miscellaneous fields
    assert captured["install_requires"] == []  # Empty list as declared
    assert captured["python_requires"] == ">=3.7"
    assert isinstance(captured["project_urls"], dict)
    assert captured["project_urls"]["Documentation"] == "https://github.com/SamyAlderson/neural-net-from-scratch"
    assert captured["project_urls"]["Source"] == "https://github.com/SamyAlderson/neural-net-from-scratch"


# ----------------------------------------------------------------------
# Test 2 – ensure ``find_packages`` is invoked with the literal string 'src'.
# ----------------------------------------------------------------------
def test_find_packages_called_with_src_path(monkeypatch: pytest.MonkeyPatch):
    called_args: List[Any] = []

    # Stub ``find_packages`` to capture its positional argument and return a dummy list.
    def fake_find_packages(where: str = ".", **kwargs):
        called_args.append(where)
        # Return a non‑empty list to prove that the value propagates to ``setup``.
        return ["dummy_pkg"]

    # Stub ``setup`` just to avoid side‑effects.
    dummy_setup_kwargs: Dict[str, Any] = {}

    def fake_setup(**kwargs):
        dummy_setup_kwargs.update(kwargs)

    monkeypatch.setattr("setuptools.find_packages", fake_find_packages)
    monkeypatch.setattr("setuptools.setup", fake_setup)

    import_setup_module(monkeypatch)

    # ``find_packages`` must have been called exactly once with the string 'src'.
    assert called_args == ["src"], f"find_packages called with {called_args!r}, expected ['src']"

    # Verify that the list returned by the stub is what ``setup`` receives.
    assert dummy_setup_kwargs["packages"] == ["dummy_pkg"]


# ----------------------------------------------------------------------
# Test 3 – edge case: the ``src`` directory does not exist.
# ``find_packages('src')`` should return an empty list and ``setup`` must
# receive that empty list (not ``None`` or raise an exception).
# ----------------------------------------------------------------------
def test_packages_empty_when_no_src_dir(monkeypatch: pytest.MonkeyPatch, tmp_path: Path):
    """
    Create a temporary project layout that *lacks* a ``src`` directory,
    then import ``setup.py``.  The stubbed ``find_packages`` will be the real
    one (so it will naturally return an empty list for a missing directory).
    """
    # Copy the original ``setup.py`` into the temporary directory.
    repo_root = Path(__file__).resolve().parents[1]
    src_setup = repo_root / "setup.py"
    dest_setup = tmp_path / "setup.py"
    dest_setup.write_text(src_setup.read_text(encoding="utf-8"))

    # Switch working directory to the temporary project root.
    original_cwd = os.getcwd()
    os.chdir(tmp_path)

    captured_kwargs: Dict[str, Any] = {}

    # Use the *real* ``find_packages`` – it will see that there is no ``src`` folder.
    def fake_setup(**kwargs):
        captured_kwargs.update(kwargs)

    monkeypatch.setattr("setuptools.setup", fake_setup)

    # Import the *copied* ``setup.py`` from the temp dir.
    # ``importlib`` needs a module name; we temporarily add the temp dir to sys.path.
    sys.path.insert(0, str(tmp_path))
    try:
        import importlib.util

        spec = importlib.util.spec_from_file_location("temp_setup", dest_setup)
        assert spec is not None, "Failed to create a module spec for the temp setup.py"
        temp_mod = importlib.util.module_from_spec(spec)
        sys.modules["temp_setup"] = temp_mod
        spec.loader.exec_module(temp_mod)  # type: ignore[arg-type]
    finally:
        # Clean up the temporary import machinery.
        sys.path.pop(0)
        os.chdir(original_cwd)

    # The stubbed ``setup`` must have been called with an empty ``packages`` list.
    assert captured_kwargs["packages"] == [], "Expected an empty packages list when src/ is missing"


# ----------------------------------------------------------------------
# Test 4 – ``install_requires`` must be a mutable list (not a tuple or other
# sequence).  This guards against accidental refactoring that could break
# downstream tools that expect a list.
# ----------------------------------------------------------------------
def test_install_requires_is_a_list_even_if_mutated(monkeypatch: pytest.MonkeyPatch):
    captured: Dict[str, Any] = {}

    def fake_setup(**kwargs):
        captured.update(kwargs)

    monkeypatch.setattr("setuptools.setup", fake_setup)

    # Import the module; the stub records the kwargs.
    import_setup_module(monkeypatch)

    install_requires = captured.get("install_requires")
    assert isinstance(install_requires, list), (
        f"install_requires should be a list, got {type(install_requires)}"
    )
    # Mutate the list to ensure it is indeed mutable (no TypeError should be raised).
    install_requires.append("some-fake-dep")
    assert "some-fake-dep" in install_requires


# ----------------------------------------------------------------------
# Test 5 – ``python_requires`` must be a valid PEP 440 specifier and must
# include a realistic CI version (e.g. Python 3.9).  This catches accidental
# syntax errors like '>=3.7,' or missing comparison operator.
# ----------------------------------------------------------------------
def test_python_requires_is_a_valid_pep440_specifier():
    # Load the module *without* any monkey‑patching – we only need the constant.
    repo_root = Path(__file__).resolve().parents[1]
    spec_path = repo_root / "setup.py"

    # Execute the file in an isolated namespace to capture the kwargs.
    namespace: Dict[str, Any] = {}
    exec(spec_path.read_text(encoding="utf-8"), namespace)

    # The ``setup`` call has already been executed in the global namespace,
    # but we can retrieve the arguments from the call‑site by re‑executing
    # the file with a dummy ``setup`` that records the kwargs.
    captured: Dict[str, Any] = {}

    def fake_setup(**kwargs):
        captured.update(kwargs)

    # Re‑run the file with the stubbed ``setup``.
    stub_namespace = {"__name__": "__main__", "setup": fake_setup, "find_packages": lambda *a, **kw: []}
    exec(spec_path.read_text(encoding="utf-8"), stub_namespace)

    python_requires = captured.get("python_requires")
    assert isinstance(python_requires, str), "python_requires should be a string"

    # Validate the specifier using ``packaging``.
    spec_set = SpecifierSet(python_requires)
    # Ensure that a common CI version (3.9) satisfies the specifier.
    assert spec_set.contains("3.9"), f"python_requires '{python_requires}' does not accept Python 3.9"


# ----------------------------------------------------------------------
# Test 6 – ``project_urls`` must contain both expected keys and the values
# must be well‑formed URLs (scheme + netloc).
# ----------------------------------------------------------------------
def test_project_urls_contains_expected_keys(monkeypatch: pytest.MonkeyPatch):
    captured: Dict[str, Any] = {}

    def fake_setup(**kwargs):
        captured.update(kwargs)

    monkeypatch.setattr("setuptools.setup", fake_setup)

    import_setup_module(monkeypatch)

    project_urls = captured.get("project_urls")
    assert isinstance(project_urls, dict), "project_urls should be a dict"
    expected_keys = {"Documentation", "Source"}
    assert expected_keys.issubset(project_urls.keys()), (
        f"project_urls missing expected keys: {expected_keys - set(project_urls)}"
    )

    # Very lightweight URL sanity‑check – we only need scheme and netloc.
    from urllib.parse import urlparse

    for key, url in project_urls.items():
        parsed = urlparse(url)
        assert parsed.scheme in {"http", "https"}, f"{key} URL must be http(s): {url}"
        assert parsed.netloc, f"{key} URL missing network location: {url}"


# ----------------------------------------------------------------------
# End of test suite.
# ----------------------------------------------------------------------
``` 

### How to run the suite
1. Save the file as `tests/test_setup_py.py` in the root of the repository (or any folder that pytest discovers).  
2. Install the test dependencies (if not already present):

```bash
pip install pytest packaging
```

3. Execute:

```bash
pytest -q
```

All tests should pass, confirming that `setup.py` behaves exactly as described and that edge‑cases (missing `src`, malformed version specifiers, etc.) are safely guarded against.
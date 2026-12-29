# Copyright 2020 The Cirq Developers
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     https://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

# ========================== CONTINUOUS NOTEBOOK TESTS ============================================
#
# These tests are run for all of our notebooks against the current branch. It is assumed that
# notebooks will not install cirq in case cirq is on the path. The simple `import cirq` path is the
# main focus and it is executed in a shared virtual environment for the notebooks. Thus, these
# tests ensure that notebooks are still working with the latest version of cirq.

from __future__ import annotations

import importlib.metadata
import os
import tempfile
import textwrap
import time
import warnings
from collections.abc import Iterator

import pytest

from dev_tools import shell_tools
from dev_tools.modules import list_modules
from dev_tools.notebooks import filter_notebooks, list_all_notebooks, REPO_ROOT, rewrite_notebook
from dev_tools.test_utils import only_on_posix

SKIP_NOTEBOOKS = [
    # skipping vendor notebooks where we need to have auth sorted out
    '**/aqt/*.ipynb',
    '**/azure-quantum/*.ipynb',
    '**/ionq/*.ipynb',
    # skipping quantum utility simulation (too large)
    'examples/advanced/*quantum_utility*',
    # tutorials that use QCS and aren't skipped due to one or more cleared output cells
    'docs/tutorials/google/identifying_hardware_changes.ipynb',
    'docs/tutorials/google/echoes.ipynb',
    # temporary: need to fix QVM metrics and device spec
    'docs/tutorials/google/spin_echoes.ipynb',
    'docs/tutorials/google/visualizing_calibration_metrics.ipynb',
]


@pytest.fixture
def require_packages_not_changed() -> Iterator[None]:
    """Verify notebook test does not change packages in the Python test environment.

    Raise AssertionError if the pre-existing set of Python packages changes in any way.
    """
    cirq_packages = {m.name for m in list_modules()}.union(["cirq"])
    packages_before = {
        (d.name, d.version)
        for d in importlib.metadata.distributions()
        if d.name not in cirq_packages
    }
    yield
    packages_after = {
        (d.name, d.version)
        for d in importlib.metadata.distributions()
        if d.name not in cirq_packages
    }
    assert packages_after == packages_before


@pytest.fixture
def env_with_temporary_pip_target() -> Iterator[dict[str, str]]:
    """Set up system environment that tells pip to install packages to a temporary directory.

    Also isolate the run from local pip settings in configuration files or environment.
    """
    with tempfile.TemporaryDirectory(suffix='-notebook-site-packages') as tmpdirname:
        # Note: We need to append tmpdirname to the PYTHONPATH, because PYTHONPATH may
        # already point to the development sources of Cirq (as happens with check/pytest).
        # Should some notebook pip-install a stable version of Cirq to tmpdirname,
        # it would appear in PYTHONPATH after the development Cirq.
        pythonpath = (
            f'{os.environ["PYTHONPATH"]}{os.pathsep}{tmpdirname}'
            if 'PYTHONPATH' in os.environ
            else tmpdirname
        )
        env = {
            **os.environ,
            'PYTHONPATH': pythonpath,
            'PIP_TARGET': tmpdirname,
            'PIP_CONFIG_FILE': '/dev/null',
        }
        yield env


@pytest.mark.slow
@only_on_posix
@pytest.mark.parametrize("notebook_path", filter_notebooks(list_all_notebooks(), SKIP_NOTEBOOKS))
def test_notebooks_against_cirq_head(
    notebook_path, require_packages_not_changed, env_with_temporary_pip_target, papermill_scheduler
) -> None:
    """Test that Jupyter notebooks execute.

    In order to speed up the execution of these tests an auxiliary file may be supplied which
    performs substitutions on the notebook to make it faster.

    Specifically for a notebook file notebook.ipynb, one can supply a file notebook.tst which
    contains the substitutes.  The substitutions are provide in the form `pattern->replacement`
    where the pattern is what is matched and replaced. While the pattern is compiled as a
    regular expression, it is considered best practice to not use complicated regular expressions.
    Lines in this file that do not have `->` are ignored.
    """
    notebook_file = os.path.basename(notebook_path)
    notebook_rel_dir = os.path.dirname(os.path.relpath(notebook_path, REPO_ROOT))
    out_path = f"out/{notebook_rel_dir}/{notebook_file[:-6]}.out.ipynb"
    rewritten_notebook_path = rewrite_notebook(notebook_path)
    papermill_flags = "--no-request-save-on-cell-execute --autosave-cell-every 0"
    cmd = f'papermill "{rewritten_notebook_path}" "{REPO_ROOT/out_path}" {papermill_flags}'
    # ensure papermill will have CLOUDSDK_CONFIG set per dev_tools/conftest.py
    assert os.path.isdir(env_with_temporary_pip_target["CLOUDSDK_CONFIG"])

    # Check this for cirq v1.9
    # allow testing of notebooks that import deprecated cirq_web
    notebooks_that_use_cirq_web = (
        "circuit_example.ipynb",
        "qvm_stabilizer_example.ipynb",
        "bloch_sphere_example.ipynb",
    )
    if notebook_file in notebooks_that_use_cirq_web:
        env_with_temporary_pip_target["ALLOW_DEPRECATION_IN_TEST"] = "True"

    # Check this for cirq v1.9
    # Prevent test failure due to a call of deprecated `parse_random_state` from qsimcirq.
    # Remove this when qsimcirq releases an update.
    notebooks_that_call_qsimcirq_simulator = (
        "quantum_virtual_machine.ipynb",
        "qvm_basic_example.ipynb",
        "qvm_builder_code.ipynb",
        "repetition_code.ipynb",
    )
    if notebook_file in notebooks_that_call_qsimcirq_simulator:
        env_with_temporary_pip_target["ALLOW_DEPRECATION_IN_TEST"] = "True"

    REPO_ROOT.joinpath("out", notebook_rel_dir).mkdir(parents=True, exist_ok=True)
    wait_time = papermill_scheduler()[1]
    time.sleep(wait_time)
    result = shell_tools.run(
        cmd,
        log_run_to_stderr=False,
        shell=True,
        check=False,
        cwd=REPO_ROOT,
        capture_output=True,
        env=env_with_temporary_pip_target,
    )

    if result.returncode != 0:
        print(result.stderr)
        pytest.fail(
            f"Notebook failure: {notebook_file}, please see {out_path} for the output "
            f"notebook (in GitHub Actions, you can download it from the workflow artifact"
            f" 'notebook-outputs')"
        )
    os.remove(rewritten_notebook_path)


def test_skip_notebooks_has_valid_patterns() -> None:
    """Verify patterns in SKIP_NOTEBOOKS are all valid."""
    patterns_without_match = [g for g in SKIP_NOTEBOOKS if not any(REPO_ROOT.glob(g))]
    assert patterns_without_match == []


def test_papermill_scheduler_is_still_needed() -> None:
    # reminder to revisit the papermill_scheduler hack when papermill releases new version
    needed_for_papermill_version = (2, 7)
    try:
        pmdist = importlib.metadata.distribution("papermill")
    except importlib.metadata.PackageNotFoundError:
        pytest.skip("papermill is not installed")
    actual_papermill_version = tuple(int(v) for v in pmdist.version.split(".")[:2])
    msg = f"""
        Please check if papermill_scheduler fixture can be removed for papermill-{pmdist.version}.
        If so the following pytest run will pass without errors (repeat several times)

          check/pytest -n8 -m slow dev_tools/notebooks/notebook_test.py

        If you get "Kernel died before replying to kernel_info" error, continue using the
        `papermill_scheduler` fixture and adjust the `needed_for_papermill_version` value.
    """
    if actual_papermill_version > needed_for_papermill_version:
        warnings.warn(textwrap.dedent(msg), DeprecationWarning)

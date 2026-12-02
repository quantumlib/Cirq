# Copyright 2025 The Cirq Developers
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

from __future__ import annotations

import pathlib
import shutil
import subprocess
import sys
import tempfile
import warnings
from unittest import mock

import numpy as np
import pytest
from IPython.display import Image

import cirq
from cirq.contrib.quantikz.circuit_to_latex_render import render_circuit


def test_render_circuit(tmp_path: pathlib.Path, capsys: pytest.CaptureFixture[str]) -> None:
    q0, q1 = cirq.LineQubit.range(2)
    circuit = cirq.Circuit(
        cirq.H(q0),
        cirq.CNOT(q0, q1),
        cirq.rx(0.25 * np.pi).on(q1),
        cirq.measure(q0, q1, key="result"),
    )
    png_path = tmp_path / "my_circuit.png"
    tex_path = tmp_path / "my_circuit.tex"
    pdf_path = tmp_path / "my_circuit.pdf"
    img = render_circuit(
        circuit,
        output_png_path=png_path,
        output_tex_path=tex_path,
        output_pdf_path=pdf_path,
        fold_at=2,
        debug=True,
        wire_labels="qid",
    )
    assert isinstance(img, Image)
    assert png_path.is_file()
    assert tex_path.is_file()
    assert pdf_path.is_file()
    assert img.data == png_path.read_bytes()
    assert "[Debug] Working directory:" in capsys.readouterr().out


def test_render_circuit_returns_png_path(tmp_path: pathlib.Path) -> None:
    circuit = cirq.Circuit(cirq.H(cirq.LineQubit(0)))
    png_path = tmp_path / "nested" / "circuit.png"
    result = render_circuit(circuit, output_png_path=png_path, display_png_jupyter=False)
    assert result == str(png_path.resolve())
    assert png_path.is_file()


def test_render_circuit_without_ipython(
    tmp_path: pathlib.Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setitem(sys.modules, "IPython", None)
    circuit = cirq.Circuit(cirq.H(cirq.LineQubit(0)))
    png_path = tmp_path / "circuit.png"
    result = render_circuit(circuit, output_png_path=png_path)
    assert result == str(png_path.resolve())
    assert png_path.is_file()
    assert render_circuit(circuit) is None


def test_render_circuit_returns_latex(
    tmp_path: pathlib.Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv("PATH", "")
    circuit = cirq.Circuit(cirq.H(cirq.LineQubit(0)))
    tex_path = tmp_path / "out.tex"
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        result = render_circuit(circuit, output_tex_path=tex_path, run_pdflatex=False)
    assert isinstance(result, str)
    assert result == tex_path.read_text(encoding="utf-8")
    assert r"\begin{quantikz}" in result


def test_render_circuit_returns_none_without_png(tmp_path: pathlib.Path) -> None:
    circuit = cirq.Circuit(cirq.H(cirq.LineQubit(0)))
    stale_png = tmp_path / "stale.png"
    stale_png.write_bytes(b"stale")
    pdf_path = tmp_path / "out.pdf"
    result = render_circuit(
        circuit,
        output_png_path=stale_png,
        output_pdf_path=pdf_path,
        run_pdftoppm=False,
        display_png_jupyter=False,
    )
    assert result is None
    assert stale_png.read_bytes() == b"stale"
    assert pdf_path.is_file()


def test_render_circuit_non_utf8_pdflatex_output() -> None:
    q0, q1 = cirq.LineQubit.range(2)
    # The × label causes pdflatex to echo Latin-1 bytes in its log output.
    circuit = cirq.Circuit(cirq.SWAP(q0, q1) ** 0.5)
    assert isinstance(render_circuit(circuit), Image)


def test_render_circuit_keeps_temporary_files_without_cleanup(
    tmp_path: pathlib.Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    circuit = cirq.Circuit(cirq.H(cirq.LineQubit(0)))
    monkeypatch.setattr(tempfile, "tempdir", str(tmp_path))
    render_circuit(circuit, run_pdflatex=False, cleanup=False)
    remaining = list(tmp_path.iterdir())
    assert len(remaining) == 1
    assert (remaining[0] / "circuit_render.tex").is_file()


def test_render_circuit_cleans_up_temporary_files(
    tmp_path: pathlib.Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    circuit = cirq.Circuit(cirq.H(cirq.LineQubit(0)))
    monkeypatch.setattr(tempfile, "tempdir", str(tmp_path))
    render_circuit(circuit, run_pdflatex=False, cleanup=True)
    assert list(tmp_path.iterdir()) == []


def test_render_circuit_warns_when_pdflatex_fails() -> None:
    circuit = cirq.Circuit(cirq.H(cirq.LineQubit(0)))
    with pytest.warns(UserWarning, match="Undefined control sequence"):
        result = render_circuit(circuit, custom_preamble=r"\undefinedmacro")
    assert result is None


def test_render_circuit_warns_when_pdftoppm_fails() -> None:
    circuit = cirq.Circuit(cirq.H(cirq.LineQubit(0)))
    with pytest.warns(UserWarning, match="pdftoppm failed"):
        result = render_circuit(circuit, dpi=-1)
    assert result is None


def test_render_circuit_warns_when_tools_missing(
    tmp_path: pathlib.Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    circuit = cirq.Circuit(cirq.H(cirq.LineQubit(0)))

    real_pdflatex = shutil.which("pdflatex")
    assert real_pdflatex is not None

    monkeypatch.setenv("PATH", "")
    with pytest.warns(UserWarning, match="'pdflatex' not found"):
        assert render_circuit(circuit) is None

    bin_dir = tmp_path / "bin"
    bin_dir.mkdir()
    (bin_dir / "pdflatex").symlink_to(real_pdflatex)
    monkeypatch.setenv("PATH", str(bin_dir))
    with pytest.warns(UserWarning, match="'pdftoppm' not found"):
        assert render_circuit(circuit) is None


def test_render_circuit_disables_pdflatex_shell_escape() -> None:
    q = cirq.LineQubit(0)
    circuit = cirq.Circuit(cirq.measure(q))
    with (
        mock.patch("subprocess.run", return_value=subprocess.CompletedProcess([], 0)) as mock_run,
        pytest.warns(UserWarning, match="was not created"),
    ):
        render_circuit(circuit)
    pdflatex_calls = [call for call in mock_run.call_args_list if "pdflatex" in call.args[0][0]]
    assert pdflatex_calls
    for call in pdflatex_calls:
        assert "-no-shell-escape" in call.args[0]
        assert "-shell-escape" not in call.args[0]


def test_render_circuit_displays_in_jupyter_notebook() -> None:
    class ZMQInteractiveShell:
        pass

    circuit = cirq.Circuit(cirq.H(cirq.LineQubit(0)))
    with (
        mock.patch("IPython.get_ipython", return_value=ZMQInteractiveShell()),
        mock.patch("IPython.display.display") as mock_display,
    ):
        img = render_circuit(circuit)
    assert isinstance(img, Image)
    mock_display.assert_called_once_with(img)

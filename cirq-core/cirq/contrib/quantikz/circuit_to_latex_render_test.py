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

import contextlib
import os
import pathlib
import re
import shutil
import subprocess
import sys
import warnings
from collections.abc import Iterator
from typing import Any
from unittest import mock

import numpy as np
import pytest

import cirq
from cirq.contrib.quantikz.circuit_to_latex_render import render_circuit

_PACKAGE_PREFIX = f"{os.path.dirname(__file__)}{os.sep}"
_REQUIRES_PDFLATEX = pytest.mark.skipif(
    shutil.which("pdflatex") is None, reason="pdflatex not installed"
)
_REQUIRES_TEX_TOOLS = pytest.mark.skipif(
    shutil.which("pdflatex") is None or shutil.which("pdftoppm") is None,
    reason="pdflatex and pdftoppm not installed",
)


@contextlib.contextmanager
def _mock_tools(
    pdftoppm_result: subprocess.CompletedProcess[str] | BaseException | None = None,
) -> Iterator[mock.MagicMock]:
    def fake_run(cmd: list[str], *args: Any, **kwargs: Any) -> subprocess.CompletedProcess[str]:
        if pathlib.Path(cmd[0]).stem == "pdflatex":
            (pathlib.Path(kwargs["cwd"]) / "circuit_render.pdf").write_bytes(b"%PDF")
            return subprocess.CompletedProcess(cmd, 0, stdout="", stderr="")
        if isinstance(pdftoppm_result, BaseException):
            raise pdftoppm_result
        return pdftoppm_result or subprocess.CompletedProcess(cmd, 0, stdout="", stderr="")

    with (
        mock.patch("shutil.which", side_effect=lambda tool: f"/usr/bin/{tool}"),
        mock.patch("subprocess.run", side_effect=fake_run) as mock_run,
    ):
        yield mock_run


@_REQUIRES_TEX_TOOLS
def test_render_circuit(
    tmp_path: pathlib.Path, capsys: pytest.CaptureFixture[str], monkeypatch: pytest.MonkeyPatch
) -> None:
    q0, q1 = cirq.LineQubit.range(2)
    circuit = cirq.Circuit(
        cirq.H(q0),
        cirq.CNOT(q0, q1),
        cirq.rx(0.25 * np.pi).on(q1),
        cirq.SWAP(q0, q1) ** 0.5,
        cirq.S(q0) ** -1,
        cirq.measure(q0, q1, key=cirq.MeasurementKey.parse_serialized("sub:result")),
    )
    out_dir = tmp_path / "out_dir"
    out_dir.mkdir()
    tex_path = tmp_path / "nested" / "my_circuit.tex"
    pdf_path = tmp_path / "nested" / "my_circuit.pdf"
    hijack_dir = tmp_path / "hijack"
    hijack_dir.mkdir()
    (hijack_dir / "circuit_render.tex").write_text(r"\errmessage{hijacked}", encoding="utf-8")
    ignored_texmf = tmp_path / "ignored_texmf"
    monkeypatch.setenv("TEXMF_OUTPUT_DIRECTORY", str(ignored_texmf))
    monkeypatch.setenv("TEXINPUTS", f"{hijack_dir}:")

    result = render_circuit(
        circuit,
        output_png_path=out_dir,
        output_tex_path=tex_path,
        output_pdf_path=pdf_path,
        fold_at=2,
        debug=True,
        wire_labels="qid",
        display_png_jupyter=False,
    )
    expected_png = out_dir / "circuit_render.png"
    assert result == str(expected_png.resolve())
    assert expected_png.is_file()
    assert tex_path.is_file()
    assert pdf_path.is_file()
    assert not ignored_texmf.exists()
    assert re.fullmatch(r"\[Debug\] Working directory: .+", capsys.readouterr().out.strip())


@_REQUIRES_TEX_TOOLS
def test_render_circuit_without_ipython(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setitem(sys.modules, "IPython", None)
    circuit = cirq.Circuit(cirq.H(cirq.LineQubit(0)))
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        assert render_circuit(circuit) is None


def test_render_circuit_returns_latex(tmp_path: pathlib.Path) -> None:
    circuit = cirq.Circuit(cirq.H(cirq.LineQubit(0)))
    tex_path = tmp_path / "out.tex"
    with mock.patch("shutil.which", return_value=None), warnings.catch_warnings():
        warnings.simplefilter("error")
        result = render_circuit(circuit, output_tex_path=tex_path, run_pdflatex=False)
    assert isinstance(result, str)
    assert result == tex_path.read_text(encoding="utf-8")
    assert r"\begin{quantikz}" in result


def test_render_circuit_cleanup(capsys: pytest.CaptureFixture[str]) -> None:
    circuit = cirq.Circuit(cirq.H(cirq.LineQubit(0)))

    render_circuit(circuit, run_pdflatex=False, cleanup=True, debug=True)
    match = re.fullmatch(r"\[Debug\] Working directory: (.+)", capsys.readouterr().out.strip())
    assert match is not None
    assert not pathlib.Path(match.group(1)).exists()

    render_circuit(circuit, run_pdflatex=False, cleanup=False, debug=True)
    match = re.fullmatch(r"\[Debug\] Working directory: (.+)", capsys.readouterr().out.strip())
    assert match is not None
    kept_dir = pathlib.Path(match.group(1))
    try:
        assert (kept_dir / "circuit_render.tex").is_file()
    finally:
        shutil.rmtree(kept_dir, ignore_errors=True)


@_REQUIRES_PDFLATEX
def test_render_circuit_warns_when_pdflatex_fails(tmp_path: pathlib.Path) -> None:
    circuit = cirq.Circuit(cirq.H(cirq.LineQubit(0)))
    tex_path = tmp_path / "out.tex"
    pdf_path = tmp_path / "out.pdf"
    real_which = shutil.which
    # Patch pdftoppm absent to verify pdflatex failure does not also warn about pdftoppm.
    with (
        mock.patch(
            "shutil.which",
            side_effect=lambda tool: None if tool == "pdftoppm" else real_which(tool),
        ),
        pytest.warns(UserWarning, match="Undefined control sequence") as record,
    ):
        result = render_circuit(
            circuit,
            output_tex_path=tex_path,
            output_pdf_path=pdf_path,
            custom_preamble=r"\batchmode\undefinedmacro",
        )
    assert result is None
    assert tex_path.is_file()
    assert r"\undefinedmacro" in tex_path.read_text(encoding="utf-8")
    assert not pdf_path.exists()
    assert len(record) == 1
    assert not record[0].filename.startswith(_PACKAGE_PREFIX)


def test_render_circuit_pdflatex_pass2_unlinks_stale_log() -> None:
    circuit = cirq.Circuit(cirq.H(cirq.LineQubit(0)))
    calls = 0

    def fail_pass_2(cmd: list[str], *args: Any, **kwargs: Any) -> subprocess.CompletedProcess[str]:
        nonlocal calls
        calls += 1
        cwd = pathlib.Path(kwargs["cwd"])
        if calls == 1:
            (cwd / "circuit_render.pdf").write_bytes(b"%PDF")
            (cwd / "circuit_render.log").write_text("stale pass 1 log", encoding="utf-8")
            return subprocess.CompletedProcess(cmd, 0, stdout="", stderr="")
        return subprocess.CompletedProcess(cmd, 1, stdout="pass 2 error", stderr="")

    with (
        mock.patch("shutil.which", side_effect=lambda tool: f"/usr/bin/{tool}"),
        mock.patch("subprocess.run", side_effect=fail_pass_2),
        pytest.warns(UserWarning, match="pass 2 error") as record,
    ):
        assert render_circuit(circuit) is None
    assert len(record) == 1
    assert "stale pass 1 log" not in str(record[0].message)
    assert not record[0].filename.startswith(_PACKAGE_PREFIX)


def test_render_circuit_warns_when_pdftoppm_fails(tmp_path: pathlib.Path) -> None:
    circuit = cirq.Circuit(cirq.H(cirq.LineQubit(0)))
    tex_path = tmp_path / "out.tex"
    pdf_path = tmp_path / "out.pdf"
    png_path = tmp_path / "out.png"
    failing = subprocess.CompletedProcess(["pdftoppm"], 1, stdout="", stderr="pdftoppm error")
    with (
        _mock_tools(failing),
        pytest.warns(UserWarning, match="pdftoppm failed with exit code 1") as record,
    ):
        result = render_circuit(
            circuit, output_tex_path=tex_path, output_pdf_path=pdf_path, output_png_path=png_path
        )
    assert result == tex_path.read_text(encoding="utf-8")
    assert pdf_path.is_file()
    assert not png_path.exists()
    assert len(record) == 1
    assert "pdftoppm error" in str(record[0].message)
    assert not record[0].filename.startswith(_PACKAGE_PREFIX)


def test_render_circuit_pdftoppm_timeout_preserves_tex_and_pdf(tmp_path: pathlib.Path) -> None:
    circuit = cirq.Circuit(cirq.H(cirq.LineQubit(0)))
    tex_path = tmp_path / "out.tex"
    pdf_path = tmp_path / "out.pdf"
    with (
        _mock_tools(subprocess.TimeoutExpired(["pdftoppm"], timeout=1)),
        pytest.raises(subprocess.TimeoutExpired),
    ):
        render_circuit(circuit, output_tex_path=tex_path, output_pdf_path=pdf_path, timeout=1)
    assert tex_path.is_file()
    assert pdf_path.is_file()


def test_render_circuit_warns_when_pdflatex_missing() -> None:
    circuit = cirq.Circuit(cirq.H(cirq.LineQubit(0)))
    with mock.patch("shutil.which", return_value=None):
        with pytest.warns(UserWarning, match="'pdflatex' not found") as record:
            assert render_circuit(circuit) is None
        assert len(record) == 1
        assert not record[0].filename.startswith(_PACKAGE_PREFIX)

        with warnings.catch_warnings():
            warnings.simplefilter("error")
            with pytest.raises(ValueError, match="Input circuit cannot be empty."):
                render_circuit(cirq.Circuit())


@_REQUIRES_PDFLATEX
def test_render_circuit_warns_when_pdftoppm_missing(tmp_path: pathlib.Path) -> None:
    circuit = cirq.Circuit(cirq.H(cirq.LineQubit(0)))
    real_which = shutil.which
    pdf_path = tmp_path / "out.pdf"
    with mock.patch(
        "shutil.which", side_effect=lambda tool: None if tool == "pdftoppm" else real_which(tool)
    ):
        with pytest.warns(UserWarning, match="'pdftoppm' not found") as record:
            assert render_circuit(circuit, output_pdf_path=pdf_path) is None
        assert len(record) == 1
        assert not record[0].filename.startswith(_PACKAGE_PREFIX)
    assert pdf_path.is_file()


def test_render_circuit_pdflatex_invocation(
    tmp_path: pathlib.Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    q = cirq.LineQubit(0)
    circuit = cirq.Circuit(cirq.measure(q))

    monkeypatch.delenv("SOURCE_DATE_EPOCH", raising=False)
    with _mock_tools() as mock_run, pytest.warns(UserWarning, match="was not created") as record:
        render_circuit(circuit)
    c1, c2, c3 = mock_run.call_args_list
    for call in (c1, c2):
        assert "-no-shell-escape" in call.args[0]
        assert "-shell-escape" not in call.args[0]
        assert call.args[0][-3:] == ["-output-directory", ".", "./circuit_render.tex"]
        assert call.kwargs["env"]["SOURCE_DATE_EPOCH"] == "0"
    assert c3.args[0][-2:] == ["circuit_render.pdf", "circuit_render"]
    assert len(record) == 1
    assert not record[0].filename.startswith(_PACKAGE_PREFIX)

    stale_png = tmp_path / "stale.png"
    stale_png.write_bytes(b"stale")
    pdf_path = tmp_path / "out.pdf"
    monkeypatch.setenv("SOURCE_DATE_EPOCH", "12345")
    with _mock_tools() as mock_run:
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
    assert mock_run.call_args_list[0].kwargs["env"]["SOURCE_DATE_EPOCH"] == "12345"


@_REQUIRES_TEX_TOOLS
def test_render_circuit_displays_in_jupyter_notebook(tmp_path: pathlib.Path) -> None:
    image_cls = pytest.importorskip("IPython.display").Image

    class ZMQInteractiveShell:
        pass

    class ColabShell(ZMQInteractiveShell):
        pass

    circuit = cirq.Circuit(cirq.H(cirq.LineQubit(0)))
    # Use a non-.png extension deliberately to verify PNG format is preserved.
    out_path = tmp_path / "diagram.jpg"
    for shell in (ZMQInteractiveShell(), ColabShell()):
        with (
            mock.patch("IPython.get_ipython", return_value=shell),
            mock.patch("IPython.display.display") as mock_display,
        ):
            img = render_circuit(circuit, output_png_path=out_path)
        assert isinstance(img, image_cls)
        assert img.format == "png"
        assert img.filename is None
        assert img.data == out_path.read_bytes()
        mock_display.assert_called_once_with(img)

    with (
        mock.patch("IPython.get_ipython", return_value=None),
        mock.patch("IPython.display.display") as mock_display,
    ):
        img = render_circuit(circuit)
    assert isinstance(img, image_cls)
    assert img.format == "png"
    assert img.filename is None
    mock_display.assert_not_called()

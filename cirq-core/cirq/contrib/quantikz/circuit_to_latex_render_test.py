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

import os
import pathlib
import re
import shutil
import subprocess
import types
import warnings
from typing import Any

import numpy as np
import pytest
import sympy

import cirq
from cirq.contrib.quantikz import CircuitToQuantikz, render_circuit
from cirq.contrib.quantikz.circuit_to_latex_quantikz import DEFAULT_PREAMBLE_TEMPLATE
from cirq.contrib.quantikz.circuit_to_latex_render import _compile_latex, _RenderTools

requires_pdflatex = pytest.mark.skipif(
    shutil.which("pdflatex") is None, reason="pdflatex not installed"
)
requires_tex_tools = pytest.mark.skipif(
    shutil.which("pdflatex") is None or shutil.which("pdftoppm") is None,
    reason="pdflatex and pdftoppm not installed",
)
_HAS_QUANTIKZ2 = bool(
    shutil.which("kpsewhich")
    and subprocess.run(
        ["kpsewhich", "tikzlibraryquantikz2.code.tex"], capture_output=True, text=True, check=False
    ).stdout.strip()
)
_QUANTIKZ2_PREAMBLE = DEFAULT_PREAMBLE_TEMPLATE.replace(
    r"\usetikzlibrary{quantikz}", r"\usetikzlibrary{quantikz2}"
)


class ZMQInteractiveShell:
    pass


class ColabShell(ZMQInteractiveShell):
    pass


def _latex(circuit: cirq.AbstractCircuit, **kwargs: Any) -> str:
    return CircuitToQuantikz(circuit, **kwargs).generate_latex_document()


def _fake_which(tool: str) -> str:
    return f"/usr/bin/{tool}"


def _debug_dir(capsys: pytest.CaptureFixture[str]) -> pathlib.Path:
    match = re.fullmatch(r"\[Debug\] Working directory: (.+)", capsys.readouterr().out.strip())
    assert match is not None
    return pathlib.Path(match.group(1))


def _no_tools(_: str) -> None:
    return None


def _without_pdftoppm(tool: str) -> str | None:
    return None if tool == "pdftoppm" else shutil.which(tool)


def _fake_tools(
    pdftoppm_result: subprocess.CompletedProcess[str] | BaseException | None = None,
    *,
    create_png: bool = True,
    env: dict[str, str] | None = None,
) -> tuple[_RenderTools, list[tuple[list[str], dict[str, Any]]]]:
    calls: list[tuple[list[str], dict[str, Any]]] = []

    def fake_run(cmd: list[str], *args: Any, **kwargs: Any) -> subprocess.CompletedProcess[str]:
        calls.append((cmd, kwargs))
        if pathlib.Path(cmd[0]).stem == "pdflatex":
            (pathlib.Path(kwargs["cwd"]) / "circuit_render.pdf").write_bytes(b"%PDF")
            return subprocess.CompletedProcess(cmd, 0, stdout="", stderr="")
        if isinstance(pdftoppm_result, BaseException):
            raise pdftoppm_result
        result = pdftoppm_result or subprocess.CompletedProcess(cmd, 0, stdout="", stderr="")
        if create_png and result.returncode == 0:
            (pathlib.Path(kwargs["cwd"]) / "circuit_render.png").write_bytes(b"\x89PNG")
        return result

    tools = _RenderTools(which=_fake_which, run=fake_run, env=os.environ if env is None else env)
    return tools, calls


@requires_tex_tools
def test_render_circuit(tmp_path: pathlib.Path, capsys: pytest.CaptureFixture[str]) -> None:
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

    with warnings.catch_warnings():
        warnings.simplefilter("error")
        result = render_circuit(
            circuit,
            output_png_path=out_dir,
            output_tex_path=tex_path,
            output_pdf_path=pdf_path,
            dpi=150,
            timeout=60,
            fold_at=2,
            debug=True,
            wire_labels="qid",
            display_png_jupyter=False,
        )
    expected_png = out_dir / "circuit_render.png"
    assert result == str(expected_png.resolve())
    assert expected_png.read_bytes().startswith(b"\x89PNG\r\n\x1a\n")
    assert tex_path.is_file()
    assert pdf_path.read_bytes().startswith(b"%PDF-")
    assert not _debug_dir(capsys).exists()


@requires_pdflatex
def test_render_circuit_ignores_tex_env_overrides(tmp_path: pathlib.Path) -> None:
    circuit = cirq.Circuit(cirq.H(cirq.LineQubit(0)))
    pdf_path = tmp_path / "my_circuit.pdf"
    hijack_dir = tmp_path / "hijack"
    hijack_dir.mkdir()
    (hijack_dir / "circuit_render.tex").write_text(r"\errmessage{hijacked}", encoding="utf-8")
    ignored_texmf = tmp_path / "ignored_texmf"
    env = {
        **os.environ,
        "TEXMF_OUTPUT_DIRECTORY": str(ignored_texmf),
        "TEXINPUTS": f"{hijack_dir}{os.pathsep}",
    }

    with warnings.catch_warnings():
        warnings.simplefilter("error")
        result = _compile_latex(
            _latex(circuit),
            output_pdf_path=pdf_path,
            run_pdftoppm=False,
            display_png_jupyter=False,
            tools=_RenderTools(env=env),
        )
    assert result is None
    assert pdf_path.read_bytes().startswith(b"%PDF-")
    assert not ignored_texmf.exists()


@requires_pdflatex
@pytest.mark.parametrize(
    "gate_styles",
    [
        pytest.param({}, id="unstyled"),
        pytest.param(
            {
                "CXideal": "style={draw=red}",
                "CZideal": "style={draw=blue}",
                "Swapideal": "style={draw=green}",
            },
            id="styled",
        ),
    ],
)
@pytest.mark.parametrize(
    "preamble_template",
    [
        pytest.param(None, id="quantikz"),
        pytest.param(
            _QUANTIKZ2_PREAMBLE,
            marks=pytest.mark.skipif(not _HAS_QUANTIKZ2, reason="quantikz2 not installed"),
            id="quantikz2",
        ),
    ],
)
def test_render_circuit_compiles_escaped_and_styled_latex(
    tmp_path: pathlib.Path, gate_styles: dict[str, str], preamble_template: str | None
) -> None:
    q0 = cirq.NamedQubit("q_π")
    q1 = cirq.NamedQubit("a\r\n\r\n\f\v\x00b")
    q2 = cirq.LineQubit(2)
    circuit = cirq.Circuit(
        cirq.MatrixGate(cirq.unitary(cirq.X), name="sub:U").on(q0),
        cirq.MatrixGate(np.eye(2)).on(q0),
        cirq.MatrixGate(np.eye(2)).controlled(1).on(q0, q1),
        cirq.rx(0.123456).controlled(1).on(q0, q1),
        cirq.X.controlled(control_values=cirq.SumOfProducts([[0, 1], [1, 0]])).on(q0, q1, q2),
        cirq.KrausChannel([np.eye(2)]).on(q0),
        cirq.CliffordGate.from_clifford_tableau(cirq.CliffordTableau(1)).on(q1),
        cirq.PhasedXPowGate(phase_exponent=sympy.Symbol("p") ** 2, exponent=0.5).on(q0),
        cirq.CNOT(q0, q1),
        cirq.CZ(q0, q1),
        cirq.SWAP(q0, q1),
        cirq.measure(q0, key="m_π\r\n\r\n\x00"),
        cirq.X(q1).with_classical_controls("m_π\r\n\r\n\x00"),
    )
    latex = CircuitToQuantikz(circuit, gate_styles=gate_styles).generate_latex_document(
        preamble_template=preamble_template
    )
    pdf_path = tmp_path / "out.pdf"
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        result = _compile_latex(
            latex, output_pdf_path=pdf_path, run_pdftoppm=False, display_png_jupyter=False
        )
    assert result is None
    assert pdf_path.read_bytes().startswith(b"%PDF-")


@requires_tex_tools
def test_render_circuit_without_ipython(tmp_path: pathlib.Path) -> None:
    def missing_ipython(name: str) -> Any:
        raise ImportError(f"No module named {name!r}")

    circuit = cirq.Circuit(cirq.H(cirq.LineQubit(0)))
    png_path = tmp_path / "out.png"
    tools = _RenderTools(import_module=missing_ipython)
    latex = _latex(circuit)
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        assert _compile_latex(latex, tools=tools) is None
        result = _compile_latex(latex, output_png_path=png_path, tools=tools)
    assert result == str(png_path.resolve())
    assert png_path.read_bytes().startswith(b"\x89PNG\r\n\x1a\n")


def test_render_circuit_returns_latex(tmp_path: pathlib.Path) -> None:
    q0, q1 = cirq.LineQubit.range(2)
    circuit = cirq.Circuit(cirq.rx(0.5).on(q0), cirq.X(q1) ** 0.12345)
    tex_path = tmp_path / "out.tex"
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        result = _compile_latex(
            _latex(circuit),
            output_tex_path=tex_path,
            run_pdflatex=False,
            tools=_RenderTools(which=_no_tools),
        )
    assert isinstance(result, str)
    assert result == tex_path.read_text(encoding="utf-8")
    assert r"\begin{quantikz}" in result

    forwarded = render_circuit(
        circuit,
        output_tex_path=tmp_path / "forwarded.tex",
        run_pdflatex=False,
        gate_styles={"Rx": "style={fill=red!20}"},
        quantikz_options="row sep=0.5em",
        fold_at=1,
        wire_labels="index",
        gate_name_map={"Rx": r"\tilde{R}_x"},
        float_precision_exps=3,
        float_precision_angles=3,
        qubit_order=[q1, q0],
        custom_preamble="% custom-pre",
        custom_postamble="% custom-post",
    )
    assert isinstance(forwarded, str)
    assert r"\begin{quantikz}[row sep=0.5em]" in forwarded
    assert r"\gate[style={fill=red!20}]{\tilde{R}_x(0.159\pi)}" in forwarded
    assert r"\gate{X^{0.123}}" in forwarded
    assert r"\rstick{$0$}" in forwarded
    assert "% custom-pre" in forwarded
    assert "% custom-post" in forwarded
    assert forwarded.index(r"\lstick{$0$}") < forwarded.index(r"\lstick{$1$}")
    assert forwarded.index(r"\gate{X^{0.123}}") < forwarded.index(r"\tilde{R}_x")

    no_params = render_circuit(
        cirq.FrozenCircuit(circuit),
        output_tex_path=tmp_path / "no_params.tex",
        run_pdflatex=False,
        show_parameters=False,
    )
    assert isinstance(no_params, str)
    assert r"\gate[style={fill=green!20}]{R_{X}}" in no_params
    assert "0.16" not in no_params


def test_render_circuit_cleanup(capsys: pytest.CaptureFixture[str]) -> None:
    circuit = cirq.Circuit(cirq.H(cirq.LineQubit(0)))

    render_circuit(circuit, run_pdflatex=False, cleanup=True, debug=True)
    assert not _debug_dir(capsys).exists()

    render_circuit(circuit, run_pdflatex=False, cleanup=False, debug=True)
    kept_dir = _debug_dir(capsys)
    try:
        assert (kept_dir / "circuit_render.tex").is_file()
    finally:
        shutil.rmtree(kept_dir, ignore_errors=True)


@requires_pdflatex
def test_render_circuit_warns_when_pdflatex_fails(tmp_path: pathlib.Path) -> None:
    circuit = cirq.Circuit(cirq.H(cirq.LineQubit(0)))
    tex_path = tmp_path / "out.tex"
    pdf_path = tmp_path / "out.pdf"
    # Omit pdftoppm to verify pdflatex failure does not also warn about pdftoppm.
    with pytest.warns(UserWarning, match="Undefined control sequence") as record:
        result = _compile_latex(
            _latex(circuit, custom_preamble=r"\batchmode\undefinedmacro"),
            output_tex_path=tex_path,
            output_pdf_path=pdf_path,
            tools=_RenderTools(which=_without_pdftoppm),
        )
    assert result is None
    assert tex_path.is_file()
    assert r"\undefinedmacro" in tex_path.read_text(encoding="utf-8")
    assert not pdf_path.exists()
    assert len(record) == 1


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

    tools = _RenderTools(which=_fake_which, run=fail_pass_2)
    with pytest.warns(UserWarning, match="pass 2 error") as record:
        assert _compile_latex(_latex(circuit), tools=tools) is None
    assert len(record) == 1
    assert "stale pass 1 log" not in str(record[0].message)


def test_render_circuit_warns_when_pdftoppm_fails(tmp_path: pathlib.Path) -> None:
    circuit = cirq.Circuit(cirq.H(cirq.LineQubit(0)))
    tex_path = tmp_path / "out.tex"
    pdf_path = tmp_path / "out.pdf"
    png_path = tmp_path / "out.png"
    failing = subprocess.CompletedProcess(["pdftoppm"], 1, stdout="", stderr="pdftoppm error")
    tools, _ = _fake_tools(failing)
    with pytest.warns(UserWarning, match="pdftoppm failed with exit code 1") as record:
        result = _compile_latex(
            _latex(circuit),
            output_tex_path=tex_path,
            output_pdf_path=pdf_path,
            output_png_path=png_path,
            tools=tools,
        )
    assert result == tex_path.read_text(encoding="utf-8")
    assert pdf_path.is_file()
    assert not png_path.exists()
    assert len(record) == 1
    assert "pdftoppm error" in str(record[0].message)


def test_render_circuit_pdftoppm_timeout_preserves_tex_and_pdf(tmp_path: pathlib.Path) -> None:
    circuit = cirq.Circuit(cirq.H(cirq.LineQubit(0)))
    tex_path = tmp_path / "out.tex"
    pdf_path = tmp_path / "out.pdf"
    tools, _ = _fake_tools(subprocess.TimeoutExpired(["pdftoppm"], timeout=1))
    with pytest.raises(subprocess.TimeoutExpired):
        _compile_latex(
            _latex(circuit),
            output_tex_path=tex_path,
            output_pdf_path=pdf_path,
            timeout=1,
            tools=tools,
        )
    assert tex_path.is_file()
    assert pdf_path.is_file()


def test_render_circuit_warns_when_pdflatex_missing() -> None:
    circuit = cirq.Circuit(cirq.H(cirq.LineQubit(0)))
    tools = _RenderTools(which=_no_tools)
    with pytest.warns(UserWarning, match="'pdflatex' not found") as record:
        assert _compile_latex(_latex(circuit), tools=tools) is None
    assert len(record) == 1

    with warnings.catch_warnings():
        warnings.simplefilter("error")
        with pytest.raises(ValueError, match="Input circuit cannot be empty."):
            render_circuit(cirq.Circuit())


@requires_pdflatex
def test_render_circuit_warns_when_pdftoppm_missing(tmp_path: pathlib.Path) -> None:
    circuit = cirq.Circuit(cirq.H(cirq.LineQubit(0)))
    pdf_path = tmp_path / "out.pdf"
    with pytest.warns(UserWarning, match="'pdftoppm' not found") as record:
        assert (
            _compile_latex(
                _latex(circuit),
                output_pdf_path=pdf_path,
                tools=_RenderTools(which=_without_pdftoppm),
            )
            is None
        )
    assert len(record) == 1
    assert pdf_path.read_bytes().startswith(b"%PDF-")


def test_render_circuit_subprocess_invocations() -> None:
    latex = _latex(cirq.Circuit(cirq.measure(cirq.LineQubit(0))))

    tools, calls = _fake_tools(env={})
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        assert (
            _compile_latex(latex, dpi=150, timeout=45, display_png_jupyter=False, tools=tools)
            is None
        )
    (cmd1, kw1), (cmd2, kw2), (cmd3, kw3) = calls
    for cmd, kw in ((cmd1, kw1), (cmd2, kw2)):
        assert "-no-shell-escape" in cmd
        assert "-shell-escape" not in cmd
        assert cmd[-3:] == ["-output-directory", ".", "./circuit_render.tex"]
        assert kw["timeout"] == 45
        assert kw["env"]["SOURCE_DATE_EPOCH"] == "0"
    assert cmd3[1:] == ["-png", "-r", "150", "-singlefile", "circuit_render.pdf", "circuit_render"]
    assert kw3["timeout"] == 45
    assert kw3["env"]["SOURCE_DATE_EPOCH"] == "0"

    tools, calls = _fake_tools(env={"SOURCE_DATE_EPOCH": "12345"})
    _compile_latex(latex, display_png_jupyter=False, tools=tools)
    for _, kw in calls:
        assert kw["env"]["SOURCE_DATE_EPOCH"] == "12345"


def test_render_circuit_warns_when_output_missing() -> None:
    latex = _latex(cirq.Circuit(cirq.measure(cirq.LineQubit(0))))
    tools, _ = _fake_tools(create_png=False)
    with pytest.warns(UserWarning, match=r"was not created\.$") as record:
        assert _compile_latex(latex, tools=tools) is None
    assert len(record) == 1

    def exit_zero_with_log(
        cmd: list[str], *args: Any, **kwargs: Any
    ) -> subprocess.CompletedProcess[str]:
        (pathlib.Path(kwargs["cwd"]) / "circuit_render.log").write_text(
            "no pages of output", encoding="utf-8"
        )
        return subprocess.CompletedProcess(cmd, 0, stdout="", stderr="")

    log_tools = _RenderTools(which=_fake_which, run=exit_zero_with_log)
    with pytest.warns(UserWarning, match="no pages of output") as record:
        assert _compile_latex(latex, tools=log_tools) is None
    assert len(record) == 1
    assert "circuit_render.pdf was not created" in str(record[0].message)


def test_render_circuit_run_pdftoppm_false_preserves_existing_png(tmp_path: pathlib.Path) -> None:
    latex = _latex(cirq.Circuit(cirq.measure(cirq.LineQubit(0))))
    stale_png = tmp_path / "stale.png"
    stale_png.write_bytes(b"stale")
    pdf_path = tmp_path / "out.pdf"
    tools, calls = _fake_tools()
    result = _compile_latex(
        latex,
        output_png_path=stale_png,
        output_pdf_path=pdf_path,
        run_pdftoppm=False,
        display_png_jupyter=False,
        tools=tools,
    )
    assert result is None
    assert stale_png.read_bytes() == b"stale"
    assert pdf_path.is_file()
    assert len(calls) == 2


@requires_tex_tools
@pytest.mark.parametrize(
    ("shell", "save_png", "should_display"),
    [
        pytest.param(ZMQInteractiveShell(), True, True, id="jupyter"),
        pytest.param(ColabShell(), True, True, id="colab"),
        pytest.param(None, False, False, id="no-shell"),
    ],
)
def test_render_circuit_displays_in_jupyter_notebook(
    tmp_path: pathlib.Path, shell: object, save_png: bool, should_display: bool
) -> None:
    image_cls = pytest.importorskip("IPython.display").Image
    displayed: list[Any] = []
    fake_modules = {
        "IPython": types.SimpleNamespace(get_ipython=lambda: shell),
        "IPython.display": types.SimpleNamespace(Image=image_cls, display=displayed.append),
    }
    circuit = cirq.Circuit(cirq.H(cirq.LineQubit(0)))
    # Use a non-.png extension deliberately to verify PNG format is preserved.
    out_path = tmp_path / "diagram.jpg" if save_png else None
    img = _compile_latex(
        _latex(circuit),
        output_png_path=out_path,
        tools=_RenderTools(import_module=fake_modules.__getitem__),
    )
    assert isinstance(img, image_cls)
    assert img.format == "png"
    assert img.filename is None
    if out_path is not None:
        assert img.data == out_path.read_bytes()
    assert displayed == ([img] if should_display else [])

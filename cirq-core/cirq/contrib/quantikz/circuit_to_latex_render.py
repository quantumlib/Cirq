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

"""Provides tools for rendering Cirq circuits as Quantikz LaTeX diagrams.

This module offers a high-level interface, `render_circuit`, for converting
`cirq.AbstractCircuit` objects into quantum circuit diagrams using
`CircuitToQuantikz`, compiling the LaTeX to PDF with `pdflatex`, and converting
the PDF to PNG with `pdftoppm`.

Note: PDF and PNG creation invokes external software that must be installed
separately on the user's system: `pdflatex` (from a TeX distribution) and
`pdftoppm` (from `poppler-utils`).
"""

from __future__ import annotations

import dataclasses
import importlib
import os
import pathlib
import shutil
import subprocess
import tempfile
import warnings
from collections.abc import Callable, Mapping
from typing import Any, TYPE_CHECKING

from cirq import ops
from cirq.contrib.quantikz import circuit_to_latex_quantikz

if TYPE_CHECKING:
    from IPython.display import Image

    import cirq


@dataclasses.dataclass(frozen=True)
class _RenderTools:
    """External tool hooks used by `_compile_latex`, overridable in tests."""

    which: Callable[[str], str | None] = shutil.which
    run: Callable[..., subprocess.CompletedProcess[str]] = subprocess.run
    env: Mapping[str, str] = dataclasses.field(default_factory=lambda: os.environ)
    import_module: Callable[[str], Any] = importlib.import_module


_DEFAULT_TOOLS = _RenderTools()
_MAX_DETAIL_CHARS = 2000

_PDFLATEX_MISSING = (
    "'pdflatex' not found. Cannot compile LaTeX. "
    "Please install a LaTeX distribution (e.g., TeX Live, MiKTeX) "
    "and ensure pdflatex is in your PATH. "
    "On Ubuntu/Debian: `sudo apt-get install texlive-latex-extra texlive-science` "
    "(or `texlive-full`). "
    "On macOS: `brew install --cask mactex` (or `brew install texlive`). "
    "On Windows: install MiKTeX or TeX Live."
)

_PDFTOPPM_MISSING = (
    "'pdftoppm' not found. Cannot convert PDF to PNG. "
    "This tool is part of the Poppler utilities. "
    "On Ubuntu/Debian: `sudo apt-get install poppler-utils`. "
    "On macOS: `brew install poppler`. "
    "On Windows: install Poppler for Windows and add its `bin` directory to PATH."
)


def _find(tool: str, missing_message: str, tools: _RenderTools) -> str | None:
    path = tools.which(tool)
    if path is None:
        warnings.warn(missing_message)
    return path


def _format_output_details(
    result: subprocess.CompletedProcess[str], log_file: pathlib.Path | None
) -> str:
    log_text = (
        log_file.read_text(encoding="utf-8", errors="replace")
        if log_file is not None and log_file.is_file()
        else ""
    )
    primary = log_text.strip() or (result.stdout or "")
    details = "\n".join(
        stripped[-_MAX_DETAIL_CHARS:]
        for text in (primary, result.stderr)
        if (stripped := (text or "").strip())
    )
    return f":\n{details}" if details else "."


def _run(
    command: list[str],
    output: pathlib.Path,
    timeout: int,
    tools: _RenderTools,
    *,
    log_file: pathlib.Path | None = None,
) -> bool:
    """Runs a command in the directory of its output file and returns whether it succeeded."""
    if log_file is not None:
        log_file.unlink(missing_ok=True)
    result = tools.run(
        command,
        capture_output=True,
        encoding="utf-8",
        errors="replace",
        cwd=output.parent,
        timeout=timeout,
        # Make the output reproducible, i.e., independent of its creation time.
        env={"SOURCE_DATE_EPOCH": "0", **tools.env},
    )
    tool = pathlib.Path(command[0]).stem
    if result.returncode:
        problem = f"failed with exit code {result.returncode}"
    elif not output.is_file():
        problem = f"completed, but {output.name} was not created"
    else:
        return True
    warnings.warn(f"{tool} {problem}{_format_output_details(result, log_file)}")
    return False


def _copy(source: pathlib.Path, destination: pathlib.Path | str) -> pathlib.Path:
    destination = pathlib.Path(destination).expanduser().resolve()
    destination.parent.mkdir(parents=True, exist_ok=True)
    return pathlib.Path(shutil.copy2(source, destination))


def _ipython_image(png_path: pathlib.Path, tools: _RenderTools) -> Image | None:
    try:
        ipython = tools.import_module("IPython")
        display = tools.import_module("IPython.display")
    except ImportError:
        return None
    image = display.Image(data=png_path.read_bytes(), format="png")
    shell = ipython.get_ipython()
    if any(cls.__name__ == "ZMQInteractiveShell" for cls in type(shell).__mro__):
        display.display(image)
    return image


def _compile_latex(
    latex: str,
    *,
    output_png_path: pathlib.Path | str | None = None,
    output_pdf_path: pathlib.Path | str | None = None,
    output_tex_path: pathlib.Path | str | None = None,
    dpi: int = 300,
    run_pdflatex: bool = True,
    run_pdftoppm: bool = True,
    display_png_jupyter: bool = True,
    cleanup: bool = True,
    debug: bool = False,
    timeout: int = 120,
    tools: _RenderTools = _DEFAULT_TOOLS,
) -> str | Image | None:
    pdflatex = _find("pdflatex", _PDFLATEX_MISSING, tools) if run_pdflatex else None
    fallback = latex if output_tex_path else None

    with tempfile.TemporaryDirectory(delete=cleanup) as tmp_dir:
        if debug:
            print(f"[Debug] Working directory: {tmp_dir}")
        tex = pathlib.Path(tmp_dir, "circuit_render.tex")
        pdf = tex.with_suffix(".pdf")
        png = tex.with_suffix(".png")
        tex.write_text(latex, encoding="utf-8")
        if output_tex_path:
            _copy(tex, output_tex_path)
        if not pdflatex:
            return fallback

        command = [
            pdflatex,
            "-no-shell-escape",  # Block \write18 shell execution (TeX can still read files).
            "-interaction=nonstopmode",
            "-halt-on-error",
            "-output-directory",
            ".",
            # Leading "./" pins TeX to cwd instead of searching TEXINPUTS.
            f"./{tex.name}",
        ]
        # Run pdflatex twice for correct cross-references and layout.
        for _ in range(2):
            if not _run(command, pdf, timeout, tools, log_file=tex.with_suffix(".log")):
                return None
        if output_pdf_path:
            _copy(pdf, output_pdf_path)

        if not run_pdftoppm or not (pdftoppm := _find("pdftoppm", _PDFTOPPM_MISSING, tools)):
            return fallback
        pdftoppm_cmd = [pdftoppm, "-png", "-r", str(dpi), "-singlefile", pdf.name, tex.stem]
        if not _run(pdftoppm_cmd, png, timeout, tools):
            return fallback
        saved_png = _copy(png, output_png_path) if output_png_path else None
        # Load the Image before TemporaryDirectory deletes temp files.
        if display_png_jupyter and (image := _ipython_image(png, tools)) is not None:
            return image
        return str(saved_png) if saved_png is not None else fallback


def render_circuit(
    circuit: cirq.AbstractCircuit,
    output_png_path: pathlib.Path | str | None = None,
    output_pdf_path: pathlib.Path | str | None = None,
    output_tex_path: pathlib.Path | str | None = None,
    dpi: int = 300,
    run_pdflatex: bool = True,
    run_pdftoppm: bool = True,
    display_png_jupyter: bool = True,
    cleanup: bool = True,
    debug: bool = False,
    timeout: int = 120,
    gate_styles: Mapping[str, str] | None = None,
    quantikz_options: str | None = None,
    fold_at: int | None = None,
    wire_labels: str = "qid",
    show_parameters: bool = True,
    gate_name_map: Mapping[str, str] | None = None,
    float_precision_exps: int = 2,
    qubit_order: cirq.QubitOrderOrList = ops.QubitOrder.DEFAULT,
    float_precision_angles: int = 2,
    custom_preamble: str = "",
    custom_postamble: str = "",
) -> str | Image | None:
    r"""Renders a Cirq circuit to a LaTeX diagram, compiles it, and optionally displays it.

    A warning is issued if `pdflatex` or `pdftoppm` is requested but not found,
    fails, or does not produce its output file.

    Note:
        `pdflatex` runs with `-no-shell-escape`, which blocks shell execution
        (`\write18`) but does not prevent TeX file reads (e.g., `\input`).
        Gate names, `sympy.Symbol` names, `gate_name_map`, `custom_preamble`,
        and `custom_postamble` are emitted as raw LaTeX, so only render
        trusted circuits.

    Args:
        circuit: The `cirq.AbstractCircuit` object to render.
        output_png_path: Optional file or existing directory path to save the
            generated PNG image (directories receive `circuit_render.png`).
        output_pdf_path: Optional file or existing directory path to save the
            generated PDF document (directories receive `circuit_render.pdf`).
        output_tex_path: Optional file or existing directory path to save the
            generated LaTeX source file (directories receive
            `circuit_render.tex`). Written before `pdflatex` runs so the `.tex`
            source is available if compilation fails.
        dpi: Resolution (dots per inch) for the output PNG image.
        run_pdflatex: If `True`, compile the LaTeX file to PDF with `pdflatex`.
        run_pdftoppm: If `True`, convert the PDF to PNG with `pdftoppm`.
            Ignored if `run_pdflatex` is `False`.
        display_png_jupyter: Whether to return the PNG as an
            `IPython.display.Image` (displaying it inline in Jupyter notebooks).
            Ignored if IPython is not installed.
        cleanup: If `True`, remove temporary files created during rendering.
            If `False`, keep them for debugging (pass `debug=True` to print
            their location).
        debug: If `True`, print the temporary working directory path.
        timeout: Maximum time in seconds for each `pdflatex` or `pdftoppm`
            subprocess invocation (`pdflatex` runs twice).
        gate_styles: Custom gate styles (replaces `GATE_STYLES_COLORFUL`);
            see `CircuitToQuantikz`.
        quantikz_options: Global `quantikz` environment options
            (e.g., `"row sep=0.5em"`); see `CircuitToQuantikz`.
        fold_at: Number of moments per folded row (`None` or `0` disables
            folding); see `CircuitToQuantikz`.
        wire_labels: Wire label mode (`"q"`, `"index"`, or `"qid"`);
            see `CircuitToQuantikz`.
        show_parameters: Whether to display gate parameters;
            see `CircuitToQuantikz`.
        gate_name_map: Custom gate label overrides; see `CircuitToQuantikz`.
        float_precision_exps: Decimal places for floating-point exponents;
            see `CircuitToQuantikz`.
        qubit_order: Wire ordering for the circuit qubits;
            see `CircuitToQuantikz`.
        float_precision_angles: Decimal places for floating-point gate angles
            and parameters; see `CircuitToQuantikz`.
        custom_preamble: Custom LaTeX code inserted into the preamble;
            see `CircuitToQuantikz`.
        custom_postamble: Custom LaTeX code inserted before
            `\end{document}`; see `CircuitToQuantikz`.

    Returns:
        The PNG as an `IPython.display.Image` if it was generated,
        `display_png_jupyter` is `True`, and IPython is installed. Otherwise,
        the path of the saved PNG if it was generated and `output_png_path`
        was given. Otherwise, the LaTeX source if `output_tex_path` was given.
        Otherwise `None`. `None` is also returned when `pdflatex` fails.

    Raises:
        ValueError: If `circuit` is empty, contains no qubits, or contains
            unsupported operations.
        subprocess.TimeoutExpired: If a `pdflatex` or `pdftoppm` subprocess
            exceeds `timeout` seconds.

    Example:
        >>> import cirq
        >>> import numpy as np
        >>> from cirq.contrib.quantikz import render_circuit
        >>> q0, q1 = cirq.LineQubit.range(2)
        >>> circuit = cirq.Circuit(
        ...     cirq.H(q0),
        ...     cirq.CNOT(q0, q1),
        ...     cirq.rx(0.25 * np.pi).on(q1),
        ...     cirq.measure(q0, q1, key='result'),
        ... )
        >>> img = render_circuit(
        ...     circuit,
        ...     fold_at=2,
        ...     wire_labels="qid",
        ...     quantikz_options="column sep=0.7em",
        ...     show_parameters=False,
        ... )
    """
    latex = circuit_to_latex_quantikz.CircuitToQuantikz(
        circuit,
        gate_styles=gate_styles,
        quantikz_options=quantikz_options,
        fold_at=fold_at,
        wire_labels=wire_labels,
        show_parameters=show_parameters,
        gate_name_map=gate_name_map,
        float_precision_exps=float_precision_exps,
        float_precision_angles=float_precision_angles,
        qubit_order=qubit_order,
        custom_preamble=custom_preamble,
        custom_postamble=custom_postamble,
    ).generate_latex_document()
    return _compile_latex(
        latex,
        output_png_path=output_png_path,
        output_pdf_path=output_pdf_path,
        output_tex_path=output_tex_path,
        dpi=dpi,
        run_pdflatex=run_pdflatex,
        run_pdftoppm=run_pdftoppm,
        display_png_jupyter=display_png_jupyter,
        cleanup=cleanup,
        debug=debug,
        timeout=timeout,
    )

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

r"""Converts Cirq circuits to LaTeX diagrams using the Quantikz package.

This module translates `cirq.AbstractCircuit` objects (`cirq.Circuit` and `cirq.FrozenCircuit`) into
standalone LaTeX documents using the `quantikz` TikZ library, and optionally compiles them into PDF
and PNG images.

## Main interfaces

*   `CircuitToQuantikz`: Pure-Python converter that builds a LaTeX document string from a Cirq
    circuit object. Use this when you only need LaTeX source to include in a paper or compile
    yourself.

*   `render_circuit`: High-level helper that generates the LaTeX document, compiles it to PDF with
    `pdflatex`, converts the PDF to PNG with `pdftoppm`, saves any requested `.tex`/`.pdf`/`.png`
    outputs, and displays the PNG inline in Jupyter or Colab notebooks.

*   `GATE_STYLES_COLORFUL`: Default color-coded TikZ style mapping applied to common single-qubit
    gates, two-qubit gates, measurements, and noise channels.

## Prerequisites

Generating LaTeX source with `CircuitToQuantikz` (or calling `render_circuit(...,
run_pdflatex=False)`) requires only Cirq. Compiling diagrams to PDF or PNG with `render_circuit`
requires external tools on your `PATH`:

*   `pdflatex` with TikZ and the `quantikz` library (for example, `texlive-latex-extra` and
    `texlive-science` on Debian/Ubuntu, MacTeX on macOS, or TeX Live/MiKTeX on Windows) to produce
    PDF files.

*   `pdftoppm` from Poppler (`poppler-utils` on Debian/Ubuntu, `poppler` via Homebrew on macOS) to
    convert PDF files to PNG images.

*   `IPython` (optional) for displaying PNG images inline in Jupyter or Colab notebooks.

## Quick start

Here is an example of how you can generate a standalone LaTeX document with `CircuitToQuantikz`:

```python
import cirq
from cirq.contrib.quantikz import CircuitToQuantikz

q0, q1 = cirq.LineQubit.range(2)
circuit = cirq.Circuit(
    cirq.H(q0),
    cirq.CNOT(q0, q1),
    cirq.measure(q0, q1, key="m"),
)
latex = CircuitToQuantikz(circuit).generate_latex_document()
print(latex)
```

The above will output standalone LaTeX code that looks like this:

```latex
\documentclass[preview, border=2pt]{standalone}
% Core drawing packages
\usepackage{tikz}
\usetikzlibrary{quantikz} % Loads the quantikz library
% Optional useful TikZ libraries
\usetikzlibrary{fit, arrows.meta, decorations.pathreplacing, calligraphy}
% Font encoding and common math packages
\usepackage[T1]{fontenc}
\usepackage{amsmath}
\usepackage{amsfonts}
\usepackage{amssymb}
% --- Custom Preamble Injection Point ---
% --- End Custom Preamble ---
\begin{document}
\begin{quantikz}
\lstick{$q(0)$} & \gate[style={fill=yellow!20}]{H} & \ctrl{1} &
\meter[style={fill=gray!20}]{m} & \qw \\
\lstick{$q(1)$} & \qw & \targ{} & \meter[style={fill=gray!20}]{} \vqw{-1} & \qw
\end{quantikz}
\end{document}
```

You can also take the `circuit` object, save the Quantikz-based LaTeX code to a file, and directly
convert it to PDF and PNG formats (as well as display the PNG image inline in a notebook) with
`render_circuit`. Here is an example:

```python
from cirq.contrib.quantikz import render_circuit

render_circuit(
    circuit,
    output_tex_path="bell.tex",
    output_pdf_path="bell.pdf",
    output_png_path="bell.png",
    dpi=300,
)
```

To save only the `.tex` source without invoking `pdflatex`, pass `run_pdflatex=False` to
`render_circuit`. To compile to PDF without converting to PNG, pass `run_pdftoppm=False`
to the function.

## Customization

`CircuitToQuantikz` and `render_circuit` share options for layout, labeling, and styling:

*   Wire labels and ordering: set `wire_labels` to `"qid"` (default, string form of each
    `cirq.Qid`), `"q"` ($q_0, q_1, \dots$), or `"index"` ($0, 1, \dots$), and pass `qubit_order`
    to control wire order.

*   Folding long circuits: set `fold_at` to a positive integer to split the circuit into rows of at
    most `fold_at` moments each, repeating wire labels on the right of every row (`None` or `0`
    disables folding).

*   Parameters and precision: toggle `show_parameters` to show or hide angles and exponents, and
    adjust `float_precision_exps` and `float_precision_angles`.

*   Styles and gate names: pass `gate_styles` to replace `GATE_STYLES_COLORFUL` (use `{}` for plain
    unstyled boxes, or copy and override `GATE_STYLES_COLORFUL`), `gate_name_map` to map gate keys
    to custom LaTeX labels, and `quantikz_options` (such as `"column sep=0.8em, row sep=0.5em"`) for
    global `quantikz` environment options.

*   Preamble and postamble: inject extra LaTeX with `custom_preamble` and `custom_postamble`, or
    pass `preamble_template` to `CircuitToQuantikz.generate_latex_document` (for example, to load
    `\usetikzlibrary{quantikz2}` or a custom document class).

```python
from cirq.contrib.quantikz import CircuitToQuantikz, GATE_STYLES_COLORFUL

styles = {**GATE_STYLES_COLORFUL, "H": "style={fill=cyan!20}"}
converter = CircuitToQuantikz(
    circuit,
    gate_styles=styles,
    gate_name_map={"H": r"\mathrm{Had}"},
    wire_labels="q",
    fold_at=4,
    quantikz_options="column sep=0.8em, row sep=0.5em",
)
latex = converter.generate_latex_document()
```

## Limitations and security

*   Supported operations: gate operations, tagged operations, `cirq.ClassicallyControlledOperation`,
    and single-gate `cirq.If` are supported. Operations without an underlying gate (such as
    `cirq.CircuitOperation` and `cirq.While`) raise `ValueError`. Classical controls render
    `cirq.KeyCondition` references to prior measurements; other conditions or unresolved keys emit a
    warning and are omitted.

*   Untrusted input: qubit names and measurement keys are LaTeX-escaped (ASCII metacharacters,
    control characters, and `π`; other non-ASCII Unicode characters are passed through as-is and
    may require XeLaTeX/LuaLaTeX or custom preamble support), whereas gate names, `sympy.Symbol`
    names, `gate_name_map` values, `custom_preamble`, and `custom_postamble` are emitted as raw
    LaTeX so callers can pass math markup (such as `\alpha`). `pdflatex` runs with
    `-no-shell-escape`, which blocks shell execution (`\write18`) but does not prevent TeX file
    reads (e.g., `\input`); only compile diagrams from trusted circuits.

"""

from cirq.contrib.quantikz.circuit_to_latex_quantikz import (
    CircuitToQuantikz as CircuitToQuantikz,
    GATE_STYLES_COLORFUL as GATE_STYLES_COLORFUL,
)
from cirq.contrib.quantikz.circuit_to_latex_render import render_circuit as render_circuit

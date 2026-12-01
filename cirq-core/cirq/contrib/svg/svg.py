# pylint: disable=wrong-or-nonexistent-copyright-notice

from __future__ import annotations

import math
import numbers
from typing import cast, TYPE_CHECKING

import matplotlib.font_manager
import matplotlib.textpath

if TYPE_CHECKING:
    import cirq

QBLUE = '#1967d2'
FONT = matplotlib.font_manager.FontProperties()
EMPTY_MOMENT_COLWIDTH = float(21)  # assumed default column width
DEFAULT_BOX_PADDING = 5.0  # Minimum inner padding in px on each side of a gate label.

_SINGLE_CHAR_FONTSIZE = 18
_MULTI_CHAR_FONTSIZE = 14
_BOX_STROKE_WIDTH = 1
# Minimum content height (glyph height + box stroke) before adding 2 * box_padding.
# Covers all standard Cirq gate glyphs (18px capitals and 14px descenders/parentheses)
# without border clipping at box_padding=0 while keeping standard circuits at a uniform
# integer box height (26px at DEFAULT_BOX_PADDING=5.0).
_MIN_BOX_CONTENT_HEIGHT = 16.0
# Decoupled from box_padding so compact boxes do not shrink control dots below
# the 5 px radius when ref_boxheight is derived.
_CONTROL_RADIUS = 5.0
# Margin in px on each side of qubit labels (column 0).
_QUBIT_LABEL_PADDING = 5.0
# Wire symbols drawn as fixed-size marks rather than boxed text.
_UNBOXED_SYMBOLS = ('@', '×')


def _normalize_text(text: str) -> str:
    if '\n' in text:
        # https://github.com/quantumlib/Cirq/issues/4499
        # TODO: Visualize Custom MatrixGate
        return '?'
    # https://github.com/quantumlib/Cirq/issues/2905
    text = text.replace('[<virtual>]', '')
    text = text.replace('[cirq.VirtualTag()]', '')
    return text


def fixup_text(text: str) -> str:
    text = _normalize_text(text)
    text = text.replace('&', '&amp;')
    text = text.replace('<', '&lt;').replace('>', '&gt;')
    return text


def _validate_box_padding(box_padding: float) -> float:
    """Return `box_padding` as a validated float, or raise ValueError."""
    if not isinstance(box_padding, bool) and isinstance(box_padding, numbers.Real):
        try:
            value = float(box_padding)
        except OverflowError as exc:
            raise ValueError(
                f'box_padding must be a finite, non-negative real number: {box_padding!r}'
            ) from exc
        if math.isfinite(value) and math.isfinite(2.0 * value) and value >= 0:
            return 0.0 if value == 0 else value
    raise ValueError(f'box_padding must be a finite, non-negative real number: {box_padding!r}')


def _fontsize(text: str) -> int:
    """Return the font size in px used to draw a boxed gate label."""
    return _MULTI_CHAR_FONTSIZE if len(_normalize_text(text)) > 1 else _SINGLE_CHAR_FONTSIZE


def _get_text_extents(t: str, fontsize: float = _MULTI_CHAR_FONTSIZE) -> tuple[float, float]:
    """Return the measured (width, height) ink extents in px of normalized text `t`."""
    normalized = _normalize_text(t)
    if not normalized.strip():
        return 0.0, 0.0
    tp = matplotlib.textpath.TextPath((0, 0), normalized, size=fontsize, prop=FONT)
    bb = tp.get_extents()
    return float(bb.width), float(bb.height)


def _get_text_width(
    t: str,
    fontsize: float = _MULTI_CHAR_FONTSIZE,
    padding: float = _QUBIT_LABEL_PADDING,
    stroke_width: float = 0.0,
) -> float:
    """Return the width in px of `t` plus `stroke_width` and `padding` on each side."""
    if t == '':  # in case of an empty moment
        return EMPTY_MOMENT_COLWIDTH
    text_w, _ = _get_text_extents(t, fontsize=fontsize)
    return text_w + stroke_width + 2 * padding


def _derive_box_height(tdd: cirq.TextDiagramDrawer, box_padding: float) -> float:
    """Derive a uniform gate box height in px for `tdd` from `box_padding`."""
    max_boxed_h = 0.0
    for (xi, _), v in tdd.entries.items():
        if xi == 0 or v.text == '' or v.text in _UNBOXED_SYMBOLS:
            continue
        _, text_h = _get_text_extents(v.text, fontsize=_fontsize(v.text))
        max_boxed_h = max(max_boxed_h, text_h)
    content_height = max(_MIN_BOX_CONTENT_HEIGHT, max_boxed_h + _BOX_STROKE_WIDTH)
    return content_height + 2 * box_padding


def _rect(
    x: float,
    y: float,
    boxwidth: float,
    boxheight: float,
    fill: str = 'white',
    strokewidth: float = _BOX_STROKE_WIDTH,
):
    """Draw an SVG <rect> rectangle."""
    return (
        f'<rect x="{x}" y="{y}" width="{boxwidth}" height="{boxheight}" '
        f'stroke="black" fill="{fill}" stroke-width="{strokewidth}" />'
    )


def _text(
    x: float, y: float, text: str, fontsize: int = _MULTI_CHAR_FONTSIZE, baseline: str = 'middle'
):
    """Draw SVG <text> text."""
    return (
        f'<text x="{x}" y="{y}" dominant-baseline="{baseline}" '
        f'text-anchor="middle" font-size="{fontsize}px" '
        f'font-family="{FONT}">{fixup_text(text)}</text>'
    )


def _fit_horizontal(
    tdd: cirq.TextDiagramDrawer, ref_boxwidth: float, col_padding: float, box_padding: float
) -> tuple[list[float], list[float]]:
    """Figure out the horizontal spacing of columns to fit everything in.

    Returns:
        col_starts: a list of where (in pixels) each column starts.
        col_widths: a list of each column's width in pixels
    """
    max_xi = max(xi for xi, _ in tdd.entries.keys())
    max_xi = max(max_xi, max(cast(int, xi2) for _, _, xi2, _, _ in tdd.horizontal_lines))
    col_widths = [0.0] * (max_xi + 2)
    for (xi, _), v in tdd.entries.items():
        if xi == 0 or v.text == '':
            # Qubit labels keep their fixed margin; empty moments get EMPTY_MOMENT_COLWIDTH.
            tw = _get_text_width(v.text)
        elif v.text in _UNBOXED_SYMBOLS:
            tw = 0.0
        else:
            tw = _get_text_width(
                v.text,
                fontsize=_fontsize(v.text),
                padding=box_padding,
                stroke_width=_BOX_STROKE_WIDTH,
            )
        col_widths[xi] = max(col_widths[xi], ref_boxwidth, tw)

    for i in range(len(col_widths)):
        # horizontal_padding seems to only zero-out certain paddings
        # we use col_padding as a default
        padding = tdd.horizontal_padding.get(i, col_padding)
        col_widths[i] += padding

    col_starts = [0.0]
    for i in range(1, max_xi + 3):
        col_starts.append(col_starts[i - 1] + col_widths[i - 1])

    return col_starts, col_widths


def _fit_vertical(
    tdd: cirq.TextDiagramDrawer, ref_boxheight: float, row_padding: float
) -> tuple[list[float], list[float], dict[float, int]]:
    """Return data structures used to turn tdd vertical coordinates into
    well-spaced SVG coordinates.

    The eagle eyed coder may notice that this function is very
    similar to `_fit_horizontal`. That function was written first
    because horizontal spacing is very important for being able
    to see all the gates but vertical spacing is just for aesthetics.
    It wasn't until this function was written that I (mpharrigan)
    noticed that -- unlike the x-coordinates (which are all integers) --
    y-coordinates come in half-integers. Please use yi_map to convert
    TextDiagramDrawer y-values to y indices which can be used to index
    into row_starts and row_heights.

    See gh-2313 to track this (and other) hacks that could be improved.

    Returns:
        row_starts: A list that maps y indices to the starting y position
            (in SVG px)
        row_heights: A list that maps y indices to the height of each row
            (in SVG px). Y-index `yi` goes from row_starts[yi] to
            row_starts[yi] + row_heights[yi]
        yi_map:
            A mapping from half-integer TextDiagramDrawer coordinates
            to integer y indices. Apply this mapping before indexing into
            the former two return values (ie row_starts and row_heights)
    """
    # Note: y values come as half integers. Map to integers
    all_yis = sorted(
        {yi for _, yi in tdd.entries.keys()}
        | {yi1 for _, yi1, _, _, _ in tdd.vertical_lines}
        | {yi2 for _, _, yi2, _, _ in tdd.vertical_lines}
        | {yi for yi, _, _, _, _ in tdd.horizontal_lines}
    )
    yi_map = {yi: i for i, yi in enumerate(all_yis)}

    max_yi = max(yi_map[yi] for yi in all_yis)
    row_heights = [0.0] * (max_yi + 2)
    for _, yi in tdd.entries.keys():
        yi = yi_map[yi]
        row_heights[yi] = max(ref_boxheight, row_heights[yi])

    for yi_float in all_yis:
        row_heights[yi_map[yi_float]] += row_padding

    row_starts = [0.0]
    for i in range(1, max_yi + 3):
        row_starts.append(row_starts[i - 1] + row_heights[i - 1])

    return row_starts, row_heights, yi_map


def _debug_spacing(col_starts, row_starts):  # pragma: no cover
    """Return a string suitable for inserting inside an <svg> tag that
    draws green lines where columns and rows start. This is very useful
    if you're developing this code and are debugging spacing issues.
    """
    t = ''
    for i, cs in enumerate(col_starts):
        t += (
            f'<line id="cs-{i}" '
            f'x1="{cs}" x2="{cs}" y1="0" y2="{row_starts[-1]}" '
            f'stroke="green" stroke-width="1" />'
        )
    for i, rs in enumerate(row_starts):
        t += (
            f'<line id="rs-{i}" '
            f'x1="0" x2="{col_starts[-1]}" y1="{rs}" y2="{rs}" '
            f'stroke="green" stroke-width="1" />'
        )
    return t


def tdd_to_svg(
    tdd: cirq.TextDiagramDrawer,
    ref_boxwidth: float | None = None,
    ref_boxheight: float | None = None,
    col_padding: float = 20,
    row_padding: float = 10,
    *,
    box_padding: float = DEFAULT_BOX_PADDING,
) -> str:
    """Render a text diagram drawer as SVG.

    All lengths are in SVG user units (px).

    Args:
        tdd: The diagram to render.
        ref_boxwidth: Minimum width of a gate box. When None (default),
            derived from the resolved box height so single-character gates
            render as squares.
        ref_boxheight: Height of every gate box. When None (default),
            derived from `box_padding` and the tallest boxed label.
        col_padding: Horizontal space between adjacent columns.
        row_padding: Vertical space between adjacent rows.
        box_padding: Minimum inner whitespace (in SVG px) between a gate's
            label and each inner border of its box. The vertical minimum
            applies when `ref_boxheight` is None; an explicit `ref_boxheight`
            fixes box height directly.

    Returns:
        An SVG string representing the diagram.

    Raises:
        ValueError: If `box_padding` is not a finite, non-negative real number
            (or is a boolean).
    """
    box_padding = _validate_box_padding(box_padding)
    control_radius = _CONTROL_RADIUS if ref_boxheight is None else ref_boxheight / 8
    resolved_boxheight = (
        _derive_box_height(tdd, box_padding) if ref_boxheight is None else ref_boxheight
    )
    resolved_boxwidth = resolved_boxheight if ref_boxwidth is None else ref_boxwidth

    row_starts, row_heights, yi_map = _fit_vertical(
        tdd=tdd, ref_boxheight=resolved_boxheight, row_padding=row_padding
    )
    col_starts, col_widths = _fit_horizontal(
        tdd=tdd, ref_boxwidth=resolved_boxwidth, col_padding=col_padding, box_padding=box_padding
    )

    t = (
        f'<svg xmlns="http://www.w3.org/2000/svg" '
        f'width="{col_starts[-1]}" height="{row_starts[-1]}">'
    )

    # Developers: uncomment below to draw green lines to debug
    #             col_starts and row_starts
    # t += _debug_spacing(col_starts, row_starts)

    for yi, xi1, xi2, _, _ in tdd.horizontal_lines:
        xi1 = cast(int, xi1)
        xi2 = cast(int, xi2)
        x1 = col_starts[xi1] + col_widths[xi1] / 2
        x2 = col_starts[xi2] + col_widths[xi2] / 2

        yi = yi_map[yi]
        y = row_starts[yi] + row_heights[yi] / 2

        if xi1 == 0:
            # qubits start at far left and their wires shall be blue
            stroke = QBLUE
        else:
            stroke = 'black'  # pragma: no cover
        t += f'<line x1="{x1}" x2="{x2}" y1="{y}" y2="{y}" stroke="{stroke}" stroke-width="1" />'

    for xi, yi1, yi2, _, _ in tdd.vertical_lines:
        yi1 = yi_map[yi1]
        yi2 = yi_map[yi2]
        y1 = row_starts[yi1] + row_heights[yi1] / 2
        y2 = row_starts[yi2] + row_heights[yi2] / 2

        xi = cast(int, xi)
        x = col_starts[xi] + col_widths[xi] / 2
        t += f'<line x1="{x}" x2="{x}" y1="{y1}" y2="{y2}" stroke="black" stroke-width="1.5" />'

    for (xi, yi), v in tdd.entries.items():
        yi = yi_map[yi]

        x = col_starts[xi] + col_widths[xi] / 2
        y = row_starts[yi] + row_heights[yi] / 2

        boxheight = resolved_boxheight
        boxwidth = col_widths[xi] - tdd.horizontal_padding.get(xi, col_padding)
        boxx = x - boxwidth / 2
        boxy = y - boxheight / 2

        if xi == 0:
            # Qubits
            t += _rect(boxx, boxy, boxwidth, boxheight, strokewidth=0)
            t += _text(x, y, v.text)
            continue

        if v.text == '@':
            t += f'<circle cx="{x}" cy="{y}" r="{control_radius}" />'
            continue
        if v.text == '×':
            t += _text(x, y + 1.5, '×', fontsize=20)
            continue
        if v.text == '':
            continue

        t += _rect(boxx, boxy, boxwidth, boxheight)
        fontsize = _fontsize(v.text)
        # Single-character uppercase labels sit visibly high under 'middle' once
        # boxes are compact, so center them with 'central'; multi-character
        # labels with parentheses/descenders stay balanced under 'middle'.
        baseline = 'central' if fontsize == _SINGLE_CHAR_FONTSIZE else 'middle'
        t += _text(x, y, v.text, fontsize=fontsize, baseline=baseline)

    t += '</svg>'
    return t


def _validate_circuit(circuit: cirq.Circuit):
    if len(circuit) == 0:
        raise ValueError("Can't draw SVG diagram for empty circuits")


class SVGCircuit:
    """A wrapper around cirq.Circuit to enable rich display in a Jupyter
    notebook.

    Jupyter will display the result of the last line in a cell. Often,
    this is repr(o) for an object. This class defines a magic method
    which will cause the circuit to be displayed as an SVG image.

    Attributes:
        circuit: The circuit to display.
        box_padding: Minimum inner whitespace (in SVG px) between a gate's
            label and each inner border of its box. Can be reassigned before
            rendering; re-validated on `_repr_svg_()`.
    """

    def __init__(self, circuit: cirq.Circuit, *, box_padding: float = DEFAULT_BOX_PADDING):
        """Inits SVGCircuit.

        Args:
            circuit: The circuit to display.
            box_padding: Minimum inner whitespace (in SVG px) between a gate's
                label and each inner border of its box.

        Raises:
            ValueError: If `box_padding` is not a finite, non-negative real
                number (or is a boolean).
        """
        self.circuit = circuit
        self.box_padding = _validate_box_padding(box_padding)

    def _repr_svg_(self) -> str:
        return circuit_to_svg(self.circuit, box_padding=self.box_padding)


def circuit_to_svg(circuit: cirq.Circuit, *, box_padding: float = DEFAULT_BOX_PADDING) -> str:
    """Render a circuit as SVG.

    Args:
        circuit: The circuit to render.
        box_padding: Minimum inner whitespace (in SVG px) between a gate's
            label and each inner border of its box.

    Returns:
        An SVG string representing the circuit.

    Raises:
        ValueError: If the circuit is empty, or if `box_padding` is not a
            finite, non-negative real number (or is a boolean).
    """
    _validate_circuit(circuit)
    box_padding = _validate_box_padding(box_padding)
    tdd = circuit.to_text_diagram_drawer(transpose=False)
    if len(tdd.horizontal_lines) == 0:  # in circuits with no non-empty moments,return a blank SVG
        return '<svg></svg>'
    return tdd_to_svg(tdd, box_padding=box_padding)

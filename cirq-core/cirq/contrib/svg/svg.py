# pylint: disable=wrong-or-nonexistent-copyright-notice

from __future__ import annotations

from collections import defaultdict
from collections.abc import Iterable
from typing import cast, TYPE_CHECKING

import matplotlib.font_manager
import matplotlib.textpath

if TYPE_CHECKING:
    import cirq

FONT = matplotlib.font_manager.FontProperties()
EMPTY_MOMENT_COLWIDTH = float(21)  # assumed default column width
# Half-spacing between paired strokes of a doubled line; paired with
# stroke-width="1" this leaves a 2 px gap so the two lines stay visually distinct.
DOUBLED_LINE_OFFSET = 1.5


def fixup_text(text: str) -> str:
    if '\n' in text:
        # https://github.com/quantumlib/Cirq/issues/4499
        # TODO: Visualize Custom MatrixGate
        return '?'
    # https://github.com/quantumlib/Cirq/issues/2905
    text = text.replace('[<virtual>]', '')
    text = text.replace('[cirq.VirtualTag()]', '')
    text = text.replace('&', '&amp;')
    text = text.replace('<', '&lt;').replace('>', '&gt;')
    return text


def _get_text_width(t: str) -> float:
    if t == '':  # in case of an empty moment
        return EMPTY_MOMENT_COLWIDTH
    t = fixup_text(t)
    tp = matplotlib.textpath.TextPath((0, 0), t, size=14, prop=FONT)
    bb = tp.get_extents()
    return bb.width + 10


def _line(
    x1: float,
    y1: float,
    x2: float,
    y2: float,
    stroke: str = 'black',
    strokewidth: float = 1,
    *,
    doubled: bool = False,
) -> str:
    """Draw an SVG <line> segment, or two parallel segments if doubled.

    When `doubled` is True, assumes an axis-aligned segment and returns two
    concatenated `<line>` elements offset by ±DOUBLED_LINE_OFFSET along the
    perpendicular axis. Callers must ensure `strokewidth < 2 * DOUBLED_LINE_OFFSET`
    to preserve a visible gap between the paired lines.
    """
    if doubled:
        # Lines in circuit diagrams are axis-aligned; offset perpendicular to the line.
        dx, dy = (0.0, DOUBLED_LINE_OFFSET) if y1 == y2 else (DOUBLED_LINE_OFFSET, 0.0)
        return _line(
            x1 - dx, y1 - dy, x2 - dx, y2 - dy, stroke=stroke, strokewidth=strokewidth
        ) + _line(x1 + dx, y1 + dy, x2 + dx, y2 + dy, stroke=stroke, strokewidth=strokewidth)
    return (
        f'<line x1="{x1}" x2="{x2}" y1="{y1}" y2="{y2}" '
        f'stroke="{stroke}" stroke-width="{strokewidth}" />'
    )


def _rect(
    x: float,
    y: float,
    boxwidth: float,
    boxheight: float,
    fill: str = 'none',
    strokewidth: float = 1,
) -> str:
    """Draw an SVG <rect> rectangle."""
    return (
        f'<rect x="{x}" y="{y}" width="{boxwidth}" height="{boxheight}" '
        f'stroke="black" fill="{fill}" stroke-width="{strokewidth}" />'
    )


def _subtract_intervals(
    start: float, end: float, cutouts: Iterable[tuple[float, float]]
) -> list[tuple[float, float]]:
    """Return ascending sub-intervals of [min(start, end), max(start, end)] outside all cutouts."""
    cursor, limit = min(start, end), max(start, end)
    segments: list[tuple[float, float]] = []
    for c_start, c_end in sorted(cutouts):
        if c_start >= c_end or c_end <= cursor or c_start >= limit:
            continue
        if cursor < c_start:
            segments.append((cursor, c_start))
        cursor = max(cursor, c_end)
    if cursor < limit:
        segments.append((cursor, limit))
    return segments


def _text(x: float, y: float, text: str, fontsize: int = 14):
    """Draw SVG <text> text."""
    return (
        f'<text x="{x}" y="{y}" dominant-baseline="middle" '
        f'text-anchor="middle" font-size="{fontsize}px" '
        f'font-family="{FONT}">{fixup_text(text)}</text>'
    )


def _fit_horizontal(
    tdd: cirq.TextDiagramDrawer, ref_boxwidth: float, col_padding: float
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
        tw = _get_text_width(v.text)
        if tw > col_widths[xi]:
            col_widths[xi] = max(ref_boxwidth, tw)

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


def _render_entries(
    tdd: cirq.TextDiagramDrawer,
    col_starts: list[float],
    col_widths: list[float],
    row_starts: list[float],
    row_heights: list[float],
    yi_map: dict[float, int],
    ref_boxheight: float,
    col_padding: float,
) -> tuple[list[str], dict[int, list[tuple[float, float]]], dict[int, list[tuple[float, float]]]]:
    """Render diagram entries and collect per-row and per-column wire cutouts."""
    row_cutouts: defaultdict[int, list[tuple[float, float]]] = defaultdict(list)
    col_cutouts: defaultdict[int, list[tuple[float, float]]] = defaultdict(list)
    parts: list[str] = []

    for (xi, raw_yi), v in tdd.entries.items():
        yi = yi_map[raw_yi]
        x = col_starts[xi] + col_widths[xi] / 2
        y = row_starts[yi] + row_heights[yi] / 2

        # Pass-through symbols let wires cross underneath without clipping.
        if xi != 0:
            match v.text:
                case '@':
                    parts.append(f'<circle cx="{x}" cy="{y}" r="{ref_boxheight / 8}" />')
                    continue
                case '×':
                    parts.append(_text(x, y + 1.5, '×', fontsize=20))
                    continue
                case '':
                    continue

        boxheight = ref_boxheight
        boxwidth = col_widths[xi] - tdd.horizontal_padding.get(xi, col_padding)
        boxx = x - boxwidth / 2
        boxy = y - boxheight / 2
        row_cutouts[yi].append((boxx, boxx + boxwidth))
        col_cutouts[xi].append((boxy, boxy + boxheight))

        if xi == 0:
            # Qubits omit a <rect> but still register a cutout so wires start after the label.
            parts.append(_text(x, y, v.text))
            continue

        parts.append(_rect(boxx, boxy, boxwidth, boxheight))
        fontsize = 14 if len(v.text) > 1 and '\n' not in v.text else 18
        parts.append(_text(x, y, v.text, fontsize=fontsize))

    return parts, row_cutouts, col_cutouts


def tdd_to_svg(
    tdd: cirq.TextDiagramDrawer,
    ref_boxwidth: float = 40,
    ref_boxheight: float = 40,
    col_padding: float = 20,
    row_padding: float = 10,
) -> str:
    row_starts, row_heights, yi_map = _fit_vertical(
        tdd=tdd, ref_boxheight=ref_boxheight, row_padding=row_padding
    )
    col_starts, col_widths = _fit_horizontal(
        tdd=tdd, ref_boxwidth=ref_boxwidth, col_padding=col_padding
    )

    # Render entries first so wire segments can be clipped around transparent
    # boxes and qubit labels instead of relying on opaque white fills to hide wires.
    entry_parts, row_cutouts, col_cutouts = _render_entries(
        tdd=tdd,
        col_starts=col_starts,
        col_widths=col_widths,
        row_starts=row_starts,
        row_heights=row_heights,
        yi_map=yi_map,
        ref_boxheight=ref_boxheight,
        col_padding=col_padding,
    )

    svg_header = (
        f'<svg xmlns="http://www.w3.org/2000/svg" '
        f'width="{col_starts[-1]}" height="{row_starts[-1]}">'
    )
    svg_parts: list[str] = [svg_header]

    # Developers: uncomment below to draw green lines to debug
    #             col_starts and row_starts
    # svg_parts.append(_debug_spacing(col_starts, row_starts))

    for raw_yi, xi1, xi2, _, doubled in tdd.horizontal_lines:
        xi1 = cast(int, xi1)
        xi2 = cast(int, xi2)
        x1 = col_starts[xi1] + col_widths[xi1] / 2
        x2 = col_starts[xi2] + col_widths[xi2] / 2

        yi = yi_map[raw_yi]
        y = row_starts[yi] + row_heights[yi] / 2

        for seg_x1, seg_x2 in _subtract_intervals(x1, x2, row_cutouts.get(yi, ())):
            svg_parts.append(_line(seg_x1, y, seg_x2, y, doubled=doubled))

    for raw_xi, yi1, yi2, _, doubled in tdd.vertical_lines:
        yi1 = yi_map[yi1]
        yi2 = yi_map[yi2]
        y1 = row_starts[yi1] + row_heights[yi1] / 2
        y2 = row_starts[yi2] + row_heights[yi2] / 2

        xi = cast(int, raw_xi)
        x = col_starts[xi] + col_widths[xi] / 2

        for seg_y1, seg_y2 in _subtract_intervals(y1, y2, col_cutouts.get(xi, ())):
            # Use stroke-width="1" for doubled lines so the paired lines stay separated by a gap.
            svg_parts.append(
                _line(x, seg_y1, x, seg_y2, strokewidth=1 if doubled else 3, doubled=doubled)
            )

    svg_parts.extend(entry_parts)
    svg_parts.append('</svg>')
    return ''.join(svg_parts)


def _validate_circuit(circuit: cirq.Circuit):
    if len(circuit) == 0:
        raise ValueError("Can't draw SVG diagram for empty circuits")


class SVGCircuit:
    """A wrapper around cirq.Circuit to enable rich display in a Jupyter
    notebook.

    Jupyter will display the result of the last line in a cell. Often,
    this is repr(o) for an object. This class defines a magic method
    which will cause the circuit to be displayed as an SVG image.
    """

    def __init__(self, circuit: cirq.Circuit):
        self.circuit = circuit

    def _repr_svg_(self) -> str:
        return circuit_to_svg(self.circuit)


def circuit_to_svg(circuit: cirq.Circuit) -> str:
    """Render a circuit as SVG."""
    _validate_circuit(circuit)
    tdd = circuit.to_text_diagram_drawer(transpose=False)
    if len(tdd.horizontal_lines) == 0:  # in circuits with no non-empty moments,return a blank SVG
        return '<svg></svg>'
    return tdd_to_svg(tdd)

# pylint: disable=wrong-or-nonexistent-copyright-notice

from __future__ import annotations

import math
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
# Clear space (px) left in a horizontal wire on each side of a vertical line
# that crosses it without interacting.
CROSSING_GAP = 4.0
HORIZONTAL_LINE_STROKE_WIDTH = 1
VERTICAL_LINE_STROKE_WIDTH = 3
DOUBLED_VERTICAL_LINE_STROKE_WIDTH = 1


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


def _split_segment(
    start: float, end: float, cuts: Iterable[tuple[float, float]]
) -> list[tuple[float, float]]:
    """Removes gap intervals from the 1-D span [min(start, end), max(start, end)].

    Overlapping or touching cuts are merged, and all cuts are clipped to the
    span. Only strictly positive-length surviving segments are returned.

    Args:
        start: One endpoint of the span.
        end: The other endpoint of the span.
        cuts: Gap intervals to remove, each as ``(cut_start, cut_end)``.

    Returns:
        Surviving ``(seg_start, seg_end)`` segments in increasing order.
    """
    lo, hi = (start, end) if start <= end else (end, start)
    segments: list[tuple[float, float]] = []
    pos = lo
    for cut_lo, cut_hi in sorted(cuts):
        if cut_lo >= cut_hi or cut_hi <= pos or cut_lo >= hi:
            continue
        if cut_lo > pos:
            segments.append((pos, cut_lo))
        pos = max(pos, cut_hi)
    if pos < hi:
        segments.append((pos, hi))
    return segments


def _crossing_columns(
    tdd: cirq.TextDiagramDrawer, y: float, x1: float, x2: float
) -> dict[float, bool]:
    """Finds columns where vertical lines cross a horizontal line without interacting.

    A crossing at ``(x, y)`` is non-interacting when ``(x, y)`` lies strictly
    inside both lines and the diagram has no entry at ``(x, y)``. Endpoints
    (T-junctions, moment-group corners) and cells holding any entry (control
    dots, gate boxes, swap crosses, or empty wire symbols ``''``) represent
    interactions and are excluded.

    Args:
        tdd: The text diagram being rendered.
        y: Raw TDD row coordinate of the horizontal line.
        x1: One raw TDD column endpoint of the horizontal line.
        x2: The other raw TDD column endpoint of the horizontal line.

    Returns:
        Mapping from raw TDD column coordinates to whether any crossing
        vertical line in that column is doubled.
    """
    x_lo, x_hi = (x1, x2) if x1 <= x2 else (x2, x1)
    columns: dict[float, bool] = {}
    for vx, vy1, vy2, _, v_doubled in tdd.vertical_lines:
        y_lo, y_hi = (vy1, vy2) if vy1 <= vy2 else (vy2, vy1)
        if x_lo < vx < x_hi and y_lo < y < y_hi and (vx, y) not in tdd.entries:
            columns[vx] = columns.get(vx, False) or v_doubled
    return columns


def _rect(
    x: float,
    y: float,
    boxwidth: float,
    boxheight: float,
    fill: str = 'white',
    strokewidth: float = 1,
):
    """Draw an SVG <rect> rectangle."""
    return (
        f'<rect x="{x}" y="{y}" width="{boxwidth}" height="{boxheight}" '
        f'stroke="black" fill="{fill}" stroke-width="{strokewidth}" />'
    )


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


def tdd_to_svg(
    tdd: cirq.TextDiagramDrawer,
    ref_boxwidth: float = 40,
    ref_boxheight: float = 40,
    col_padding: float = 20,
    row_padding: float = 10,
    crossing_gap: float = CROSSING_GAP,
) -> str:
    """Render a TextDiagramDrawer as an SVG string.

    Args:
        tdd: The text diagram drawer to render.
        ref_boxwidth: Minimum width of a gate box, in px.
        ref_boxheight: Height of a gate box, in px.
        col_padding: Default horizontal space between columns, in px.
        row_padding: Vertical space between rows, in px.
        crossing_gap: Clear space in px left in a horizontal line on each side
            of a vertical line that crosses it without interacting. Pass ``0``
            to draw horizontal lines unbroken.

    Returns:
        An SVG document string representing ``tdd``.

    Raises:
        ValueError: If ``crossing_gap`` is negative or not finite.
    """
    if not math.isfinite(crossing_gap) or crossing_gap < 0:
        raise ValueError(f'crossing_gap must be finite and non-negative, got {crossing_gap!r}.')

    row_starts, row_heights, yi_map = _fit_vertical(
        tdd=tdd, ref_boxheight=ref_boxheight, row_padding=row_padding
    )
    col_starts, col_widths = _fit_horizontal(
        tdd=tdd, ref_boxwidth=ref_boxwidth, col_padding=col_padding
    )

    def col_x(xi: float) -> float:
        idx = int(xi)
        return col_starts[idx] + col_widths[idx] / 2

    def row_y(yi: float) -> float:
        idx = yi_map[yi]
        return row_starts[idx] + row_heights[idx] / 2

    t = (
        f'<svg xmlns="http://www.w3.org/2000/svg" '
        f'width="{col_starts[-1]}" height="{row_starts[-1]}">'
    )

    # Developers: uncomment below to draw green lines to debug
    #             col_starts and row_starts
    # t += _debug_spacing(col_starts, row_starts)

    single_half_opening = VERTICAL_LINE_STROKE_WIDTH / 2 + crossing_gap
    doubled_half_opening = (
        DOUBLED_LINE_OFFSET + DOUBLED_VERTICAL_LINE_STROKE_WIDTH / 2 + crossing_gap
    )

    for yi, xi1, xi2, _, doubled in tdd.horizontal_lines:
        x1 = col_x(xi1)
        x2 = col_x(xi2)
        y = row_y(yi)

        crossing_cols = _crossing_columns(tdd, yi, xi1, xi2) if crossing_gap > 0 else {}
        if crossing_cols:
            cuts = []
            for vx, v_doubled in crossing_cols.items():
                half = doubled_half_opening if v_doubled else single_half_opening
                cx = col_x(vx)
                cuts.append((cx - half, cx + half))
            segments = _split_segment(x1, x2, cuts)
        else:
            # Preserve exact endpoint order when no gaps cut the wire so
            # crossing_gap=0 and crossing-free wires stay byte-identical to main.
            segments = [(x1, x2)]
        for seg_x1, seg_x2 in segments:
            t += _line(
                seg_x1, y, seg_x2, y, strokewidth=HORIZONTAL_LINE_STROKE_WIDTH, doubled=doubled
            )

    for xi, yi1, yi2, _, doubled in tdd.vertical_lines:
        x = col_x(xi)
        y1 = row_y(yi1)
        y2 = row_y(yi2)
        # Use stroke-width="1" for doubled lines so the paired lines stay separated by a clear gap.
        strokewidth = DOUBLED_VERTICAL_LINE_STROKE_WIDTH if doubled else VERTICAL_LINE_STROKE_WIDTH
        t += _line(x, y1, x, y2, strokewidth=strokewidth, doubled=doubled)

    for (xi, yi), v in tdd.entries.items():
        x = col_x(xi)
        y = row_y(yi)

        boxheight = ref_boxheight
        boxwidth = col_widths[xi] - tdd.horizontal_padding.get(xi, col_padding)
        boxx = x - boxwidth / 2
        boxy = y - boxheight / 2

        if xi == 0:
            # Qubits
            t += _rect(boxx, boxy, boxwidth, boxheight, strokewidth=0)
            t += _text(x, y, v.text)
            continue

        if v.text == '@':
            t += f'<circle cx="{x}" cy="{y}" r="{ref_boxheight / 8}" />'
            continue
        if v.text == '×':
            t += _text(x, y + 1.5, '×', fontsize=20)
            continue
        if v.text == '':
            continue

        t += _rect(boxx, boxy, boxwidth, boxheight)
        fontsize = 14 if len(v.text) > 1 and '\n' not in v.text else 18
        t += _text(x, y, v.text, fontsize=fontsize)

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

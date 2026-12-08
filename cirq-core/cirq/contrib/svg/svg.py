# pylint: disable=wrong-or-nonexistent-copyright-notice

from __future__ import annotations

import collections
import functools
import math
import re
from collections.abc import Collection, Iterable, Mapping
from typing import cast, TYPE_CHECKING

import matplotlib.font_manager
import matplotlib.textpath

if TYPE_CHECKING:
    import cirq

FONT = matplotlib.font_manager.FontProperties()
EMPTY_MOMENT_COLWIDTH = float(21)  # assumed default column width

_BOX_PADDING = 5.0  # Minimum inner padding in px on each side of a gate label.
_SINGLE_CHAR_FONTSIZE = 18
_MULTI_CHAR_FONTSIZE = 14
# Minimum content height (glyph height + 1 px box stroke) before adding 2 * _BOX_PADDING.
# Covers standard Cirq gate glyphs (18px capitals and 14px descenders & parentheses) without
# border clipping while keeping standard circuits at a uniform integer box height.
_MIN_BOX_CONTENT_HEIGHT = 16.0
# Reference cell size (legacy 40 px default) decoupled from derived box height so compact boxes do
# not shrink control dots or circled-plus targets when ref_boxwidth/ref_boxheight are derived.
_DEFAULT_SYMBOL_SCALE = 40.0
# Wire symbols drawn as fixed-size marks rather than boxed text.
_UNBOXED_SYMBOLS = ('@', '×')
# Base Cirq quantum control prefixes: '@' (standard / SumOfProducts), '(-@)'
# (negated-Z PauliInteractionGate), or '(0)'/'(0,1)' (ProductOfSums), followed
# only by end-of-string or a wrapper/name delimiter ('[' or '('), never '^'.
_CONTROL_PREFIX_RE = re.compile(r'^(?:@|\(-@\)|\(\d+(?:,\d+)*\))(?=$|[\[(])')
_CONTROL_EXPONENT_RE = re.compile(r'[@)\]]\^')
# Half-spacing between paired strokes of a doubled line; paired with
# stroke-width="1" this leaves a 2 px gap so the two lines stay visually distinct.
DOUBLED_LINE_OFFSET = 1.5
# Clear space (px) left in a horizontal wire on each side of a vertical line
# that crosses it without interacting.
CROSSING_GAP = 4.0
HORIZONTAL_LINE_STROKE_WIDTH = 1
VERTICAL_LINE_STROKE_WIDTH = 3
DOUBLED_VERTICAL_LINE_STROKE_WIDTH = 1
_METER_REF_BOX_SIZE = 40.0
_METER_KEY_FONTSIZE = 12
# Match plain ('M') and non-whitespace keyed ("M('key')") measurement labels,
# leaving annotated variants (!M, ?M, M(''), M(X), M[tag]) as boxed text.
_MEASUREMENT_RE = re.compile(
    r"""
    \A                 # Start of string (unlike ^/$, \A/\Z reject trailing newlines).
    M                  # Literal measurement gate symbol.
    (?:                # Optional keyed suffix "('key')":
        \('            #   Opening delimiter "('".
        (?!.*'\).)     #   Reject interior "')" followed by text, e.g. "M('a')(While=k')".
        (              #   Capture the key (single-line, at least one non-whitespace char):
            [^\S\n]*   #     Optional leading horizontal whitespace.
            \S         #     At least one non-whitespace character.
            .*         #     Remainder of the key (does not cross newlines).
        )
        '\)            #   Closing delimiter "')".
    )?
    \Z                 # End of string.
    """,
    re.VERBOSE,
)


def _strip_virtual_tags(text: str) -> str:
    # https://github.com/quantumlib/Cirq/issues/2905
    return text.replace('[<virtual>]', '').replace('[cirq.VirtualTag()]', '')


def _normalize_text(text: str) -> str:
    if '\n' in text:
        # https://github.com/quantumlib/Cirq/issues/4499
        # TODO: Visualize Custom MatrixGate
        return '?'
    return _strip_virtual_tags(text)


def fixup_text(text: str) -> str:
    text = _normalize_text(text)
    text = text.replace('&', '&amp;')
    text = text.replace('<', '&lt;').replace('>', '&gt;')
    return text


def _is_quantum_control_symbol(text: str) -> bool:
    """Return True if `text` is a Cirq quantum control symbol without an exponent."""
    return (
        '\n' not in text
        and _CONTROL_PREFIX_RE.match(text) is not None
        and text[-1] in '@)]'
        and _CONTROL_EXPONENT_RE.search(text) is None
    )


def _controlled_x_targets(tdd: cirq.TextDiagramDrawer) -> set[tuple[float, float]]:
    """Return `(x, y)` coordinates of single-target quantum-controlled `X` cells.

    Operates purely on `TextDiagramDrawer` symbols so `svg.py` stays decoupled
    from `cirq.ops` and supports direct `tdd_to_svg` callers. Requires strictly
    one `'X'` and at least one quantum control on a vertical connector span
    (allowing classical-control `'^'` markers alongside quantum controls, while
    keeping purely classical `X` and multi-`'X'` spans boxed).
    """
    by_col: dict[float, list[tuple[float, str]]] = collections.defaultdict(list)
    for (xi, yi), entry in tdd.entries.items():
        if xi != 0 and (text := _strip_virtual_tags(entry.text)):
            by_col[xi].append((yi, text))

    targets: set[tuple[float, float]] = set()
    for line in tdd.vertical_lines:
        if line.x == 0 or line.y1 == line.y2:
            continue
        y_lo, y_hi = min(line.y1, line.y2), max(line.y1, line.y2)
        span = [(yi, text) for yi, text in by_col.get(line.x, ()) if y_lo <= yi <= y_hi]
        x_ys = [yi for yi, text in span if text == 'X']
        controls = [text for _, text in span if text not in ('X', '^')]
        if len(x_ys) == 1 and controls and all(_is_quantum_control_symbol(t) for t in controls):
            targets.add((line.x, x_ys[0]))
    return targets


def _fontname(font: matplotlib.font_manager.FontProperties) -> str:
    """Return the SVG `font-family` string for `font`."""
    return ', '.join(font.get_family()) or font.get_name()


def _fontsize(text: str) -> int:
    """Return the font size in px used to draw a boxed gate label."""
    return _MULTI_CHAR_FONTSIZE if len(_normalize_text(text)) > 1 else _SINGLE_CHAR_FONTSIZE


@functools.lru_cache(maxsize=1024)
def _measure_text_extents(normalized: str, fontsize: float, _font_key: str) -> tuple[float, float]:
    tp = matplotlib.textpath.TextPath((0, 0), normalized, size=fontsize, prop=FONT)
    bb = tp.get_extents()
    return float(bb.width), float(bb.height)


def _get_text_extents(t: str, fontsize: float = _MULTI_CHAR_FONTSIZE) -> tuple[float, float]:
    """Return the measured (width, height) ink extents in px of normalized text `t`."""
    normalized = _normalize_text(t)
    if not normalized.strip():
        return 0.0, 0.0
    return _measure_text_extents(normalized, fontsize, str(FONT))


def _get_text_width(
    t: str, fontsize: float = _MULTI_CHAR_FONTSIZE, stroke_width: float = 0.0
) -> float:
    """Return the width in px of `t` plus `stroke_width` and `_BOX_PADDING` on each side."""
    if _normalize_text(t) == '':  # in case of an empty moment or virtual-tag-only entry
        return EMPTY_MOMENT_COLWIDTH
    text_w, _ = _get_text_extents(t, fontsize)
    return text_w + stroke_width + 2 * _BOX_PADDING


def _is_boxed_gate(
    xi: int,
    yi: float,
    clean_text: str,
    controlled_x_targets: set[tuple[float, float]],
    qudit_rows: Collection[float],
) -> bool:
    """Return True if the entry at `(xi, yi)` is drawn inside a gate box."""
    return not (
        xi == 0
        or clean_text == ''
        or clean_text in _UNBOXED_SYMBOLS
        or (clean_text == '(0)' and yi not in qudit_rows)
        or (xi, yi) in controlled_x_targets
    )


def _derive_box_height(
    clean_texts: Mapping[tuple[int, int], str],
    controlled_x_targets: set[tuple[float, float]],
    qudit_rows: Collection[float] = (),
    measurements: Collection[tuple[int, int]] = (),
) -> float:
    """Derive a uniform gate box height in px using `_BOX_PADDING`."""
    max_text_h = max(
        (
            _get_text_extents(text, _fontsize(text))[1]
            for (xi, yi), text in clean_texts.items()
            if (xi, yi) not in measurements
            and _is_boxed_gate(xi, yi, text, controlled_x_targets, qudit_rows)
        ),
        default=0.0,
    )
    return max(_MIN_BOX_CONTENT_HEIGHT, max_text_h + 1) + 2 * _BOX_PADDING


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
        cuts: Gap intervals to remove, each as `(cut_start, cut_end)`.

    Returns:
        Surviving `(seg_start, seg_end)` segments in increasing order.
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

    A crossing at `(x, y)` is non-interacting when `(x, y)` lies strictly
    inside both lines and the diagram has no entry at `(x, y)`. Endpoints
    (T-junctions, moment-group corners) and cells holding any entry (control
    dots, gate boxes, swap crosses, or empty wire symbols `''`) represent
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


def _meter(x: float, y: float, scale: float = 1.0, strokewidth: float = 1) -> str:
    """Draw an SVG meter symbol (arc and needle) relative to center (x, y).

    Coordinates are calibrated to a 40x40 gate box at `scale=1.0` and scale
    proportionally for other box sizes.
    """
    r = 16 * scale
    return (
        f'<path d="M {x - 14 * scale} {y + 1.5 * scale} A {r} {r} 0 0 1 {x + 14 * scale} '
        f'{y + 1.5 * scale} M {x} {y + 9.5 * scale} L {x + 12 * scale} {y - 9.5 * scale}" '
        f'fill="none" stroke="black" stroke-width="{strokewidth}" />'
    )


def _render_measurement(
    x: float, y: float, key: str | None, scale: float, key_fontsize: int
) -> str:
    """Render a meter icon and optional key label centered in a gate box at (x, y)."""
    if key is None:
        return _meter(x, y, scale)
    # Shift the meter upward and place the key below it so both fit within the
    # 40x40 reference box (needle spans [-9.5, +9.5] relative to meter center).
    return _meter(x, y - 6.0 * scale, scale) + _text(
        x, y + 12.5 * scale, key, fontsize=key_fontsize
    )


def _text(
    x: float, y: float, text: str, fontsize: int = _MULTI_CHAR_FONTSIZE, baseline: str = 'middle'
):
    """Draw SVG <text> text."""
    return (
        f'<text x="{x}" y="{y}" dominant-baseline="{baseline}" '
        f'text-anchor="middle" font-size="{fontsize}px" '
        f'font-family="{_fontname(FONT)}">{fixup_text(text)}</text>'
    )


def _circled_plus(x: float, y: float, boxwidth: float, boxheight: float) -> str:
    """Draw a circled-plus (⊕) SVG symbol centered at (x, y)."""
    # At default 40x40 cells: diameter=18px (r=9px, matching 18px box letters), stroke=2px.
    scale = min(boxwidth, boxheight)
    r = round(0.225 * scale, 2)
    sw = round(0.05 * scale, 2)
    cx, cy = round(x, 2), round(y, 2)
    return (
        f'<circle cx="{cx}" cy="{cy}" r="{r}" stroke="black" fill="white" stroke-width="{sw}" />'
        f'<line x1="{round(cx - r, 2)}" y1="{cy}" x2="{round(cx + r, 2)}" y2="{cy}" '
        f'stroke="black" stroke-width="{sw}" />'
        f'<line x1="{cx}" y1="{round(cy - r, 2)}" x2="{cx}" y2="{round(cy + r, 2)}" '
        f'stroke="black" stroke-width="{sw}" />'
    )


def _fit_horizontal(
    tdd: cirq.TextDiagramDrawer,
    ref_boxwidth: float,
    col_padding: float,
    controlled_x_targets: set[tuple[float, float]],
    clean_texts: Mapping[tuple[int, int], str],
    measurements: Mapping[tuple[int, int], str | None],
    key_fontsize: int,
    qudit_rows: Collection[float] = (),
) -> tuple[list[float], list[float]]:
    """Figure out the horizontal spacing of columns to fit everything in.

    Returns:
        col_starts: a list of where (in pixels) each column starts.
        col_widths: a list of each column's width in pixels
    """
    max_xi = max(xi for xi, _ in clean_texts.keys())
    max_xi = max(max_xi, max(cast(int, xi2) for _, _, xi2, _, _ in tdd.horizontal_lines))
    col_widths = [0.0] * (max_xi + 2)
    for (xi, yi), text in clean_texts.items():
        if (xi, yi) in measurements:
            key = measurements[(xi, yi)]
            tw = 0.0 if key is None else _get_text_width(key, fontsize=key_fontsize, stroke_width=1)
        elif _is_boxed_gate(xi, yi, text, controlled_x_targets, qudit_rows):
            tw = _get_text_width(text, fontsize=_fontsize(text), stroke_width=1)
        elif xi == 0 or text == '':
            # Qubit labels keep their fixed margin; empty moments get EMPTY_MOMENT_COLWIDTH.
            tw = _get_text_width(text)
        else:
            tw = 0.0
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
    crossing_gap: float = CROSSING_GAP,
    *,
    qudit_rows: Collection[float] = (),
) -> str:
    """Render a text diagram drawer as SVG.

    All lengths are in SVG user units (px).

    Args:
        tdd: The diagram to render.
        ref_boxwidth: Minimum width of a gate box. When None (default),
            derived from the resolved box height so single-character gates
            render as squares.
        ref_boxheight: Height of every gate box. When None (default),
            derived from the tallest boxed label plus inner box padding.
        col_padding: Horizontal space between adjacent columns.
        row_padding: Vertical space between adjacent rows.
        crossing_gap: Clear space in px left in a horizontal line on each side
            of a vertical line that crosses it without interacting. Pass `0`
            to draw horizontal lines unbroken.
        qudit_rows: Row y-coordinates of non-qubit wires (dimension != 2) on
            which `(0)` controls should remain boxed text rather than open
            control circles.

    Returns:
        An SVG string representing the diagram.

    Raises:
        ValueError: If `crossing_gap` is negative or not finite.
    """
    if not math.isfinite(crossing_gap) or crossing_gap < 0:
        raise ValueError(f'crossing_gap must be finite and non-negative, got {crossing_gap!r}.')

    controlled_x_targets = _controlled_x_targets(tdd)
    clean_texts = {pos: _strip_virtual_tags(v.text) for pos, v in tdd.entries.items()}
    measurements = {
        pos: m.group(1)
        for pos, text in clean_texts.items()
        if pos[0] != 0 and (m := _MEASUREMENT_RE.match(text))
    }
    symbol_scale = _DEFAULT_SYMBOL_SCALE if ref_boxheight is None else ref_boxheight
    control_radius = symbol_scale / 8
    resolved_boxheight = (
        _derive_box_height(
            clean_texts, controlled_x_targets, qudit_rows=qudit_rows, measurements=measurements
        )
        if ref_boxheight is None
        else ref_boxheight
    )
    resolved_boxwidth = resolved_boxheight if ref_boxwidth is None else ref_boxwidth
    meter_scale = min(resolved_boxwidth, resolved_boxheight) / _METER_REF_BOX_SIZE
    meter_key_fontsize = max(1, round(_METER_KEY_FONTSIZE * meter_scale))

    row_starts, row_heights, yi_map = _fit_vertical(
        tdd=tdd, ref_boxheight=resolved_boxheight, row_padding=row_padding
    )
    col_starts, col_widths = _fit_horizontal(
        tdd=tdd,
        ref_boxwidth=resolved_boxwidth,
        col_padding=col_padding,
        controlled_x_targets=controlled_x_targets,
        clean_texts=clean_texts,
        measurements=measurements,
        key_fontsize=meter_key_fontsize,
        qudit_rows=qudit_rows,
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

    for (xi, yi), text in clean_texts.items():
        x = col_x(xi)
        y = row_y(yi)

        boxheight = resolved_boxheight
        boxwidth = col_widths[xi] - tdd.horizontal_padding.get(xi, col_padding)
        boxx = x - boxwidth / 2
        boxy = y - boxheight / 2

        if xi == 0:
            # Qubits
            t += _rect(boxx, boxy, boxwidth, boxheight, strokewidth=0)
            t += _text(x, y, text)
            continue

        if text == '@':
            t += f'<circle cx="{x}" cy="{y}" r="{control_radius}" />'
            continue
        if text == '(0)' and yi not in qudit_rows:
            stroke_width = 1.5
            r = control_radius - stroke_width / 2
            t += (
                f'<circle cx="{x}" cy="{y}" r="{r}" '
                f'stroke="black" fill="white" stroke-width="{stroke_width}" />'
            )
            continue
        if text == '×':
            t += _text(x, y + 1.5, '×', fontsize=20)
            continue
        if text == '':
            continue
        if (xi, yi) in controlled_x_targets:
            cp_w = (
                _DEFAULT_SYMBOL_SCALE
                if ref_boxheight is None and ref_boxwidth is None
                else boxwidth
            )
            t += _circled_plus(x, y, cp_w, symbol_scale)
            continue

        t += _rect(boxx, boxy, boxwidth, boxheight)
        if (xi, yi) in measurements:
            t += _render_measurement(x, y, measurements[(xi, yi)], meter_scale, meter_key_fontsize)
        else:
            fontsize = _fontsize(text)
            # Single-character uppercase labels sit visibly high under 'middle' once
            # boxes are compact, so center them with 'central'; multi-character
            # labels with parentheses/descenders stay balanced under 'middle'.
            baseline = 'central' if fontsize == _SINGLE_CHAR_FONTSIZE else 'middle'
            t += _text(x, y, text, fontsize=fontsize, baseline=baseline)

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
    """

    def __init__(self, circuit: cirq.Circuit):
        """Inits SVGCircuit.

        Args:
            circuit: The circuit to display.
        """
        self.circuit = circuit

    def _repr_svg_(self) -> str:
        return circuit_to_svg(self.circuit)


def circuit_to_svg(circuit: cirq.Circuit) -> str:
    """Render a circuit as SVG.

    Args:
        circuit: The circuit to render.

    Returns:
        An SVG string representing the circuit.

    Raises:
        ValueError: If the circuit is empty.
    """
    _validate_circuit(circuit)
    tdd = circuit.to_text_diagram_drawer(transpose=False)
    if len(tdd.horizontal_lines) == 0:  # in circuits with no non-empty moments,return a blank SVG
        return '<svg></svg>'
    qubit_ys = sorted({h.y for h in tdd.horizontal_lines if h.x1 == 0 and not h.doubled})
    qudit_rows = {y for y, q in zip(qubit_ys, sorted(circuit.all_qubits())) if q.dimension != 2}
    return tdd_to_svg(tdd, qudit_rows=qudit_rows)

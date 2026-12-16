# pylint: disable=wrong-or-nonexistent-copyright-notice

from __future__ import annotations

import bisect
import collections
import functools
import html
import math
import os
import re
from collections.abc import Collection, Iterable, Mapping, Sequence
from typing import cast, TYPE_CHECKING

import matplotlib.font_manager
import matplotlib.textpath
import sympy

from cirq import protocols, value

if TYPE_CHECKING:
    from typing import Literal

    import cirq

    _FontKey = tuple[
        tuple[str, ...],
        Literal['normal', 'italic', 'oblique'],
        Literal['normal', 'small-caps'],
        int | str,
        int | str,
        str | os.PathLike[str] | None,
    ]
    _ExtentsCache = dict[tuple[str, float, _FontKey], tuple[float, float]]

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
_TRANSPARENT_VALUES = frozenset({'transparent', 'none'})
_MIN_SEGMENT_LENGTH = 1e-9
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
    (ignoring classical-control markers on doubled rows and `'^'` symbols, while
    keeping purely classical `X` and multi-`'X'` spans boxed).
    """
    classical_rows = {h.y for h in tdd.horizontal_lines if h.doubled}
    by_col: dict[float, list[tuple[float, str]]] = collections.defaultdict(list)
    for (xi, yi), entry in tdd.entries.items():
        if xi != 0 and yi not in classical_rows and (text := _strip_virtual_tags(entry.text)):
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


def _fontsize(text: str) -> int:
    """Return the font size in px used to draw a boxed gate label."""
    return _MULTI_CHAR_FONTSIZE if len(_normalize_text(text)) > 1 else _SINGLE_CHAR_FONTSIZE


def _font_key(font: matplotlib.font_manager.FontProperties | None = None) -> _FontKey:
    """Return a hashable key for `font` (or module-level `FONT`) excluding size."""
    f = font or FONT
    return (
        tuple(f.get_family()),
        f.get_style(),
        f.get_variant(),
        f.get_weight(),
        f.get_stretch(),
        cast(str | os.PathLike[str] | None, f.get_file()),
    )


@functools.lru_cache(maxsize=16)
def _unit_font_properties(font_key: _FontKey) -> matplotlib.font_manager.FontProperties:
    family, style, variant, weight, stretch, fname = font_key
    return matplotlib.font_manager.FontProperties(
        family=family,
        style=style,
        variant=variant,
        weight=weight,
        stretch=stretch,
        size=1.0,
        fname=fname,
    )


@functools.lru_cache(maxsize=2048)
def _glyph_metrics(char: str, font_key: _FontKey) -> tuple[float, float, float]:
    """Return unit-size `(advance, y_min, y_max)` for `char` via Matplotlib's `TextToPath`."""
    w, h, d = matplotlib.textpath.text_to_path.get_text_width_height_descent(
        char, _unit_font_properties(font_key), ismath=False
    )
    return w, -d, h - d


@functools.lru_cache(maxsize=4096)
def _pair_kerning(left: str, right: str, font_key: _FontKey) -> float:
    """Return unit-size kerning adjustment between `left` and `right`."""
    pair_w, _, _ = matplotlib.textpath.text_to_path.get_text_width_height_descent(
        left + right, _unit_font_properties(font_key), ismath=False
    )
    return pair_w - _glyph_metrics(left, font_key)[0] - _glyph_metrics(right, font_key)[0]


def _measure_text_extents(
    normalized: str, fontsize: float, font_key: _FontKey
) -> tuple[float, float]:
    width = 0.0
    min_y = math.inf
    max_y = -math.inf
    prev: str | None = None
    for char in normalized:
        advance, y_min, y_max = _glyph_metrics(char, font_key)
        width += advance
        if prev is not None:
            width += _pair_kerning(prev, char, font_key)
        if y_max > y_min:
            min_y = min(min_y, y_min)
            max_y = max(max_y, y_max)
        prev = char
    height = (max_y - min_y) if min_y <= max_y else 0.0
    return width * fontsize, height * fontsize


def _get_text_extents(
    t: str,
    fontsize: float = _MULTI_CHAR_FONTSIZE,
    *,
    font: matplotlib.font_manager.FontProperties | None = None,
    cache: _ExtentsCache | None = None,
) -> tuple[float, float]:
    """Return the measured (width, height) extents in px of normalized text `t`."""
    normalized = _normalize_text(t).strip()
    if not normalized:
        return 0.0, 0.0
    fk = _font_key(font)
    if cache is None:
        return _measure_text_extents(normalized, fontsize, fk)
    key = (normalized, fontsize, fk)
    if (extents := cache.get(key)) is None:
        extents = cache[key] = _measure_text_extents(normalized, fontsize, fk)
    return extents


def _get_text_width(
    t: str,
    fontsize: float = _MULTI_CHAR_FONTSIZE,
    stroke_width: float = 0.0,
    *,
    cache: _ExtentsCache | None = None,
) -> float:
    """Return the width in px of `t` plus `stroke_width` and `_BOX_PADDING` on each side."""
    if _normalize_text(t) == '':  # in case of an empty moment or virtual-tag-only entry
        return EMPTY_MOMENT_COLWIDTH
    text_w, _ = _get_text_extents(t, fontsize, cache=cache)
    return text_w + stroke_width + 2 * _BOX_PADDING


def _is_boxed_gate(
    xi: int,
    yi: float,
    clean_text: str,
    controlled_x_targets: set[tuple[float, float]],
    qudit_rows: Collection[float],
    classical_rows: Collection[float] = (),
) -> bool:
    """Return True if the entry at `(xi, yi)` is drawn inside a gate box."""
    return not (
        xi == 0
        or clean_text == ''
        or clean_text in _UNBOXED_SYMBOLS
        or (clean_text == '^' and yi in classical_rows)
        or (clean_text == '(0)' and yi not in qudit_rows)
        or (xi, yi) in controlled_x_targets
    )


def _derive_box_height(
    clean_texts: Mapping[tuple[int, int], str],
    controlled_x_targets: set[tuple[float, float]],
    qudit_rows: Collection[float] = (),
    measurements: Collection[tuple[int, int]] = (),
    classical_rows: Collection[float] = (),
    *,
    cache: _ExtentsCache | None = None,
) -> float:
    """Derive a uniform gate box height in px using `_BOX_PADDING`."""
    max_text_h = max(
        (
            _get_text_extents(text, _fontsize(text), cache=cache)[1]
            for (xi, yi), text in clean_texts.items()
            if (xi, yi) not in measurements
            and _is_boxed_gate(xi, yi, text, controlled_x_targets, qudit_rows, classical_rows)
        ),
        default=0.0,
    )
    return max(_MIN_BOX_CONTENT_HEIGHT, max_text_h + 1) + 2 * _BOX_PADDING


def _line(x1: float, y1: float, x2: float, y2: float, *, stroke: str, strokewidth: float) -> str:
    """Draw an SVG <line> segment."""
    return (
        f'<line x1="{x1}" x2="{x2}" y1="{y1}" y2="{y2}" '
        f'stroke="{stroke}" stroke-width="{strokewidth}" />'
    )


def _rect(
    x: float,
    y: float,
    boxwidth: float,
    boxheight: float,
    *,
    stroke: str,
    fill: str,
    strokewidth: float = 1,
) -> str:
    """Draw an SVG <rect> rectangle."""
    return (
        f'<rect x="{x}" y="{y}" width="{boxwidth}" height="{boxheight}" '
        f'stroke="{stroke}" fill="{fill}" stroke-width="{strokewidth}" />'
    )


def _meter(x: float, y: float, scale: float = 1.0, strokewidth: float = 1, *, stroke: str) -> str:
    """Draw an SVG meter symbol (arc and needle) relative to center (x, y).

    Coordinates are calibrated to a 40x40 gate box at `scale=1.0` and scale
    proportionally for other box sizes.
    """
    r = 16 * scale
    return (
        f'<path d="M {x - 14 * scale} {y + 1.5 * scale} A {r} {r} 0 0 1 {x + 14 * scale} '
        f'{y + 1.5 * scale} M {x} {y + 9.5 * scale} L {x + 12 * scale} {y - 9.5 * scale}" '
        f'fill="none" stroke="{stroke}" stroke-width="{strokewidth}" />'
    )


def _render_measurement(
    x: float, y: float, key: str | None, scale: float, key_fontsize: int, *, foreground: str
) -> str:
    """Render a meter icon and optional key label centered in a gate box at (x, y)."""
    if key is None:
        return _meter(x, y, scale, stroke=foreground)
    # Shift the meter upward and place the key below it so both fit within the
    # 40x40 reference box (needle spans [-9.5, +9.5] relative to meter center).
    return _meter(x, y - 6.0 * scale, scale, stroke=foreground) + _text(
        x, y + 12.5 * scale, key, fontsize=key_fontsize, fill=foreground
    )


def _font_family(font: matplotlib.font_manager.FontProperties = FONT) -> str:
    """Return a valid CSS font-family list for `font` with its generic fallback."""
    return html.escape(', '.join(dict.fromkeys((font.get_name(), *font.get_family()))))


def _text(
    x: float,
    y: float,
    text: str,
    fontsize: int = _MULTI_CHAR_FONTSIZE,
    baseline: str = 'middle',
    *,
    fill: str,
) -> str:
    """Draw SVG <text> text."""
    return (
        f'<text x="{x}" y="{y}" dominant-baseline="{baseline}" '
        f'text-anchor="middle" font-size="{fontsize}px" '
        f'font-family="{_font_family(FONT)}" fill="{fill}">{fixup_text(text)}</text>'
    )


def _circled_plus(cx: float, cy: float, r: float, sw: float, *, stroke: str, fill: str) -> str:
    """Draw a circled-plus (⊕) SVG symbol centered at `(cx, cy)`."""
    return (
        f'<circle cx="{cx}" cy="{cy}" r="{r}" stroke="{stroke}" fill="{fill}" '
        f'stroke-width="{sw}" />'
        f'<line x1="{cx - r}" y1="{cy}" x2="{cx + r}" y2="{cy}" '
        f'stroke="{stroke}" stroke-width="{sw}" />'
        f'<line x1="{cx}" y1="{cy - r}" x2="{cx}" y2="{cy + r}" '
        f'stroke="{stroke}" stroke-width="{sw}" />'
    )


def _subtract_intervals(
    start: float, end: float, cuts: Iterable[tuple[float, float]]
) -> list[tuple[float, float]]:
    """Return visible sub-intervals of `[start, end]` after removing `cuts`."""
    lo, hi = min(start, end), max(start, end)
    segments: list[tuple[float, float]] = []
    cursor = lo
    for c_lo, c_hi in sorted(cuts):
        seg_end = min(c_lo, hi)
        if seg_end - cursor > _MIN_SEGMENT_LENGTH:
            segments.append((cursor, seg_end))
        cursor = max(cursor, c_hi)
    if hi - cursor > _MIN_SEGMENT_LENGTH:
        segments.append((cursor, hi))
    return segments


def _wire_coords(at: float, doubled: bool) -> tuple[float, ...]:
    """Return the centerline coordinate(s) of a single or doubled wire at `at`."""
    return (at - DOUBLED_LINE_OFFSET, at + DOUBLED_LINE_OFFSET) if doubled else (at,)


def _index_cuts(
    coords: Iterable[float],
    *,
    horizontal: bool,
    rects: Sequence[tuple[float, float, float, float]],
    circles: Sequence[tuple[float, float, float]],
) -> dict[float, list[tuple[float, float]]]:
    """Map each wire coordinate in `coords` to the occluder intervals crossing it."""
    sorted_coords = sorted(set(coords))
    cuts_by_coord: dict[float, list[tuple[float, float]]] = {c: [] for c in sorted_coords}
    if not sorted_coords:
        return cuts_by_coord
    for x_lo, y_lo, x_hi, y_hi in rects:
        span_lo, span_hi, cut = (
            (y_lo, y_hi, (x_lo, x_hi)) if horizontal else (x_lo, x_hi, (y_lo, y_hi))
        )
        lo_i = bisect.bisect_right(sorted_coords, span_lo)
        hi_i = bisect.bisect_left(sorted_coords, span_hi)
        for idx in range(lo_i, hi_i):
            cuts_by_coord[sorted_coords[idx]].append(cut)
    for cx, cy, r in circles:
        center, axis_c = (cx, cy) if horizontal else (cy, cx)
        lo_i = bisect.bisect_left(sorted_coords, axis_c - r)
        hi_i = bisect.bisect_right(sorted_coords, axis_c + r)
        for idx in range(lo_i, hi_i):
            coord = sorted_coords[idx]
            perp = abs(coord - axis_c)
            if perp < r:
                half = math.sqrt(r * r - perp * perp)
                cuts_by_coord[coord].append((center - half, center + half))
    return cuts_by_coord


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


def _render_wire(
    start: float,
    end: float,
    at: float,
    *,
    horizontal: bool,
    stroke: str,
    strokewidth: float = 1,
    doubled: bool = False,
    cuts_by_coord: Mapping[float, Sequence[tuple[float, float]]] | None = None,
    extra_cuts: Sequence[tuple[float, float]] = (),
) -> str:
    """Render an axis-aligned single or doubled wire, optionally clipped against cuts."""
    parts: list[str] = []
    for line_at in _wire_coords(at, doubled):
        cuts: Iterable[tuple[float, float]] = (
            cuts_by_coord[line_at] if cuts_by_coord is not None else ()
        )
        if extra_cuts:
            cuts = (*cuts, *extra_cuts)
        for s1, s2 in _subtract_intervals(start, end, cuts):
            x1, y1, x2, y2 = (
                (s1, line_at, s2, line_at) if horizontal else (line_at, s1, line_at, s2)
            )
            parts.append(_line(x1, y1, x2, y2, stroke=stroke, strokewidth=strokewidth))
    return ''.join(parts)


def _fit_horizontal(
    tdd: cirq.TextDiagramDrawer,
    ref_boxwidth: float,
    col_padding: float,
    controlled_x_targets: set[tuple[float, float]],
    clean_texts: Mapping[tuple[int, int], str],
    measurements: Mapping[tuple[int, int], str | None],
    key_fontsize: int,
    qudit_rows: Collection[float] = (),
    classical_rows: Collection[float] = (),
    *,
    cache: _ExtentsCache | None = None,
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
            tw = (
                0.0
                if key is None
                else _get_text_width(key, fontsize=key_fontsize, stroke_width=1, cache=cache)
            )
        elif _is_boxed_gate(xi, yi, text, controlled_x_targets, qudit_rows, classical_rows):
            tw = _get_text_width(text, fontsize=_fontsize(text), stroke_width=1, cache=cache)
        elif xi == 0 or text == '':
            # Qubit labels keep their fixed margin; empty moments get EMPTY_MOMENT_COLWIDTH.
            tw = _get_text_width(text, cache=cache)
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


def _escape_color(color: str, *, message: str) -> str:
    if not isinstance(color, str) or not (stripped := color.strip()):
        raise ValueError(message)
    return html.escape(stripped)


def _normalize_colors(foreground: str, background: str | None) -> tuple[str, str]:
    """Validate and attribute-escape colors; map transparent backgrounds to `'none'`."""
    fg = _escape_color(foreground, message='foreground color must be a non-empty string.')
    if background is None:
        return fg, 'none'
    bg = _escape_color(background, message='background color must be None or a non-empty string.')
    return fg, ('none' if bg.lower() in _TRANSPARENT_VALUES else bg)


def tdd_to_svg(
    tdd: cirq.TextDiagramDrawer,
    ref_boxwidth: float | None = None,
    ref_boxheight: float | None = None,
    col_padding: float = 20,
    row_padding: float = 10,
    crossing_gap: float = CROSSING_GAP,
    *,
    qudit_rows: Collection[float] = (),
    foreground: str = 'black',
    background: str | None = 'white',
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
        foreground: Non-empty CSS/SVG color string for wires, borders, symbols,
            and text. Defaults to `'black'`. See `circuit_to_svg` for details.
        background: Opaque CSS/SVG color string, or `None`/`'transparent'`/`'none'`
            (case-insensitive) for a transparent diagram. Defaults to `'white'`.
            See `circuit_to_svg` for details.

    Returns:
        An SVG string representing the diagram.

    Raises:
        ValueError: If `crossing_gap` is negative or not finite, `foreground` is
            not a non-empty string, or `background` is neither `None` nor a
            non-empty string.
    """
    if not math.isfinite(crossing_gap) or crossing_gap < 0:
        raise ValueError(f'crossing_gap must be finite and non-negative, got {crossing_gap!r}.')
    fg, bg = _normalize_colors(foreground, background)
    is_transparent = bg == 'none'

    controlled_x_targets = _controlled_x_targets(tdd)
    # Doubled lines mark classical rows, where '@' is a measurement output
    # (drawn as an arrowhead) and '^' is a classical control (drawn as a dot).
    classical_rows = {h.y for h in tdd.horizontal_lines if h.doubled}
    clean_texts = {pos: _strip_virtual_tags(v.text) for pos, v in tdd.entries.items()}
    measurements = {
        pos: m.group(1)
        for pos, text in clean_texts.items()
        if pos[0] != 0 and (m := _MEASUREMENT_RE.match(text))
    }
    symbol_scale = _DEFAULT_SYMBOL_SCALE if ref_boxheight is None else ref_boxheight
    control_radius = symbol_scale / 8
    extents_cache: _ExtentsCache = {}
    resolved_boxheight = (
        _derive_box_height(
            clean_texts,
            controlled_x_targets,
            qudit_rows=qudit_rows,
            measurements=measurements,
            classical_rows=classical_rows,
            cache=extents_cache,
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
        classical_rows=classical_rows,
        cache=extents_cache,
    )
    col_centers = [s + w / 2 for s, w in zip(col_starts, col_widths)]
    row_centers = [s + h / 2 for s, h in zip(row_starts, row_heights)]
    classical_arrows = {
        (xi, yi)
        for (xi, yi), text in clean_texts.items()
        if xi != 0 and yi in classical_rows and text == '@'
    }
    # Calibrated to 14x12 px at 40x40 gate boxes, scaling proportionally with box size.
    arrow_scale = min(resolved_boxwidth, resolved_boxheight) / _DEFAULT_SYMBOL_SCALE
    arrow_h, arrow_hw = 12.0 * arrow_scale, 7.0 * arrow_scale

    line_parts: list[str] = []
    entry_parts: list[str] = []
    rect_occluders: list[tuple[float, float, float, float]] = []
    circle_occluders: list[tuple[float, float, float]] = []
    extents: list[tuple[float, float, float, float]] = []

    # Developers: uncomment below to draw green lines to debug
    #             col_starts and row_starts
    # line_parts.append(_debug_spacing(col_starts, row_starts))

    for (xi, yi), text in clean_texts.items():
        x = col_centers[xi]
        y = row_centers[yi_map[yi]]

        boxheight = resolved_boxheight
        boxwidth = col_widths[xi] - tdd.horizontal_padding.get(xi, col_padding)
        boxx = x - boxwidth / 2
        boxy = y - boxheight / 2

        if xi == 0:
            # Qubits
            tw, th = _get_text_extents(text, cache=extents_cache)
            # Keep the wire-hiding mask inside the tight viewBox so it cannot
            # protrude at subpixel edges on unboxed rows.
            mask_x = x - max(tw / 2, 1.5)
            mask_h = max(th, 2 * DOUBLED_LINE_OFFSET + 2)
            mask_y = y - mask_h / 2
            mask_right = boxx + boxwidth
            rect_occluders.append((mask_x, mask_y, mask_right, mask_y + mask_h))
            if not is_transparent:
                entry_parts.append(
                    _rect(
                        mask_x,
                        mask_y,
                        mask_right - mask_x,
                        mask_h,
                        stroke='none',
                        fill=bg,
                        strokewidth=0,
                    )
                )
            entry_parts.append(_text(x, y, text, fill=fg))
            if tw or th:
                extents.append((x - tw / 2, y - th / 2, x + tw / 2, y + th / 2))
            continue

        if (xi, yi) in classical_arrows:
            entry_parts.append(
                f'<polygon points="{x - arrow_hw},{y - arrow_h} '
                f'{x + arrow_hw},{y - arrow_h} {x},{y}" fill="{fg}" />'
            )
            extents.append((x - arrow_hw, y - arrow_h, x + arrow_hw, y))
            continue
        if text == '@' or (text == '^' and yi in classical_rows):
            entry_parts.append(f'<circle cx="{x}" cy="{y}" r="{control_radius}" fill="{fg}" />')
            extents.append(
                (x - control_radius, y - control_radius, x + control_radius, y + control_radius)
            )
            continue
        if text == '(0)' and yi not in qudit_rows:
            stroke_width = 1.5
            r = control_radius - stroke_width / 2
            entry_parts.append(
                f'<circle cx="{x}" cy="{y}" r="{r}" '
                f'stroke="{fg}" fill="{bg}" stroke-width="{stroke_width}" />'
            )
            circle_occluders.append((x, y, r))
            extents.append(
                (x - control_radius, y - control_radius, x + control_radius, y + control_radius)
            )
            continue
        if text == '×':
            entry_parts.append(_text(x, y + 1.5, '×', fontsize=20, fill=fg))
            tw, th = _get_text_extents('×', fontsize=20, cache=extents_cache)
            # The +1.5 baseline offset visually centers '×' on y.
            extents.append((x - tw / 2, y - th / 2, x + tw / 2, y + th / 2))
            continue
        if text == '':
            continue
        if (xi, yi) in controlled_x_targets:
            cp_w = (
                _DEFAULT_SYMBOL_SCALE
                if ref_boxheight is None and ref_boxwidth is None
                else boxwidth
            )
            # At default 40x40 cells: diameter=18px (r=9px, matching 18px box letters), stroke=2px.
            cp_scale = min(cp_w, symbol_scale)
            r, sw = round(0.225 * cp_scale, 2), round(0.05 * cp_scale, 2)
            entry_parts.append(_circled_plus(x, y, r, sw, stroke=fg, fill=bg))
            circle_occluders.append((x, y, r))
            cp_r = r + sw / 2
            extents.append((x - cp_r, y - cp_r, x + cp_r, y + cp_r))
            continue

        entry_parts.append(_rect(boxx, boxy, boxwidth, boxheight, stroke=fg, fill=bg))
        rect_occluders.append((boxx, boxy, boxx + boxwidth, boxy + boxheight))
        extents.append((boxx - 0.5, boxy - 0.5, boxx + boxwidth + 0.5, boxy + boxheight + 0.5))
        if (xi, yi) in measurements:
            entry_parts.append(
                _render_measurement(
                    x, y, measurements[(xi, yi)], meter_scale, meter_key_fontsize, foreground=fg
                )
            )
        else:
            fontsize = _fontsize(text)
            # Single-character uppercase labels sit visibly high under 'middle' once
            # boxes are compact, so center them with 'central'; multi-character
            # labels with parentheses/descenders stay balanced under 'middle'.
            baseline = 'central' if fontsize == _SINGLE_CHAR_FONTSIZE else 'middle'
            entry_parts.append(_text(x, y, text, fontsize=fontsize, baseline=baseline, fill=fg))

    h_cuts: Mapping[float, Sequence[tuple[float, float]]] | None = None
    v_cuts: Mapping[float, Sequence[tuple[float, float]]] | None = None
    if is_transparent:
        h_cuts = _index_cuts(
            (
                coord
                for hline in tdd.horizontal_lines
                for coord in _wire_coords(row_centers[yi_map[hline.y]], hline.doubled)
            ),
            horizontal=True,
            rects=rect_occluders,
            circles=circle_occluders,
        )
        v_cuts = _index_cuts(
            (
                coord
                for vline in tdd.vertical_lines
                for coord in _wire_coords(col_centers[int(vline.x)], vline.doubled)
            ),
            horizontal=False,
            rects=rect_occluders,
            circles=circle_occluders,
        )

    single_half_opening = VERTICAL_LINE_STROKE_WIDTH / 2 + crossing_gap
    doubled_half_opening = (
        DOUBLED_LINE_OFFSET + DOUBLED_VERTICAL_LINE_STROKE_WIDTH / 2 + crossing_gap
    )

    for hline in tdd.horizontal_lines:
        x1, x2 = col_centers[int(hline.x1)], col_centers[int(hline.x2)]
        y = row_centers[yi_map[hline.y]]
        crossing_cols = (
            _crossing_columns(tdd, hline.y, hline.x1, hline.x2) if crossing_gap > 0 else {}
        )
        crossing_cuts = [
            (cx - half, cx + half)
            for vx, v_doubled in crossing_cols.items()
            for cx in (col_centers[int(vx)],)
            for half in (doubled_half_opening if v_doubled else single_half_opening,)
        ]
        line_parts.append(
            _render_wire(
                x1,
                x2,
                y,
                horizontal=True,
                stroke=fg,
                strokewidth=HORIZONTAL_LINE_STROKE_WIDTH,
                doubled=hline.doubled,
                cuts_by_coord=h_cuts,
                extra_cuts=crossing_cuts,
            )
        )
        half = (DOUBLED_LINE_OFFSET if hline.doubled else 0.0) + HORIZONTAL_LINE_STROKE_WIDTH / 2
        extents.append((min(x1, x2), y - half, max(x1, x2), y + half))

    for vline in tdd.vertical_lines:
        yi1, yi2 = min(vline.y1, vline.y2), max(vline.y1, vline.y2)
        y1, y2 = row_centers[yi_map[yi1]], row_centers[yi_map[yi2]]
        if (vline.x, yi2) in classical_arrows:
            # Stop the wire flush at the arrowhead base without inverting short segments.
            y2 = max(y1, y2 - arrow_h)
        x = col_centers[int(vline.x)]
        # Use stroke-width="1" for doubled lines so the paired lines stay separated by a clear gap.
        sw = DOUBLED_VERTICAL_LINE_STROKE_WIDTH if vline.doubled else VERTICAL_LINE_STROKE_WIDTH
        line_parts.append(
            _render_wire(
                y1,
                y2,
                x,
                horizontal=False,
                stroke=fg,
                strokewidth=sw,
                doubled=vline.doubled,
                cuts_by_coord=v_cuts,
            )
        )
        half = (DOUBLED_LINE_OFFSET if vline.doubled else 0.0) + sw / 2
        extents.append((x - half, min(y1, y2), x + half, max(y1, y2)))

    x_los, y_los, x_his, y_his = zip(*extents)
    min_x, min_y, max_x, max_y = min(x_los), min(y_los), max(x_his), max(y_his)
    vx = min_x - _BOX_PADDING
    vy = min_y - _BOX_PADDING
    vw = max_x - min_x + 2 * _BOX_PADDING
    vh = max_y - min_y + 2 * _BOX_PADDING
    bg_rect = (
        ''
        if is_transparent
        else f'<rect x="{vx}" y="{vy}" width="{vw}" height="{vh}" fill="{bg}" />'
    )
    return (
        f'<svg xmlns="http://www.w3.org/2000/svg" '
        f'width="{vw}" height="{vh}" viewBox="{vx} {vy} {vw} {vh}">'
        f'{bg_rect}{"".join(line_parts)}{"".join(entry_parts)}</svg>'
    )


def _validate_circuit(circuit: cirq.Circuit) -> None:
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
        foreground: Non-empty CSS/SVG color string for wires, borders, symbols,
            and text (default `'black'`).
        background: Opaque CSS/SVG color string, or `None`/`'transparent'`/`'none'`
            for a transparent diagram (default `'white'`).
    """

    def __init__(
        self, circuit: cirq.Circuit, *, foreground: str = 'black', background: str | None = 'white'
    ) -> None:
        """Inits SVGCircuit.

        Args:
            circuit: The circuit to display.
            foreground: Non-empty CSS/SVG color string for wires, borders,
                symbols, and text. Defaults to `'black'`. See `circuit_to_svg`
                for details.
            background: Opaque CSS/SVG color string, or `None`, `'transparent'`,
                or `'none'` (case-insensitive) for a transparent diagram.
                Defaults to `'white'`. See `circuit_to_svg` for details.

        Raises:
            ValueError: If `foreground` is not a non-empty string, or
                `background` is neither `None` nor a non-empty string.
        """
        _normalize_colors(foreground, background)
        self.circuit = circuit
        self.foreground = foreground
        self.background = background

    def _repr_svg_(self) -> str:
        return circuit_to_svg(self.circuit, foreground=self.foreground, background=self.background)


def _is_zero_condition(cond: cirq.Condition) -> bool:
    """Return True if `cond` checks `key == 0`, `0 == key`, or `~key` for a single key."""
    if isinstance(cond, value.BitMaskKeyCondition):
        return cond.bitmask is None and cond.equal_target and cond.target_value == 0
    if isinstance(cond, value.SympyCondition):
        expr = cond.expr
        return (isinstance(expr, sympy.Not) and isinstance(expr.args[0], sympy.Symbol)) or (
            isinstance(expr, sympy.Equality)
            and sympy.S.Zero in expr.args
            and any(isinstance(a, sympy.Symbol) for a in expr.args)
        )
    return False


def _zero_control_keys(op: cirq.Operation) -> set[cirq.MeasurementKey]:
    """Return measurement keys on `op` conditioned strictly on zero."""
    # While.classical_controls omits its sub-operation's conditions, and
    # ClassicallyControlledOperation only exposes `_sub_operation`, so walk both.
    zero: set[cirq.MeasurementKey] = set()
    other: set[cirq.MeasurementKey] = set()
    cur: cirq.Operation | None = op
    while cur is not None:
        for cond in cur.classical_controls:
            parts = (
                map(value.SympyCondition, sympy.And.make_args(cond.expr))
                if isinstance(cond, value.SympyCondition)
                else (cond,)
            )
            for part in parts:
                (zero if _is_zero_condition(part) else other).update(part.keys)
        cur = getattr(cur, 'sub_operation', getattr(cur, '_sub_operation', None))
    return zero - other


def _diagram_info_with_zero_controls(
    op: cirq.Operation, args: cirq.CircuitDiagramInfoArgs
) -> cirq.CircuitDiagramInfo:
    """Return Cirq's default diagram info, with '^' changed to '(0)' for zero-conditioned keys.

    '(0)' is Cirq's symbol for a control on zero, which `tdd_to_svg` draws as an open circle.
    """
    info = protocols.circuit_diagram_info_protocol._op_info_with_fallback(op, args)
    if not args.label_map or not args.known_qubits or not (zero_keys := _zero_control_keys(op)):
        return info
    # Classical rows follow qubit rows in the order used by circuit.py.
    labels = (*args.known_qubits, *(protocols.measurement_keys_touched(op) & args.label_map.keys()))
    return info.with_wire_symbols(
        '(0)' if sym == '^' and label in zero_keys else sym
        for sym, label in zip(info.wire_symbols, labels)
    )


def circuit_to_svg(
    circuit: cirq.Circuit, *, foreground: str = 'black', background: str | None = 'white'
) -> str:
    """Render a circuit as SVG.

    Args:
        circuit: The circuit to render.
        foreground: Non-empty CSS/SVG color string for wires, borders, symbols,
            and text. Defaults to `'black'`. Use
            `foreground='currentColor', background=None` for theme-adaptive
            inline SVGs.
        background: Non-empty opaque CSS/SVG color string for the diagram
            background rectangle and gate/symbol fills, or `None`,
            `'transparent'`, or `'none'` (case-insensitive) for a transparent
            background (including boxes and open symbols). Defaults to
            `'white'`. Alpha/translucent background colors are unsupported; use
            `None` for transparent.

    Returns:
        An SVG string representing the circuit.

    Raises:
        ValueError: If the circuit is empty, `foreground` is not a non-empty
            string, or `background` is neither `None` nor a non-empty string.
    """
    _validate_circuit(circuit)
    _normalize_colors(foreground, background)
    tdd = circuit.to_text_diagram_drawer(
        transpose=False, get_circuit_diagram_info=_diagram_info_with_zero_controls
    )
    if len(tdd.horizontal_lines) == 0:  # in circuits with no non-empty moments,return a blank SVG
        return '<svg></svg>'
    qubit_ys = sorted({h.y for h in tdd.horizontal_lines if h.x1 == 0 and not h.doubled})
    qudit_rows = {y for y, q in zip(qubit_ys, sorted(circuit.all_qubits())) if q.dimension != 2}
    return tdd_to_svg(tdd, qudit_rows=qudit_rows, foreground=foreground, background=background)

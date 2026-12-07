# pylint: disable=wrong-or-nonexistent-copyright-notice

from __future__ import annotations

import re
import xml.etree.ElementTree as ET
from collections import defaultdict
from collections.abc import Sequence

import IPython.display
import numpy as np
import pytest
import sympy

import cirq
from cirq.circuits.text_diagram_drawer import _HorizontalLine, _VerticalLine
from cirq.contrib.svg import circuit_to_svg, svg as svg_module, SVGCircuit
from cirq.contrib.svg.svg import _line, DOUBLED_LINE_OFFSET, tdd_to_svg

_SVG_NS = '{http://www.w3.org/2000/svg}'
_NUM = r'-?[\d.]+'
_CIRCLED_PLUS_RE = re.compile(
    rf'<circle cx="(?P<cx>{_NUM})" cy="(?P<cy>{_NUM})" r="(?P<r>{_NUM})" '
    rf'stroke="black" fill="white" stroke-width="(?P<sw>{_NUM})" />'
    rf'<line x1="{_NUM}" y1="(?P=cy)" x2="{_NUM}" y2="(?P=cy)" '
    rf'stroke="black" stroke-width="(?P=sw)" />'
    rf'<line x1="(?P=cx)" y1="{_NUM}" x2="(?P=cx)" y2="{_NUM}" '
    rf'stroke="black" stroke-width="(?P=sw)" />'
)
_BOXED_LABEL_RE = re.compile(
    r'<rect [^>]*stroke-width="(?!0")[^"]*"[^>]* /><text[^>]*>([^<]*)</text>'
)
_GATE_BOX_RE = re.compile(
    rf'<rect [^>]*width="(?P<w>{_NUM})" height="(?P<h>{_NUM})" '
    rf'[^>]*stroke-width="(?!0"){_NUM}" />'
)
_SOLID_DOT_RE = re.compile(rf'<circle cx="{_NUM}" cy="{_NUM}" r="(?P<r>{_NUM})" />')


def test_svg() -> None:
    a, b, c = cirq.LineQubit.range(3)

    svg_text = circuit_to_svg(
        cirq.Circuit(
            cirq.CNOT(a, b),
            cirq.CZ(b, c),
            cirq.SWAP(a, c),
            cirq.PhasedXPowGate(exponent=0.123, phase_exponent=0.456).on(c),
            cirq.Z(a),
            cirq.X(b),
            cirq.measure(a, b, c, key='z'),
            cirq.MatrixGate(np.eye(2)).on(a),
        )
    )
    assert '<svg' in svg_text
    assert '</svg>' in svg_text
    # check text rendering fontsize
    # single letter X gate rendered at 18px
    assert re.search(r'<text[^>]*\bfont-size="18px[^>]*>X</text>', svg_text)
    # multi-letter PhasedXPowGate rendered at 14px
    phx_literal = re.escape("PhX(0.456)^0.123")
    assert re.search(rf'<text[^>]*\bfont-size="14px[^>]*>{phx_literal}</text>', svg_text)
    # MatrixGate replaced with "?" rendered at 18px
    assert re.search(r'<text[^>]*\bfont-size="18px[^>]*>[?]</text>', svg_text)


def test_svg_noise() -> None:
    noise_model = cirq.ConstantQubitNoiseModel(cirq.DepolarizingChannel(p=1e-3))
    q = cirq.LineQubit(0)
    circuit = cirq.Circuit(cirq.X(q))
    circuit = cirq.Circuit(noise_model.noisy_moments(circuit.moments, [q]))
    svg = circuit_to_svg(circuit)
    assert '>D(0.001)</text>' in svg


def test_validation() -> None:
    with pytest.raises(ValueError):
        circuit_to_svg(cirq.Circuit())


def test_empty_moments() -> None:
    a, b = cirq.LineQubit.range(2)
    svg_1 = circuit_to_svg(
        cirq.Circuit(
            cirq.Moment(),
            cirq.Moment(cirq.CNOT(a, b)),
            cirq.Moment(),
            cirq.Moment(cirq.SWAP(a, b)),
            cirq.Moment(cirq.Z(a)),
            cirq.Moment(cirq.measure(a, b, key='z')),
            cirq.Moment(),
        )
    )
    assert '<svg' in svg_1
    assert '</svg>' in svg_1

    svg_2 = circuit_to_svg(cirq.Circuit(cirq.Moment()))
    assert '<svg' in svg_2
    assert '</svg>' in svg_2


@pytest.mark.parametrize(
    'symbol,svg_symbol',
    [
        ('<a', '&lt;a'),
        ('<a&', '&lt;a&amp;'),
        ('<=b', '&lt;=b'),
        ('>c', '&gt;c'),
        ('>=d', '&gt;=d'),
        ('>e<', '&gt;e&lt;'),
        ('A[<virtual>]B[cirq.VirtualTag()]C>D<E', 'ABC&gt;D&lt;E'),
    ],
)
def test_gate_with_less_greater_str(symbol, svg_symbol) -> None:
    class CustomGate(cirq.Gate):
        def _num_qubits_(self) -> int:
            return 1

        def _circuit_diagram_info_(self, _) -> cirq.CircuitDiagramInfo:
            return cirq.CircuitDiagramInfo(wire_symbols=[symbol])

    circuit = cirq.Circuit(CustomGate().on(cirq.LineQubit(0)))
    svg_circuit = SVGCircuit(circuit)
    svg = svg_circuit._repr_svg_()

    _ = IPython.display.SVG(svg)
    assert svg_symbol in svg


def test_named_qubit_name_is_quoted():
    q = cirq.NamedQubit("<a, &b, >c, some name")
    svg_circuit = SVGCircuit(cirq.Circuit(cirq.I(q)))
    svg = svg_circuit._repr_svg_()
    assert "&lt;a, &amp;b, &gt;c, some name" in svg


def _parse_svg_lines(
    svg_text: str,
) -> tuple[
    dict[float, list[tuple[float, float, str, str]]],
    dict[float, list[tuple[float, float, str, str]]],
]:
    """Parses wire `<line>` elements from an SVG string into horizontal and vertical dicts."""
    root = ET.fromstring(svg_text)
    # Exclude crosshair lines belonging to circled-plus target symbols.
    crosshairs: set[tuple[float, float, float, float]] = set()
    for circle in root.findall(f'{_SVG_NS}circle[@fill="white"]'):
        cx, cy, r = (float(circle.attrib[k]) for k in ('cx', 'cy', 'r'))
        crosshairs.add((round(cx - r, 2), cy, round(cx + r, 2), cy))
        crosshairs.add((cx, round(cy - r, 2), cx, round(cy + r, 2)))

    h_lines: dict[float, list[tuple[float, float, str, str]]] = defaultdict(list)
    v_lines: dict[float, list[tuple[float, float, str, str]]] = defaultdict(list)
    for elem in root.findall(f'{_SVG_NS}line'):
        x1 = float(elem.attrib['x1'])
        x2 = float(elem.attrib['x2'])
        y1 = float(elem.attrib['y1'])
        y2 = float(elem.attrib['y2'])
        if (x1, y1, x2, y2) in crosshairs:
            continue
        stroke = elem.attrib['stroke']
        stroke_width = elem.attrib['stroke-width']
        if y1 == y2:
            h_lines[y1].append((x1, x2, stroke, stroke_width))
        elif x1 == x2:
            v_lines[x1].append((y1, y2, stroke, stroke_width))
    return dict(h_lines), dict(v_lines)


def _gap_intervals(segments: Sequence[tuple[float, float, str, str]]) -> list[tuple[float, float]]:
    """Returns `(gap_start, gap_end)` intervals between sorted horizontal segments."""
    ordered = sorted((min(x1, x2), max(x1, x2)) for x1, x2, _, _ in segments)
    return [(ordered[i][1], ordered[i + 1][0]) for i in range(len(ordered) - 1)]


@pytest.mark.parametrize(
    'start,end,cuts,expected',
    [
        # No cuts.
        (0.0, 100.0, [], [(0.0, 100.0)]),
        # Single interior cut.
        (0.0, 100.0, [(46.25, 53.75)], [(0.0, 46.25), (53.75, 100.0)]),
        # Multiple disjoint cuts in unsorted order.
        (
            0.0,
            100.0,
            [(70.0, 80.0), (10.0, 20.0), (40.0, 50.0)],
            [(0.0, 10.0), (20.0, 40.0), (50.0, 70.0), (80.0, 100.0)],
        ),
        # Overlapping cuts merged.
        (0.0, 100.0, [(30.0, 50.0), (40.0, 60.0)], [(0.0, 30.0), (60.0, 100.0)]),
        # Touching cuts merged without zero-length segment.
        (0.0, 100.0, [(30.0, 50.0), (50.0, 70.0)], [(0.0, 30.0), (70.0, 100.0)]),
        # Nested cut absorbed by outer cut.
        (0.0, 100.0, [(20.0, 80.0), (30.0, 50.0)], [(0.0, 20.0), (80.0, 100.0)]),
        # Cuts strictly outside span.
        (0.0, 100.0, [(-20.0, -5.0), (105.0, 120.0)], [(0.0, 100.0)]),
        # Cut overlapping start endpoint.
        (0.0, 100.0, [(-10.0, 20.0)], [(20.0, 100.0)]),
        # Cut overlapping end endpoint.
        (0.0, 100.0, [(80.0, 120.0)], [(0.0, 80.0)]),
        # Cut covering entire span.
        (0.0, 100.0, [(-10.0, 120.0)], []),
        # Zero-width and inverted cuts ignored.
        (0.0, 100.0, [(50.0, 50.0), (60.0, 40.0)], [(0.0, 100.0)]),
        # Reversed span endpoints.
        (100.0, 0.0, [(40.0, 60.0)], [(0.0, 40.0), (60.0, 100.0)]),
        # Zero-length span.
        (50.0, 50.0, [], []),
    ],
)
def test_split_segment(
    start: float, end: float, cuts: list[tuple[float, float]], expected: list[tuple[float, float]]
) -> None:
    assert svg_module._split_segment(start, end, cuts) == expected


def test_svg_basic_crossing_gap() -> None:
    q0, q1, q2 = cirq.LineQubit.range(3)
    tdd = cirq.Circuit(cirq.CNOT(q0, q2)).to_text_diagram_drawer(
        transpose=False, qubit_order=[q0, q1, q2]
    )
    svg_text = tdd_to_svg(tdd)

    assert '<mask' not in svg_text
    assert '<clipPath' not in svg_text
    assert '<defs' not in svg_text

    h_lines, v_lines = _parse_svg_lines(svg_text)
    assert len(v_lines) == 1
    (vx,) = v_lines.keys()

    rows = sorted(h_lines.keys())
    assert len(rows) == 3
    q0_segs, q1_segs, q2_segs = [h_lines[y] for y in rows]
    assert len(q0_segs) == 1
    assert len(q2_segs) == 1
    assert len(q1_segs) == 2

    expected_half = svg_module.VERTICAL_LINE_STROKE_WIDTH / 2 + svg_module.CROSSING_GAP
    assert q1_segs[0][1] == pytest.approx(vx - expected_half)
    assert q1_segs[1][0] == pytest.approx(vx + expected_half)
    assert q1_segs[1][0] - q1_segs[0][1] == pytest.approx(2 * expected_half)
    for _, _, stroke, stroke_width in q1_segs:
        assert stroke == 'black'
        assert stroke_width == str(svg_module.HORIZONTAL_LINE_STROKE_WIDTH)


def test_svg_adjacent_qubits_no_gap_byte_identical() -> None:
    q0, q1 = cirq.LineQubit.range(2)
    tdd = cirq.Circuit(cirq.CZ(q0, q1)).to_text_diagram_drawer(transpose=False)
    assert tdd_to_svg(tdd) == tdd_to_svg(tdd, crossing_gap=0)


@pytest.mark.parametrize('gate', [cirq.CCZ, cirq.CSWAP])
def test_svg_interior_interacting_entry_unbroken(gate: cirq.Gate) -> None:
    q0, q1, q2, q3 = cirq.LineQubit.range(4)
    tdd = cirq.Circuit(gate.on(q0, q2, q3)).to_text_diagram_drawer(
        transpose=False, qubit_order=[q0, q1, q2, q3]
    )
    h_lines, v_lines = _parse_svg_lines(tdd_to_svg(tdd))
    (vx,) = v_lines.keys()

    rows = sorted(h_lines.keys())
    assert len(rows) == 4
    # q0, q2 (interior interacting), and q3 stay unbroken; only bystander q1 splits.
    assert len(h_lines[rows[0]]) == 1
    assert len(h_lines[rows[1]]) == 2
    assert len(h_lines[rows[2]]) == 1
    assert len(h_lines[rows[3]]) == 1

    expected_half = svg_module.VERTICAL_LINE_STROKE_WIDTH / 2 + svg_module.CROSSING_GAP
    [(gap_lo, gap_hi)] = _gap_intervals(h_lines[rows[1]])
    assert gap_lo == pytest.approx(vx - expected_half)
    assert gap_hi == pytest.approx(vx + expected_half)


def test_svg_empty_wire_symbol_vs_non_adjacent_three_qubit_gate() -> None:
    class EmptyMiddleGate(cirq.Gate):
        def _num_qubits_(self) -> int:
            return 3

        def _circuit_diagram_info_(self, _) -> cirq.CircuitDiagramInfo:
            return cirq.CircuitDiagramInfo(wire_symbols=('A', '', 'B'), connected=True)

    class ThreeQubitGate(cirq.Gate):
        def _num_qubits_(self) -> int:
            return 3

        def _circuit_diagram_info_(self, _) -> cirq.CircuitDiagramInfo:
            return cirq.CircuitDiagramInfo(wire_symbols=('U1', 'U2', 'U3'), connected=True)

    q0, q1, q2, q3, q4 = cirq.LineQubit.range(5)

    # Empty wire symbol '' on acted-on q1 must remain unbroken.
    tdd_empty = cirq.Circuit(EmptyMiddleGate().on(q0, q1, q2)).to_text_diagram_drawer(
        transpose=False, qubit_order=[q0, q1, q2]
    )
    h_empty, _ = _parse_svg_lines(tdd_to_svg(tdd_empty))
    assert [len(h_empty[y]) for y in sorted(h_empty)] == [1, 1, 1]

    # Non-adjacent 3-qubit gate on (q0, q2, q4) splits bystander wires q1 and q3.
    tdd_skip = cirq.Circuit(ThreeQubitGate().on(q0, q2, q4)).to_text_diagram_drawer(
        transpose=False, qubit_order=[q0, q1, q2, q3, q4]
    )
    h_skip, v_skip = _parse_svg_lines(tdd_to_svg(tdd_skip))
    (vx,) = v_skip.keys()
    rows = sorted(h_skip)
    assert [len(h_skip[y]) for y in rows] == [1, 2, 1, 2, 1]

    expected_half = svg_module.VERTICAL_LINE_STROKE_WIDTH / 2 + svg_module.CROSSING_GAP
    for bystander_y in (rows[1], rows[3]):
        [(gap_lo, gap_hi)] = _gap_intervals(h_skip[bystander_y])
        assert gap_lo == pytest.approx(vx - expected_half)
        assert gap_hi == pytest.approx(vx + expected_half)


def test_svg_classical_controls_and_doubled_line_consistency() -> None:
    q0, q1, q2, q3 = cirq.LineQubit.range(4)
    circuit = cirq.Circuit(
        cirq.measure(q0, key='a'),
        cirq.measure(q1, key='b'),
        cirq.X(q2).with_classical_controls('a'),
        cirq.Z(q3).with_classical_controls('b'),
        cirq.CNOT(q0, q3),
    )
    tdd = circuit.to_text_diagram_drawer(transpose=False)
    assert any(v.doubled for v in tdd.vertical_lines)
    assert any(not v.doubled for v in tdd.vertical_lines)
    assert any(h.doubled for h in tdd.horizontal_lines)

    h_lines, _ = _parse_svg_lines(tdd_to_svg(tdd))

    # Exclude top and bottom moment-group bracket rows, keeping qubit and doubled classical wires.
    all_rows = sorted(h_lines)
    wire_rows = all_rows[1:-1]
    # 4 qubit wires (q0..q3) + 2 doubled classical wires ('a' and 'b', 2 lines each) = 8 rows.
    assert len(wire_rows) == 8
    # q0 is top-most qubit wire; never crossed.
    assert len(h_lines[wire_rows[0]]) == 1
    # q1 crossed by measure(q0->a) [doubled] and CNOT(q0, q3) [single]: 2 crossings -> 3 segments.
    assert len(h_lines[wire_rows[1]]) == 3
    # q2 crossed by measure(q0->a), measure(q1->b), and CNOT(q0, q3): 3 crossings -> 4 segments.
    assert len(h_lines[wire_rows[2]]) == 4
    # q3 crossed by measure(q0->a), measure(q1->b), and X(q2)|a: 3 crossings -> 4 segments.
    assert len(h_lines[wire_rows[3]]) == 4
    # Doubled classical wire 'a' (2 paired strokes) crossed by measure(q1->b) and Z(q3)|b,
    # unbroken at its own '@' / '^' entries.
    assert len(h_lines[wire_rows[4]]) == 3
    assert len(h_lines[wire_rows[5]]) == 3
    assert _gap_intervals(h_lines[wire_rows[4]]) == _gap_intervals(h_lines[wire_rows[5]])
    # Doubled classical wire 'b' is bottom-most wire; never crossed.
    assert len(h_lines[wire_rows[6]]) == 1
    assert len(h_lines[wire_rows[7]]) == 1

    single_gap = 2 * (svg_module.VERTICAL_LINE_STROKE_WIDTH / 2 + svg_module.CROSSING_GAP)
    doubled_gap = 2 * (
        DOUBLED_LINE_OFFSET
        + svg_module.DOUBLED_VERTICAL_LINE_STROKE_WIDTH / 2
        + svg_module.CROSSING_GAP
    )
    gap_widths: list[float] = []
    for y in wire_rows:
        for gap_lo, gap_hi in _gap_intervals(h_lines[y]):
            gap_widths.append(gap_hi - gap_lo)
    # 2 single-vertical crossings (CNOT on q1, q2) and 10 doubled-vertical crossings
    # (1 on q1, 2 on q2, 3 on q3, and 2 on each stroke of doubled classical wire 'a').
    assert len(gap_widths) == 12
    assert sum(w == pytest.approx(single_gap) for w in gap_widths) == 2
    assert sum(w == pytest.approx(doubled_gap) for w in gap_widths) == 10


def test_svg_dense_interleaved_moment_with_brackets() -> None:
    q0, q1, q2, q3, q4 = cirq.LineQubit.range(5)
    tdd = cirq.Circuit(cirq.Moment(cirq.CNOT(q0, q3), cirq.CZ(q1, q4))).to_text_diagram_drawer(
        transpose=False, qubit_order=[q0, q1, q2, q3, q4]
    )
    h_lines, _ = _parse_svg_lines(tdd_to_svg(tdd))

    all_rows = sorted(h_lines)
    # Top and bottom moment-group brackets stay unbroken (1 segment each).
    assert len(all_rows) == 7
    assert len(h_lines[all_rows[0]]) == 1
    assert len(h_lines[all_rows[-1]]) == 1

    wire_rows = all_rows[1:-1]
    # Crossing counts per wire: q0=0, q1=1 (CNOT), q2=2 (CNOT+CZ), q3=1 (CZ), q4=0.
    assert [len(h_lines[y]) for y in wire_rows] == [1, 2, 3, 2, 1]


def test_svg_custom_crossing_gap_and_zero_parity() -> None:
    q0, q1, q2 = cirq.LineQubit.range(3)
    tdd = cirq.Circuit(cirq.CNOT(q0, q2)).to_text_diagram_drawer(
        transpose=False, qubit_order=[q0, q1, q2]
    )

    custom_gap = 5.0
    h_custom, v_custom = _parse_svg_lines(tdd_to_svg(tdd, crossing_gap=custom_gap))
    (vx,) = v_custom.keys()
    rows = sorted(h_custom)
    [(gap_lo, gap_hi)] = _gap_intervals(h_custom[rows[1]])
    expected_half = svg_module.VERTICAL_LINE_STROKE_WIDTH / 2 + custom_gap
    assert gap_lo == pytest.approx(vx - expected_half)
    assert gap_hi == pytest.approx(vx + expected_half)
    assert gap_hi - gap_lo == pytest.approx(2 * expected_half)

    # crossing_gap=0 emits exactly 1 <line> per horizontal line in tdd.
    svg_zero = tdd_to_svg(tdd, crossing_gap=0)
    h_zero, _ = _parse_svg_lines(svg_zero)
    assert sum(len(segs) for segs in h_zero.values()) == len(tdd.horizontal_lines)

    # crossing_gap=0 also preserves reversed endpoint order on a raw _HorizontalLine.
    raw_tdd = cirq.TextDiagramDrawer(
        horizontal_lines=[_HorizontalLine(1, 3, 0, False, False)],
        vertical_lines=[_VerticalLine(1, 0, 2, False, False)],
    )
    raw_tdd.write(0, 0, '0:')
    raw_tdd.write(0, 1, '1:')
    raw_tdd.write(0, 2, '2:')
    raw_tdd.write(3, 1, 'X')
    h_raw_zero, _ = _parse_svg_lines(tdd_to_svg(raw_tdd, crossing_gap=0))
    [(x1, x2, stroke, stroke_width)] = next(iter(h_raw_zero.values()))
    assert x1 > x2
    assert stroke == 'black'
    assert stroke_width == '1'


@pytest.mark.parametrize('bad_gap', [-1, -0.001, float('nan'), float('inf'), float('-inf')])
def test_svg_invalid_crossing_gap_raises(bad_gap: float) -> None:
    q0, q1 = cirq.LineQubit.range(2)
    tdd = cirq.Circuit(cirq.CNOT(q0, q1)).to_text_diagram_drawer(transpose=False)
    with pytest.raises(ValueError, match='crossing_gap must be finite and non-negative'):
        tdd_to_svg(tdd, crossing_gap=bad_gap)


def _labeled_tdd(num_rows: int) -> cirq.TextDiagramDrawer:
    tdd = cirq.TextDiagramDrawer()
    for r in range(num_rows):
        tdd.write(0, r, f'{r}:')
    return tdd


def test_svg_tight_crossing_columns() -> None:
    tdd = _labeled_tdd(3)
    tdd.horizontal_line(1, 0, 3)
    tdd.vertical_line(1, 0, 2)
    tdd.vertical_line(2, 0, 2)

    # Spacing 10 < 11.0 px: adjacent openings overlap and merge into one gap.
    h_merged, v_merged = _parse_svg_lines(tdd_to_svg(tdd, ref_boxwidth=10, col_padding=10))
    vxs = sorted(v_merged)
    segs_merged = next(iter(h_merged.values()))
    expected_half = svg_module.VERTICAL_LINE_STROKE_WIDTH / 2 + svg_module.CROSSING_GAP
    assert len(segs_merged) == 2
    [(gap_lo, gap_hi)] = _gap_intervals(segs_merged)
    assert (gap_lo, gap_hi) == pytest.approx((vxs[0] - expected_half, vxs[1] + expected_half))

    # Spacing 12 > 11.0 px: a 1.0 px segment survives between the two columns.
    h_kept, _ = _parse_svg_lines(tdd_to_svg(tdd, ref_boxwidth=12, col_padding=12))
    segs_kept = next(iter(h_kept.values()))
    assert len(segs_kept) == 3
    assert segs_kept[1][1] - segs_kept[1][0] == pytest.approx(1.0)


def test_svg_large_crossing_gap() -> None:
    q0, q1, q2 = cirq.LineQubit.range(3)
    tdd = cirq.Circuit(cirq.CNOT(q0, q2), cirq.CZ(q0, q2)).to_text_diagram_drawer(
        transpose=False, qubit_order=[q0, q1, q2]
    )

    h_large, _ = _parse_svg_lines(tdd_to_svg(tdd, crossing_gap=18.0))
    q1_segs = h_large[sorted(h_large)[1]]
    assert len(q1_segs) == 3
    assert all(x2 > x1 for x1, x2, _, _ in q1_segs)

    # Huge gap cuts away the crossed wire completely while leaving q0 and q2 intact.
    h_huge, _ = _parse_svg_lines(tdd_to_svg(tdd, crossing_gap=1e6))
    assert len(h_huge) == 2
    assert all(x2 > x1 for segs in h_huge.values() for x1, x2, _, _ in segs)


@pytest.mark.parametrize(
    'verticals',
    [
        pytest.param([(1, 0, 1)], id='t_junction'),
        pytest.param([(2, 0, 1), (2, 1, 2)], id='collinear_end_to_end'),
    ],
)
def test_svg_vertical_endpoints_do_not_split(verticals: list[tuple[int, int, int]]) -> None:
    tdd = _labeled_tdd(3)
    tdd.horizontal_line(1, 0, 4)
    for x, y1, y2 in verticals:
        tdd.vertical_line(x, y1, y2)
    h_lines, _ = _parse_svg_lines(tdd_to_svg(tdd))
    assert len(next(iter(h_lines.values()))) == 1


def test_svg_overlapping_collinear_verticals() -> None:
    tdd = _labeled_tdd(4)
    tdd.horizontal_line(1, 0, 3)
    tdd.horizontal_line(2, 0, 3)
    tdd.vertical_line(1, 0, 2)
    tdd.vertical_line(1, 1, 3)
    h_lines, v_lines = _parse_svg_lines(tdd_to_svg(tdd))
    (vx,) = v_lines.keys()
    expected_half = svg_module.VERTICAL_LINE_STROKE_WIDTH / 2 + svg_module.CROSSING_GAP
    for segs in h_lines.values():
        assert len(segs) == 2
        [(gap_lo, gap_hi)] = _gap_intervals(segs)
        assert (gap_lo, gap_hi) == pytest.approx((vx - expected_half, vx + expected_half))


def test_svg_half_integer_row_crossing() -> None:
    tdd = _labeled_tdd(3)
    tdd.horizontal_line(1.5, 1, 4)
    tdd.vertical_line(1, 1.5, 2)
    tdd.vertical_line(4, 1.5, 2)
    tdd.vertical_line(2, 0, 3)
    h_lines, _ = _parse_svg_lines(tdd_to_svg(tdd))
    segs = next(iter(h_lines.values()))
    assert len(segs) == 2
    assert all(stroke == 'black' for _, _, stroke, _ in segs)


def test_svg_reversed_line_endpoints() -> None:
    tdd = cirq.TextDiagramDrawer(
        horizontal_lines=[
            _HorizontalLine(1, 4, 0, False, False),
            _HorizontalLine(2, 4, 0, False, False),
        ],
        vertical_lines=[_VerticalLine(2, 2, 0, False, False)],
    )
    for r in range(3):
        tdd.write(0, r, f'{r}:')
    tdd.write(4, 0, 'X')
    h_lines, v_lines = _parse_svg_lines(tdd_to_svg(tdd))
    (vx,) = v_lines.keys()
    rows = sorted(h_lines)
    expected_half = svg_module.VERTICAL_LINE_STROKE_WIDTH / 2 + svg_module.CROSSING_GAP
    [(gap_lo, gap_hi)] = _gap_intervals(h_lines[rows[0]])
    assert (gap_lo, gap_hi) == pytest.approx((vx - expected_half, vx + expected_half))
    [(uncut_x1, uncut_x2, _, _)] = h_lines[rows[1]]
    assert uncut_x1 > uncut_x2


def test_svg_float_column_index() -> None:
    tdd = _labeled_tdd(3)
    tdd.horizontal_line(1, 0, 3)
    tdd.vertical_line(1.0, 0, 2)
    h_lines, _ = _parse_svg_lines(tdd_to_svg(tdd))
    assert len(next(iter(h_lines.values()))) == 2


def test_svg_mixed_single_and_doubled_verticals() -> None:
    tdd = _labeled_tdd(3)
    tdd.horizontal_line(1, 0, 3)
    tdd.vertical_line(1, 0, 2, doubled=False)
    tdd.vertical_line(1, 0, 2, doubled=True)
    h_lines, v_lines = _parse_svg_lines(tdd_to_svg(tdd))
    vx = sorted(v_lines)[1]
    doubled_half = (
        DOUBLED_LINE_OFFSET
        + svg_module.DOUBLED_VERTICAL_LINE_STROKE_WIDTH / 2
        + svg_module.CROSSING_GAP
    )
    [(gap_lo, gap_hi)] = _gap_intervals(next(iter(h_lines.values())))
    assert (gap_lo, gap_hi) == pytest.approx((vx - doubled_half, vx + doubled_half))


def test_svg_reversed_qubit_order_and_gate_direction() -> None:
    q0, q1, q2 = cirq.LineQubit.range(3)
    expected_gap = 2 * (svg_module.VERTICAL_LINE_STROKE_WIDTH / 2 + svg_module.CROSSING_GAP)

    for circuit, qubit_order in [
        (cirq.Circuit(cirq.CNOT(q2, q0)), [q0, q1, q2]),
        (cirq.Circuit(cirq.CNOT(q0, q2)), [q2, q1, q0]),
        (cirq.Circuit(cirq.CNOT(q2, q0)), [q2, q1, q0]),
    ]:
        tdd = circuit.to_text_diagram_drawer(transpose=False, qubit_order=qubit_order)
        h_lines, _ = _parse_svg_lines(tdd_to_svg(tdd))
        rows = sorted(h_lines)
        assert [len(h_lines[y]) for y in rows] == [1, 2, 1]
        [(gap_lo, gap_hi)] = _gap_intervals(h_lines[rows[1]])
        assert gap_hi - gap_lo == pytest.approx(expected_gap)


def test_box_padding_sizing_and_baselines() -> None:
    a, b = cirq.LineQubit.range(2)
    circuit = cirq.Circuit(cirq.H(a), cirq.rx(0.5).on(a), cirq.CNOT(a, b), cirq.SWAP(a, b))
    svg = SVGCircuit(circuit)._repr_svg_()
    boxes = [(float(w), float(h)) for w, h in _GATE_BOX_RE.findall(svg)]
    assert len(boxes) == 2
    assert all(h == 26.0 for _, h in boxes)
    ws = sorted(w for w, _ in boxes)
    assert ws[0] == 26.0
    assert _SOLID_DOT_RE.findall(svg) == ['5.0']
    [cp_match] = _CIRCLED_PLUS_RE.finditer(svg)
    assert (cp_match.group('r'), cp_match.group('sw')) == ('9.0', '2.0')
    assert re.search(r'<text[^>]*dominant-baseline="central"[^>]*>H</text>', svg)
    assert re.search(r'<text[^>]*font-size="20px"[^>]*>×</text>', svg)
    rx_match = re.search(r'<text[^>]*dominant-baseline="middle"[^>]*>(Rx\([^<]*)</text>', svg)
    assert rx_match is not None
    rx_text_w, _ = svg_module._get_text_extents(rx_match.group(1), fontsize=14)
    assert ws[1] == pytest.approx(rx_text_w + 1 + 2 * svg_module._BOX_PADDING)
    assert ws[1] > ws[0]


def test_whitespace_label_box_padding() -> None:
    tdd = cirq.TextDiagramDrawer()
    tdd.write(0, 0, '0:')
    tdd.write(1, 0, ' ')
    tdd.horizontal_line(0, 0, 1)
    assert _GATE_BOX_RE.findall(tdd_to_svg(tdd)) == [('26.0', '26.0')]


@pytest.mark.parametrize(
    'ref_boxwidth,ref_boxheight,expected_box,expected_ctrl_r,expected_cp_r,expected_cp_sw',
    [
        pytest.param(None, 40, (40.0, 40.0), '5.0', '9.0', '2.0', id='height_only_40'),
        pytest.param(None, 48, (48.0, 48.0), '6.0', '10.8', '2.4', id='height_only_48'),
        pytest.param(30, None, (30.0, 26.0), '5.0', '6.75', '1.5', id='width_only_30'),
        pytest.param(80, 30, (80.0, 30.0), '3.75', '6.75', '1.5', id='wide_asymmetric'),
        pytest.param(30, 80, (30.0, 80.0), '10.0', '6.75', '1.5', id='tall_asymmetric'),
    ],
)
def test_tdd_to_svg_explicit_ref_box_overrides(
    ref_boxwidth: float | None,
    ref_boxheight: float | None,
    expected_box: tuple[float, float],
    expected_ctrl_r: str,
    expected_cp_r: str,
    expected_cp_sw: str,
) -> None:
    a, b = cirq.LineQubit.range(2)
    tdd = cirq.Circuit(cirq.H(a), cirq.CNOT(a, b)).to_text_diagram_drawer(transpose=False)
    svg = tdd_to_svg(tdd, ref_boxwidth=ref_boxwidth, ref_boxheight=ref_boxheight)
    [(w, h)] = _GATE_BOX_RE.findall(svg)
    assert (float(w), float(h)) == expected_box
    assert _SOLID_DOT_RE.findall(svg) == [expected_ctrl_r]
    [cp_match] = _CIRCLED_PLUS_RE.finditer(svg)
    assert (cp_match.group('r'), cp_match.group('sw')) == (expected_cp_r, expected_cp_sw)


@pytest.mark.parametrize(
    'symbol,fontsize',
    [pytest.param('|', 18, id='single_char'), pytest.param('Åg', 14, id='multi_char')],
)
def test_tall_symbol_grows_box_height(symbol: str, fontsize: int) -> None:
    tdd = cirq.TextDiagramDrawer()
    tdd.write(0, 0, '0:')
    tdd.write(1, 0, 'H')
    tdd.write(2, 0, symbol)
    tdd.horizontal_line(0, 0, 2)
    svg = tdd_to_svg(tdd)
    boxes = [(float(w), float(h)) for w, h in _GATE_BOX_RE.findall(svg)]
    text_w, text_h = svg_module._get_text_extents(symbol, fontsize=fontsize)
    expected_h = text_h + 1 + 2 * svg_module._BOX_PADDING
    expected_w = max(expected_h, text_w + 1 + 2 * svg_module._BOX_PADDING)
    assert expected_h > 26.0
    assert [h for _, h in boxes] == pytest.approx([expected_h, expected_h])
    assert [w for w, _ in boxes] == pytest.approx([expected_h, expected_w])


def _controlled_x_circuits() -> list[tuple[str, cirq.Circuit, int]]:
    a, b, c, d = cirq.LineQubit.range(4)
    qd0, qd1 = cirq.LineQid(0, dimension=3), cirq.LineQid(1, dimension=2)
    cond = cirq.SympyCondition(sympy.Eq(sympy.Symbol('m') + 1, 2))
    sop = [(0, 1), (1, 0)]
    return [
        ('cnot', cirq.Circuit(cirq.CNOT(a, b)), 1),
        ('cnot_reversed', cirq.Circuit(cirq.CNOT(b, a)), 1),
        (
            'multiple_cnots',
            cirq.Circuit(
                cirq.Moment(cirq.CNOT(a, b), cirq.CNOT(c, d)), cirq.Moment(cirq.CNOT(b, c))
            ),
            3,
        ),
        ('toffoli_middle', cirq.Circuit(cirq.TOFFOLI(a, c, b)), 1),
        ('zero_control', cirq.Circuit(cirq.X.controlled(control_values=[0]).on(a, b)), 1),
        (
            'multi_value_qudit',
            cirq.Circuit(
                cirq.X.controlled(control_values=[[0, 1]], control_qid_shape=(3,)).on(qd0, qd1)
            ),
            1,
        ),
        (
            'sop_unnamed',
            cirq.Circuit(cirq.X.controlled(control_values=cirq.SumOfProducts(sop)).on(a, b, c)),
            1,
        ),
        (
            'sop_one_char_name',
            cirq.Circuit(
                cirq.X.controlled(control_values=cirq.SumOfProducts(sop, name='a')).on(a, b, c)
            ),
            1,
        ),
        (
            'sop_nested_parens',
            cirq.Circuit(
                cirq.X.controlled(control_values=cirq.SumOfProducts(sop, name='f(x)')).on(a, b, c)
            ),
            1,
        ),
        (
            'neg_z_x',
            cirq.Circuit(cirq.PauliInteractionGate(cirq.Z, True, cirq.X, False).on(a, b)),
            1,
        ),
        ('virtual_tag', cirq.Circuit(cirq.CNOT(a, b).with_tags(cirq.VirtualTag())), 1),
        ('nested_tag', cirq.Circuit(cirq.CNOT(a, b).with_tags('a[b]')), 1),
        ('unbalanced_tag', cirq.Circuit(cirq.CNOT(a, b).with_tags('a]b')), 1),
        ('caret_in_tag', cirq.Circuit(cirq.CNOT(a, b).with_tags('a^b')), 1),
        ('stacked_while', cirq.Circuit(cirq.While('m', cirq.CNOT(a, b).with_tags('t'))), 1),
        ('if_sympy', cirq.Circuit(cirq.If(cond, cirq.CNOT(a, b).with_tags('t'))), 1),
        (
            'xor_condition',
            cirq.Circuit(
                cirq.CNOT(a, b).with_classical_controls(
                    cirq.SympyCondition(sympy.Xor(sympy.Symbol('m'), sympy.Symbol('n')))
                )
            ),
            1,
        ),
        (
            'stacked_conditions',
            cirq.Circuit(
                cirq.X.controlled(control_values=[0])
                .on(a, b)
                .with_classical_controls(cond)
                .with_tags('t')
            ),
            1,
        ),
        (
            'measured_classical',
            cirq.Circuit(cirq.measure(c, key='m'), cirq.If('m', cirq.CNOT(a, b))),
            1,
        ),
    ]


@pytest.mark.parametrize(
    'circuit,expected_count',
    [pytest.param(c, count, id=name) for name, c, count in _controlled_x_circuits()],
)
def test_controlled_x_renders_circled_plus(circuit: cirq.Circuit, expected_count: int) -> None:
    svg = circuit_to_svg(circuit)
    assert len(_CIRCLED_PLUS_RE.findall(svg)) == expected_count
    boxed = _BOXED_LABEL_RE.findall(svg)
    assert 'X' not in boxed
    assert '@' not in boxed


def _ineligible_x_circuits() -> list[tuple[str, cirq.Circuit]]:
    a, b, c = cirq.LineQubit.range(3)
    sop = [(0, 1), (1, 0)]
    return [
        ('standalone_x', cirq.Circuit(cirq.X(a))),
        ('cnot_pow_half', cirq.Circuit((cirq.CNOT**0.5).on(a, b))),
        ('ccx_pow_neg1', cirq.Circuit((cirq.CCX**-1).on(a, b, c))),
        (
            'reversed_pauli_pow_half',
            cirq.Circuit((cirq.PauliInteractionGate(cirq.Z, False, cirq.X, False) ** 0.5).on(b, a)),
        ),
        (
            'reversed_pauli_tagged_nested_pow',
            cirq.Circuit(
                (
                    cirq.PauliInteractionGate(cirq.Z, False, cirq.X, False)
                    ** (sympy.sin(sympy.Symbol('t')) + 1)
                )
                .on(b, a)
                .with_tags('t')
            ),
        ),
        (
            'reversed_sop_pow_half',
            cirq.Circuit(
                cirq.ControlledGate(cirq.X**0.5, control_values=cirq.SumOfProducts(sop)).on(b, c, a)
            ),
        ),
        (
            'reversed_sop_gateop_pow',
            # GateOperation bypasses ControlledGate.on() -> ControlledOperation so '^0.5'
            # attaches to the bottom control wire ('@(10)^0.5'), leaving 'X' bare.
            cirq.Circuit(
                cirq.GateOperation(
                    cirq.ControlledGate(cirq.X**0.5, control_values=cirq.SumOfProducts(sop)),
                    (b, c, a),
                )
            ),
        ),
        (
            'controlled_xx_interaction',
            cirq.Circuit(
                cirq.PauliInteractionGate(cirq.X, False, cirq.X, False).on(b, c).controlled_by(a)
            ),
        ),
        (
            'controlled_parallel_x2',
            cirq.Circuit(cirq.ControlledGate(cirq.ParallelGate(cirq.X, 2)).on(a, b, c)),
        ),
        ('classical_if_x', cirq.Circuit(cirq.measure(b, key='m'), cirq.If('m', cirq.X(a)))),
        ('classical_while_x', cirq.Circuit(cirq.While('m', cirq.X(a)))),
        ('xx_gate', cirq.Circuit(cirq.XX(a, b))),
        ('pauli_string_zx', cirq.Circuit(cirq.PauliString(cirq.Z(a), cirq.X(b)))),
        ('tagged_target', cirq.Circuit(cirq.ControlledOperation([a], cirq.X(b).with_tags('t')))),
        ('multiline_control_tag', cirq.Circuit(cirq.CNOT(a, b).with_tags('a\nb'))),
    ]


@pytest.mark.parametrize(
    'circuit', [pytest.param(c, id=name) for name, c in _ineligible_x_circuits()]
)
def test_non_controlled_or_ineligible_x_stays_boxed(circuit: cirq.Circuit) -> None:
    svg = circuit_to_svg(circuit)
    assert not re.search(r'<circle[^>]*fill="white"', svg)
    assert any('X' in label for label in _BOXED_LABEL_RE.findall(svg))


def test_circled_plus_geometry_alignment_and_z_order() -> None:
    a, b, c = cirq.LineQubit.range(3)
    for circuit in (cirq.Circuit(cirq.CNOT(a, b)), cirq.Circuit(cirq.TOFFOLI(a, c, b))):
        svg = circuit_to_svg(circuit)
        assert _CIRCLED_PLUS_RE.finditer(svg)

    # Wide moment column keeps symbol circular; asymmetric box scales by min(w, h).
    wide = cirq.Circuit(
        cirq.Moment(
            cirq.CNOT(a, b), cirq.PhasedXPowGate(exponent=0.123, phase_exponent=0.456).on(c)
        )
    )
    [wide_match] = _CIRCLED_PLUS_RE.finditer(circuit_to_svg(wide))
    assert (wide_match.group('r'), wide_match.group('sw')) == ('9.0', '2.0')


def test_tdd_to_svg_ignores_qubit_column_and_zero_length_vertical_lines() -> None:
    tdd = cirq.TextDiagramDrawer()
    tdd.write(0, 0, '@')
    tdd.write(0, 1, 'X')
    tdd.write(1, 0, 'X')
    tdd.horizontal_line(0, 0, 1)
    tdd.horizontal_line(1, 0, 1)
    tdd.vertical_line(0, 0, 1)
    tdd.vertical_line(1, 0, 0)

    svg = svg_module.tdd_to_svg(tdd)
    assert not re.search(r'<circle[^>]*fill="white"', svg)
    assert _BOXED_LABEL_RE.findall(svg) == ['X']


def test_svg_classical_controls_doubled_lines() -> None:
    q0, q1 = cirq.LineQubit.range(2)
    circuit = cirq.Circuit(
        cirq.CNOT(q0, q1), cirq.measure(q0, key='m'), cirq.Z(q1).with_classical_controls('m')
    )
    root = ET.fromstring(circuit_to_svg(circuit))
    # Exclude the two crosshair lines that make up CNOT's circled-plus symbol.
    cnot_circle = root.find(f'{_SVG_NS}circle[@fill="white"]')
    assert cnot_circle is not None
    cx, cy, r = (float(cnot_circle.attrib[k]) for k in ('cx', 'cy', 'r'))
    crosshairs = {
        (round(cx - r, 2), cy, round(cx + r, 2), cy),
        (cx, round(cy - r, 2), cx, round(cy + r, 2)),
    }
    all_lines = [el.attrib for el in root.findall(f'{_SVG_NS}line')]
    lines = [
        a
        for a in all_lines
        if tuple(float(a[k]) for k in ('x1', 'y1', 'x2', 'y2')) not in crosshairs
    ]
    assert len(lines) == len(all_lines) - 2
    horiz = sorted(
        (a for a in lines if a['y1'] == a['y2']), key=lambda a: (float(a['y1']), float(a['x1']))
    )
    vert = sorted((a for a in lines if a['x1'] == a['x2']), key=lambda a: float(a['x1']))
    texts = {
        el.text.strip(): (float(el.attrib['x']), float(el.attrib['y']))
        for el in root.findall(f'{_SVG_NS}text')
        if el.text
    }
    offset = DOUBLED_LINE_OFFSET
    y0, y1, ym = texts['0:'][1], texts['1:'][1], texts['m:'][1]
    rects = [el.attrib for el in root.findall(f'{_SVG_NS}rect') if el.attrib['stroke-width'] != '0']
    [meas_rect] = [r for r in rects if float(r['y']) + float(r['height']) / 2 == y0]
    x_meas = float(meas_rect['x']) + float(meas_rect['width']) / 2
    x_cnot, x_ctrl = cx, texts['^'][0]

    assert len(horiz) + len(vert) == len(lines)
    # y1 is crossed non-interactively by measure(q0, key='m') and splits into two segments.
    assert [float(a['y1']) for a in horiz] == [y0, y1, y1, ym - offset, ym + offset]
    assert len({(a['x1'], a['x2']) for a in (horiz[0], horiz[3], horiz[4])}) == 1
    assert (horiz[1]['x1'], horiz[2]['x2']) == (horiz[0]['x1'], horiz[0]['x2'])
    doubled_half = (
        offset + svg_module.DOUBLED_VERTICAL_LINE_STROKE_WIDTH / 2 + svg_module.CROSSING_GAP
    )
    assert float(horiz[1]['x2']) == pytest.approx(x_meas - doubled_half)
    assert float(horiz[2]['x1']) == pytest.approx(x_meas + doubled_half)
    assert float(horiz[4]['y1']) - float(horiz[3]['y1']) > float(horiz[3]['stroke-width'])
    assert all(a['stroke-width'] == '1' for a in horiz)

    assert [float(a['x1']) for a in vert] == [
        x_cnot,
        x_meas - offset,
        x_meas + offset,
        x_ctrl - offset,
        x_ctrl + offset,
    ]
    assert [float(a['y1']) for a in vert] == [y0, y0, y0, y1, y1]
    assert [float(a['y2']) for a in vert] == [y1, ym, ym, ym, ym]
    assert [a['stroke-width'] for a in vert] == ['3', '1', '1', '1', '1']


def test_tdd_to_svg_black_horizontal_lines() -> None:
    tdd = cirq.TextDiagramDrawer()
    tdd.write(0, 0, '0:')
    tdd.write(0, 1, '1:')
    tdd.horizontal_line(0, 1, 2, doubled=False)
    tdd.horizontal_line(1, 1, 2, doubled=True)

    root = ET.fromstring(tdd_to_svg(tdd))
    ys = {el.text: float(el.attrib['y']) for el in root.findall(f'{_SVG_NS}text') if el.text}
    lines = sorted(
        (el.attrib for el in root.findall(f'{_SVG_NS}line')), key=lambda a: float(a['y1'])
    )
    offset = DOUBLED_LINE_OFFSET
    assert [float(a['y1']) for a in lines] == [ys['0:'], ys['1:'] - offset, ys['1:'] + offset]
    assert all(a['y1'] == a['y2'] and a['stroke-width'] == '1' for a in lines)
    assert len({(a['x1'], a['x2']) for a in lines}) == 1


@pytest.mark.parametrize(
    'coords,stroke,strokewidth,offset_xy',
    [
        pytest.param((10.0, 20.0, 59.0, 20.0), 'black', 1, (0.0, DOUBLED_LINE_OFFSET), id='horiz'),
        pytest.param(
            (59.0, 20.0, 10.0, 20.0), 'black', 1, (0.0, DOUBLED_LINE_OFFSET), id='horiz_rev'
        ),
        pytest.param((15.0, 10.0, 15.0, 59.0), 'red', 2, (DOUBLED_LINE_OFFSET, 0.0), id='vert'),
        pytest.param(
            (15.0, 59.0, 15.0, 10.0), 'black', 1, (DOUBLED_LINE_OFFSET, 0.0), id='vert_rev'
        ),
        pytest.param(
            (0.0, 0.0, 10.0, 0.0), 'black', 1, (0.0, DOUBLED_LINE_OFFSET), id='horiz_origin'
        ),
        pytest.param(
            (0.0, 0.0, 0.0, 10.0), 'black', 1, (DOUBLED_LINE_OFFSET, 0.0), id='vert_origin'
        ),
    ],
)
def test_line_doubled(
    coords: tuple[float, float, float, float],
    stroke: str,
    strokewidth: float,
    offset_xy: tuple[float, float],
) -> None:
    x1, y1, x2, y2 = coords
    dx, dy = offset_xy
    svg = _line(x1, y1, x2, y2, stroke=stroke, strokewidth=strokewidth, doubled=True)
    lines = [el.attrib for el in ET.fromstring(f'<svg>{svg}</svg>').findall('line')]
    assert len(lines) == 2
    assert all(a['stroke-width'] == str(strokewidth) for a in lines)
    assert all(a[k] != '-0.0' for a in lines for k in ('x1', 'x2', 'y1', 'y2'))
    actual = sorted((float(a['x1']), float(a['y1']), float(a['x2']), float(a['y2'])) for a in lines)
    expected = sorted([(x1 - dx, y1 - dy, x2 - dx, y2 - dy), (x1 + dx, y1 + dy, x2 + dx, y2 + dy)])
    assert actual == expected


def test_line_doubled_zero_length() -> None:
    svg = _line(5.0, 7.0, 5.0, 7.0, doubled=True)
    lines = ET.fromstring(f'<svg>{svg}</svg>').findall('line')
    assert len(lines) == 2


def test_svg_negative_control() -> None:
    a, b, c = cirq.LineQubit.range(3)
    svg = circuit_to_svg(cirq.Circuit(cirq.X(c).controlled_by(a, b, control_values=[0, 1])))
    _ = IPython.display.SVG(svg)
    assert re.search(
        r'<circle[^>]*r="4\.25"[^>]*stroke="black" fill="white" stroke-width="1\.5" />', svg
    )
    assert re.search(r'<circle cx="[^"]+" cy="[^"]+" r="5\.0" />', svg)
    assert '>(0)</text>' not in svg

    # Negative controls are unboxed and keep a fixed radius alongside default-sized gate boxes.
    neg_z_svg = circuit_to_svg(cirq.Circuit(cirq.Z(b).controlled_by(a, control_values=[0])))
    assert _GATE_BOX_RE.findall(neg_z_svg) == [('26.0', '26.0')]
    assert re.findall(rf'<circle [^>]*r="({_NUM})"[^>]*/>', neg_z_svg) == ['4.25']


def test_svg_qudit_zero_control() -> None:
    q0 = cirq.LineQid(0, dimension=3)
    q1 = cirq.LineQubit(1)
    svg = circuit_to_svg(cirq.Circuit(cirq.X(q1).controlled_by(q0, control_values=[0])))
    _ = IPython.display.SVG(svg)
    assert len(re.findall(r'<circle\b', svg)) == 1
    assert len(_CIRCLED_PLUS_RE.findall(svg)) == 1
    assert '>(0)</text>' in svg


def test_svg_measurement() -> None:
    q0, q1 = cirq.LineQubit.range(2)
    circuit = cirq.Circuit(
        cirq.measure(q0),
        cirq.measure(q1, key='z'),
        cirq.measure(q0, invert_mask=(True,)),
        cirq.measure(q0, confusion_map={(0,): np.eye(2)}),
        cirq.measure(q0, key=''),
        cirq.measure(q0, key='   '),
        cirq.measure(q0, key='a\nb'),
        cirq.measure_single_paulistring(cirq.X(q0)),
        cirq.measure(q0).with_tags('tag'),
        cirq.While("k'", cirq.measure(q0, key='a')),
    )
    svg = circuit_to_svg(circuit)
    root = ET.fromstring(svg)
    paths = [el.attrib for el in root.findall(f'{_SVG_NS}path')]
    texts = {el.text.strip(): el.attrib for el in root.findall(f'{_SVG_NS}text') if el.text}

    assert len(paths) == 2
    assert all(
        p['fill'] == 'none' and p['stroke'] == 'black' and p['stroke-width'] == '1' for p in paths
    )
    assert 'M' not in texts and "M('z')" not in texts
    assert set(_BOXED_LABEL_RE.findall(svg)) == {
        '!M',
        '?M',
        "M('')",
        "M('   ')",
        '?',
        'M(X)',
        'M[tag]',
        "M('a')(While=k')",
        '^',
    }
    assert texts['z']['font-size'] == '8px'
    assert float(texts['z']['y']) > float(texts['1:']['y'])


def test_svg_measurement_box_sizing() -> None:
    q0 = cirq.LineQubit(0)
    tall_key_svg = circuit_to_svg(cirq.Circuit(cirq.measure(q0, key='Åg')))
    assert _GATE_BOX_RE.findall(tall_key_svg) == [('26.0', '26.0')]

    long_key = 'long_measurement_key'
    long_key_svg = circuit_to_svg(cirq.Circuit(cirq.measure(q0, key=long_key)))
    [(w, h)] = [(float(w), float(h)) for w, h in _GATE_BOX_RE.findall(long_key_svg)]
    key_w, _ = svg_module._get_text_extents(long_key, fontsize=8)
    assert h == 26.0
    assert w == pytest.approx(key_w + 1 + 2 * svg_module._BOX_PADDING)

    tdd = cirq.Circuit(cirq.measure(q0, key='z')).to_text_diagram_drawer(transpose=False)
    root = ET.fromstring(tdd_to_svg(tdd, ref_boxwidth=40, ref_boxheight=40))
    texts = {el.text.strip(): el.attrib for el in root.findall(f'{_SVG_NS}text') if el.text}
    assert texts['z']['font-size'] == '12px'

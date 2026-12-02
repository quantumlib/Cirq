# pylint: disable=wrong-or-nonexistent-copyright-notice

from __future__ import annotations

import re
import xml.etree.ElementTree as ET
from collections import defaultdict
from collections.abc import Sequence

import IPython.display
import numpy as np
import pytest

import cirq
from cirq.circuits.text_diagram_drawer import _HorizontalLine, _VerticalLine
from cirq.contrib.svg import circuit_to_svg, svg as svg_module, SVGCircuit
from cirq.contrib.svg.svg import _line, DOUBLED_LINE_OFFSET, tdd_to_svg

_SVG_NS = '{http://www.w3.org/2000/svg}'


def test_svg() -> None:
    a, b, c = cirq.LineQubit.range(3)

    svg_text = circuit_to_svg(
        cirq.Circuit(
            cirq.CNOT(a, b),
            cirq.CZ(b, c),
            cirq.SWAP(a, c),
            cirq.PhasedXPowGate(exponent=0.123, phase_exponent=0.456).on(c),
            cirq.Z(a),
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
    """Parses `<line>` elements from an SVG string into horizontal and vertical dicts."""
    root = ET.fromstring(svg_text)
    h_lines: dict[float, list[tuple[float, float, str, str]]] = defaultdict(list)
    v_lines: dict[float, list[tuple[float, float, str, str]]] = defaultdict(list)
    for elem in root.findall(f'{_SVG_NS}line'):
        x1 = float(elem.attrib['x1'])
        x2 = float(elem.attrib['x2'])
        y1 = float(elem.attrib['y1'])
        y2 = float(elem.attrib['y2'])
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


def test_svg_tight_layouts_and_large_crossing_gap() -> None:
    # Hand-built drawer with two adjacent empty crossing columns at x=1 and x=2
    # so col_x(2) - col_x(1) equals col_padding exactly.
    tdd_tight = cirq.TextDiagramDrawer()
    tdd_tight.write(0, 0, '0:')
    tdd_tight.write(0, 1, '1:')
    tdd_tight.write(0, 2, '2:')
    tdd_tight.horizontal_line(1, 0, 3)
    tdd_tight.vertical_line(1, 0, 2)
    tdd_tight.vertical_line(2, 0, 2)

    # d = 10 < 11.0 px: openings overlap and merge into a single clean gap; all segments x2 > x1.
    h_merged, v_merged = _parse_svg_lines(tdd_to_svg(tdd_tight, ref_boxwidth=10, col_padding=10))
    vxs = sorted(v_merged)
    assert vxs[1] - vxs[0] == pytest.approx(10.0)
    segs_merged = next(iter(h_merged.values()))
    assert len(segs_merged) == 2
    assert all(x2 > x1 for x1, x2, _, _ in segs_merged)
    expected_half = svg_module.VERTICAL_LINE_STROKE_WIDTH / 2 + svg_module.CROSSING_GAP
    [(gap_lo, gap_hi)] = _gap_intervals(segs_merged)
    assert gap_lo == pytest.approx(vxs[0] - expected_half)
    assert gap_hi == pytest.approx(vxs[1] + expected_half)

    # d = 12 > 11.0 px: small positive-length inter-column segment (1.0 px) is preserved.
    h_kept, v_kept = _parse_svg_lines(tdd_to_svg(tdd_tight, ref_boxwidth=12, col_padding=12))
    vxs_kept = sorted(v_kept)
    assert vxs_kept[1] - vxs_kept[0] == pytest.approx(12.0)
    segs_kept = next(iter(h_kept.values()))
    assert len(segs_kept) == 3
    assert segs_kept[1][1] - segs_kept[1][0] == pytest.approx(1.0)
    assert all(x2 > x1 for x1, x2, _, _ in segs_kept)

    # Normal circuit with large explicit crossing_gap=18.0 keeps inter-column segment.
    q0, q1, q2 = cirq.LineQubit.range(3)
    tdd_pair = cirq.Circuit(cirq.CNOT(q0, q2), cirq.CZ(q0, q2)).to_text_diagram_drawer(
        transpose=False, qubit_order=[q0, q1, q2]
    )
    h_large, _ = _parse_svg_lines(tdd_to_svg(tdd_pair, crossing_gap=18.0))
    rows_large = sorted(h_large)
    assert len(h_large[rows_large[1]]) == 3
    assert all(x2 > x1 for x1, x2, _, _ in h_large[rows_large[1]])

    # Huge crossing_gap=1e6 erases the crossed wire cleanly without degenerate segments or crash.
    h_huge, _ = _parse_svg_lines(tdd_to_svg(tdd_pair, crossing_gap=1e6))
    for segs in h_huge.values():
        assert all(x2 > x1 for x1, x2, _, _ in segs)
    # Uncrossed wires q0 and q2 still exist; crossed wire q1 is completely cut away.
    assert len(h_huge) == 2


def test_svg_hand_built_tdd_edge_cases() -> None:
    # 1. Single T-junction (vertical ends on horizontal with no entry) -> no split.
    tdd_t = cirq.TextDiagramDrawer()
    for r in range(3):
        tdd_t.write(0, r, f'{r}:')
    tdd_t.horizontal_line(1, 0, 3)
    tdd_t.vertical_line(1, 0, 1)
    h_t, _ = _parse_svg_lines(tdd_to_svg(tdd_t))
    assert len(next(iter(h_t.values()))) == 1

    # 2. End-to-end collinear verticals (2, 0, 1) + (2, 1, 2) meeting on row 1 -> no split.
    tdd_col = cirq.TextDiagramDrawer()
    for r in range(3):
        tdd_col.write(0, r, f'{r}:')
    tdd_col.horizontal_line(1, 0, 4)
    tdd_col.vertical_line(2, 0, 1)
    tdd_col.vertical_line(2, 1, 2)
    h_col, _ = _parse_svg_lines(tdd_to_svg(tdd_col))
    assert len(next(iter(h_col.values()))) == 1

    # 3. Overlapping collinear verticals (6, 0, 2) + (6, 1, 3) -> deduplicated gap on rows 1 and 2.
    tdd_ov = cirq.TextDiagramDrawer()
    for r in range(4):
        tdd_ov.write(0, r, f'{r}:')
    tdd_ov.horizontal_line(1, 0, 7)
    tdd_ov.horizontal_line(2, 0, 7)
    tdd_ov.vertical_line(6, 0, 2)
    tdd_ov.vertical_line(6, 1, 3)
    h_ov, v_ov = _parse_svg_lines(tdd_to_svg(tdd_ov))
    (vx_ov,) = v_ov.keys()
    expected_half = svg_module.VERTICAL_LINE_STROKE_WIDTH / 2 + svg_module.CROSSING_GAP
    for segs in h_ov.values():
        assert len(segs) == 2
        [(gap_lo, gap_hi)] = _gap_intervals(segs)
        assert gap_lo == pytest.approx(vx_ov - expected_half)
        assert gap_hi == pytest.approx(vx_ov + expected_half)

    # 4. Half-integer horizontal row (y=1.5) crossed by a vertical line -> split, black stroke,
    #    with corner verticals intact.
    tdd_half = cirq.TextDiagramDrawer()
    for r in range(3):
        tdd_half.write(0, r, f'{r}:')
    tdd_half.horizontal_line(1.5, 1, 4)
    tdd_half.vertical_line(1, 1.5, 2)
    tdd_half.vertical_line(4, 1.5, 2)
    tdd_half.vertical_line(2, 0, 3)
    h_half, _ = _parse_svg_lines(tdd_to_svg(tdd_half))
    segs_half = next(iter(h_half.values()))
    assert len(segs_half) == 2
    assert all(stroke == 'black' for _, _, stroke, _ in segs_half)

    # 5. Reversed endpoints on both vertical and horizontal lines -> crossings split cleanly;
    #    uncut reversed horizontal line preserves (x1, x2) endpoint order.
    tdd_rev = cirq.TextDiagramDrawer(
        horizontal_lines=[
            _HorizontalLine(1, 4, 0, False, False),
            _HorizontalLine(2, 4, 0, False, False),
        ],
        vertical_lines=[_VerticalLine(2, 2, 0, False, False)],
    )
    for r in range(3):
        tdd_rev.write(0, r, f'{r}:')
    tdd_rev.write(4, 0, 'X')
    h_rev, v_rev = _parse_svg_lines(tdd_to_svg(tdd_rev))
    (vx_rev,) = v_rev.keys()
    rows_rev = sorted(h_rev)
    # Row 1 is strictly inside vertical (2, 2, 0) -> split into 2 segments.
    assert len(h_rev[rows_rev[0]]) == 2
    [(gap_lo, gap_hi)] = _gap_intervals(h_rev[rows_rev[0]])
    assert gap_lo == pytest.approx(vx_rev - expected_half)
    assert gap_hi == pytest.approx(vx_rev + expected_half)
    # Row 2 is an endpoint of vertical (2, 2, 0) -> uncut and preserves reversed x1 > x2 order.
    [(uncut_x1, uncut_x2, _, _)] = h_rev[rows_rev[1]]
    assert uncut_x1 > uncut_x2

    # 6. Float-valued integer column index vertical_line(1.0, 0, 2) renders and splits cleanly.
    tdd_float = cirq.TextDiagramDrawer()
    for r in range(3):
        tdd_float.write(0, r, f'{r}:')
    tdd_float.horizontal_line(1, 0, 3)
    tdd_float.vertical_line(1.0, 0, 2)
    h_float, _ = _parse_svg_lines(tdd_to_svg(tdd_float))
    assert len(next(iter(h_float.values()))) == 2

    # 7. Overlapping single and doubled verticals in the same column use the wider doubled gap.
    tdd_mixed = cirq.TextDiagramDrawer()
    for r in range(3):
        tdd_mixed.write(0, r, f'{r}:')
    tdd_mixed.horizontal_line(1, 0, 3)
    tdd_mixed.vertical_line(1, 0, 2, doubled=False)
    tdd_mixed.vertical_line(1, 0, 2, doubled=True)
    h_mixed, v_mixed = _parse_svg_lines(tdd_to_svg(tdd_mixed))
    # 3 vertical lines at vx - offset, vx, vx + offset; middle one is vx.
    vx_mixed = sorted(v_mixed)[1]
    doubled_half = (
        DOUBLED_LINE_OFFSET
        + svg_module.DOUBLED_VERTICAL_LINE_STROKE_WIDTH / 2
        + svg_module.CROSSING_GAP
    )
    [(gap_lo, gap_hi)] = _gap_intervals(next(iter(h_mixed.values())))
    assert gap_lo == pytest.approx(vx_mixed - doubled_half)
    assert gap_hi == pytest.approx(vx_mixed + doubled_half)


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


def test_svg_classical_controls_doubled_lines() -> None:
    q0, q1 = cirq.LineQubit.range(2)
    circuit = cirq.Circuit(
        cirq.CNOT(q0, q1), cirq.measure(q0, key='m'), cirq.Z(q1).with_classical_controls('m')
    )
    root = ET.fromstring(circuit_to_svg(circuit))
    lines = [el.attrib for el in root.findall(f'{_SVG_NS}line')]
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
    x_cnot, x_meas, x_ctrl = texts['X'][0], texts['M'][0], texts['^'][0]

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

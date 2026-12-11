# pylint: disable=wrong-or-nonexistent-copyright-notice

from __future__ import annotations

import xml.etree.ElementTree as ET
from collections.abc import Mapping
from typing import Any

import matplotlib.font_manager
import numpy as np
import pytest
import sympy

import cirq
from cirq.contrib.svg import circuit_to_svg, svg as svg_module, SVGCircuit

_SVG_NS = '{http://www.w3.org/2000/svg}'
_TAG_CIRCLE = f'{_SVG_NS}circle'
_TAG_LINE = f'{_SVG_NS}line'
_TAG_PATH = f'{_SVG_NS}path'
_TAG_POLYGON = f'{_SVG_NS}polygon'
_TAG_RECT = f'{_SVG_NS}rect'
_TAG_TEXT = f'{_SVG_NS}text'


def _circuit_tdd_svg(circuit: cirq.Circuit, **kwargs: Any) -> str:
    return svg_module.tdd_to_svg(circuit.to_text_diagram_drawer(transpose=False), **kwargs)


def _line_segment(attrib: Mapping[str, str]) -> tuple[float, float, float, float]:
    x1, x2 = sorted((float(attrib['x1']), float(attrib['x2'])))
    y1, y2 = sorted((float(attrib['y1']), float(attrib['y2'])))
    return x1, y1, x2, y2


def _circled_plus_elements(
    root: ET.Element, *, stroke: str = 'black', fill: str = 'white'
) -> list[tuple[int, float, float, float, float]]:
    """Return `(index, cx, cy, r, stroke_width)` for each circled-plus target symbol."""
    children = list(root)
    found: list[tuple[int, float, float, float, float]] = []
    for i, el in enumerate(children[:-2]):
        if (
            el.tag != _TAG_CIRCLE
            or el.attrib.get('stroke') != stroke
            or el.attrib.get('fill') != fill
        ):
            continue
        cx, cy, r = (float(el.attrib[k]) for k in ('cx', 'cy', 'r'))
        sw_str = el.attrib['stroke-width']
        h_el, v_el = children[i + 1], children[i + 2]
        expected = (
            (round(cx - r, 2), cy, round(cx + r, 2), cy),
            (cx, round(cy - r, 2), cx, round(cy + r, 2)),
        )
        if (
            h_el.tag == _TAG_LINE
            and v_el.tag == _TAG_LINE
            and h_el.attrib.get('stroke') == stroke
            and v_el.attrib.get('stroke') == stroke
            and h_el.attrib.get('stroke-width') == sw_str
            and v_el.attrib.get('stroke-width') == sw_str
            and (_line_segment(h_el.attrib), _line_segment(v_el.attrib)) == expected
        ):
            found.append((i, cx, cy, r, float(sw_str)))
    return found


def _gate_box_elements(root: ET.Element) -> list[ET.Element]:
    return [el for el in root.findall(_TAG_RECT) if float(el.attrib.get('stroke-width', '0')) != 0]


def _gate_box_sizes(root: ET.Element) -> list[tuple[float, float]]:
    return [
        (float(el.attrib['width']), float(el.attrib['height'])) for el in _gate_box_elements(root)
    ]


def _boxed_labels(root: ET.Element) -> list[str]:
    children = list(root)
    return [
        nxt.text or ''
        for el, nxt in zip(children, children[1:])
        if el.tag == _TAG_RECT
        and float(el.attrib.get('stroke-width', '0')) != 0
        and nxt.tag == _TAG_TEXT
    ]


def _control_dots(root: ET.Element, *, fill: str = 'black') -> list[float]:
    return [
        float(el.attrib['r'])
        for el in root.findall(_TAG_CIRCLE)
        if 'stroke' not in el.attrib and el.attrib.get('fill') == fill
    ]


def _open_control_circles(
    root: ET.Element, *, stroke: str = 'black', fill: str = 'white'
) -> list[tuple[float, float]]:
    """Return `(r, stroke_width)` for stroked circles that are not circled-plus symbols."""
    cp_indices = {idx for idx, *_ in _circled_plus_elements(root, stroke=stroke, fill=fill)}
    return [
        (float(el.attrib['r']), float(el.attrib['stroke-width']))
        for idx, el in enumerate(root)
        if idx not in cp_indices
        and el.tag == _TAG_CIRCLE
        and el.attrib.get('stroke') == stroke
        and el.attrib.get('fill') == fill
    ]


def _text_elements(root: ET.Element) -> dict[str, ET.Element]:
    return {el.text.strip(): el for el in root.findall(_TAG_TEXT) if el.text}


def _polygon_points(el: ET.Element) -> list[tuple[float, float]]:
    return [(float(x), float(y)) for pt in el.attrib['points'].split() for x, y in (pt.split(','),)]


def _wire_lines(
    root: ET.Element,
    *,
    exclude_crosshairs: bool = False,
    stroke: str = 'black',
    fill: str = 'white',
) -> tuple[list[dict[str, str]], list[dict[str, str]]]:
    """Return axis-aligned `(horizontal, vertical)` line attribute dicts sorted by position."""
    skip: set[int] = set()
    if exclude_crosshairs:
        for idx, *_ in _circled_plus_elements(root, stroke=stroke, fill=fill):
            skip.update((idx + 1, idx + 2))
    horiz: list[dict[str, str]] = []
    vert: list[dict[str, str]] = []
    for idx, el in enumerate(root):
        if el.tag != _TAG_LINE or idx in skip:
            continue
        x1, y1, x2, y2 = _line_segment(el.attrib)
        if y1 == y2:
            horiz.append(el.attrib)
        else:
            assert x1 == x2
            vert.append(el.attrib)
    horiz.sort(key=lambda a: (float(a['y1']), min(float(a['x1']), float(a['x2']))))
    vert.sort(key=lambda a: (float(a['x1']), min(float(a['y1']), float(a['y2']))))
    return horiz, vert


def _assert_segment_outside_circle(
    seg: tuple[float, float, float, float], circle: tuple[float, float, float]
) -> None:
    x1, y1, x2, y2 = seg
    cx, cy, r = circle
    if y1 == y2 and abs(y1 - cy) < r:
        dx = (r * r - (y1 - cy) ** 2) ** 0.5
        assert x2 <= cx - dx + 1e-6 or x1 >= cx + dx - 1e-6
    if x1 == x2 and abs(x1 - cx) < r:
        dy = (r * r - (x1 - cx) ** 2) ** 0.5
        assert y2 <= cy - dy + 1e-6 or y1 >= cy + dy - 1e-6


def test_svg() -> None:
    a, b, c = cirq.LineQubit.range(3)
    circuit = cirq.Circuit(
        cirq.CNOT(a, b),
        cirq.CZ(b, c),
        cirq.SWAP(a, c),
        cirq.PhasedXPowGate(exponent=0.123, phase_exponent=0.456).on(c),
        cirq.Z(a),
        cirq.X(b),
        cirq.measure(a, b, c, key='z'),
        cirq.MatrixGate(np.eye(2)).on(a),
    )
    svg_text = circuit_to_svg(circuit)
    assert SVGCircuit(circuit)._repr_svg_() == svg_text
    root = ET.fromstring(svg_text)
    assert root.tag == f'{_SVG_NS}svg'
    texts = _text_elements(root)
    # Single-letter gate and '?' MatrixGate fallback render at 18px; multi-letter gates at 14px.
    assert texts['X'].attrib['font-size'] == '18px'
    assert texts['PhX(0.456)^0.123'].attrib['font-size'] == '14px'
    assert texts['?'].attrib['font-size'] == '18px'


def test_svg_noise() -> None:
    noise_model = cirq.ConstantQubitNoiseModel(cirq.DepolarizingChannel(p=1e-3))
    q = cirq.LineQubit(0)
    circuit = cirq.Circuit(cirq.X(q))
    circuit = cirq.Circuit(noise_model.noisy_moments(circuit.moments, [q]))
    root = ET.fromstring(circuit_to_svg(circuit))
    assert 'D(0.001)' in _boxed_labels(root)


def test_validation() -> None:
    with pytest.raises(ValueError, match="Can't draw SVG diagram for empty circuits"):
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
    assert ET.fromstring(svg_1).tag == f'{_SVG_NS}svg'
    assert circuit_to_svg(cirq.Circuit(cirq.Moment())) == '<svg></svg>'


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
def test_gate_with_less_greater_str(symbol: str, svg_symbol: str) -> None:
    class CustomGate(cirq.Gate):
        def _num_qubits_(self) -> int:
            return 1

        def _circuit_diagram_info_(self, _) -> cirq.CircuitDiagramInfo:
            return cirq.CircuitDiagramInfo(wire_symbols=[symbol])

    svg = circuit_to_svg(cirq.Circuit(CustomGate().on(cirq.LineQubit(0))))
    ET.fromstring(svg)
    assert svg_symbol in svg


def test_named_qubit_name_is_quoted() -> None:
    q = cirq.NamedQubit('<a, &b, >c, some name')
    svg = circuit_to_svg(cirq.Circuit(cirq.I(q)))
    ET.fromstring(svg)
    assert '&lt;a, &amp;b, &gt;c, some name' in svg


def test_crossing_columns() -> None:
    tdd = cirq.TextDiagramDrawer()
    tdd.write(2, 1, '')
    # Columns 1 and 6 are horizontal endpoints; 2 has an empty entry; 3 is a T-junction.
    tdd.vertical_line(1, 0, 2)
    tdd.vertical_line(2, 0, 2)
    tdd.vertical_line(3, 0, 1)
    tdd.vertical_line(3, 1, 2)
    # Mixed single and doubled verticals in one column keep doubled=True regardless of order.
    tdd.vertical_line(4, 0, 2, doubled=False)
    tdd.vertical_line(4, 0, 2, doubled=True)
    tdd.vertical_line(4, 0, 2, doubled=False)
    tdd.vertical_line(5, 0, 2)
    tdd.vertical_lines[-1] = tdd.vertical_lines[-1]._replace(y1=2, y2=0)
    tdd.vertical_line(6, 0, 2)
    assert svg_module._crossing_columns(tdd, 1, 1, 6) == {4: True, 5: False}
    assert svg_module._crossing_columns(tdd, 1, 6, 1) == {4: True, 5: False}


def test_svg_crossing_gap() -> None:
    def svg_lines(svg_text: str) -> tuple[dict[float, list[tuple[float, float]]], set[float]]:
        horiz, vert = _wire_lines(ET.fromstring(svg_text))
        h_lines: dict[float, list[tuple[float, float]]] = {}
        for a in horiz:
            h_lines.setdefault(float(a['y1']), []).append((float(a['x1']), float(a['x2'])))
        return h_lines, {float(a['x1']) for a in vert}

    q0, q1, q2, q3 = cirq.LineQubit.range(4)
    tdd = cirq.Circuit(
        cirq.Z(q3).controlled_by(q0, q2, control_values=[0, 1])
    ).to_text_diagram_drawer(transpose=False, qubit_order=[q0, q1, q2, q3])

    h_lines, v_xs = svg_lines(svg_module.tdd_to_svg(tdd))
    (vx,) = v_xs
    rows = sorted(h_lines)
    # Only non-interacting bystander wire q1 splits; q0, q2, and q3 stay unbroken.
    assert [len(h_lines[y]) for y in rows] == [1, 2, 1, 1]
    single_half = svg_module.VERTICAL_LINE_STROKE_WIDTH / 2 + svg_module.CROSSING_GAP
    assert (h_lines[rows[1]][0][1], h_lines[rows[1]][1][0]) == (vx - single_half, vx + single_half)

    # Transparent background combines occluder clipping with crossing gaps.
    h_clear, _ = svg_lines(svg_module.tdd_to_svg(tdd, background=None))
    assert (h_clear[rows[1]][0][1], h_clear[rows[1]][1][0]) == (vx - single_half, vx + single_half)
    assert h_clear[rows[1]][0][0] > h_lines[rows[1]][0][0]

    # crossing_gap=0 leaves wires unbroken, and crossing-free circuits stay byte-identical.
    h_zero, _ = svg_lines(svg_module.tdd_to_svg(tdd, crossing_gap=0))
    assert [len(h_zero[y]) for y in sorted(h_zero)] == [1, 1, 1, 1]
    tdd_adj = cirq.Circuit(cirq.CZ(q0, q1)).to_text_diagram_drawer(transpose=False)
    assert svg_module.tdd_to_svg(tdd_adj) == svg_module.tdd_to_svg(tdd_adj, crossing_gap=0)

    # Custom crossing_gap with multiple crossings (doubled + single) on a doubled horizontal wire.
    tdd_multi = cirq.TextDiagramDrawer()
    tdd_multi.write(0, 0, '0:')
    tdd_multi.horizontal_line(1.5, 0, 3, doubled=True)
    tdd_multi.vertical_line(1.0, 0, 2, doubled=True)
    tdd_multi.vertical_line(2, 0, 2)
    custom_gap = svg_module.CROSSING_GAP + 2.0
    h_multi, v_multi = svg_lines(svg_module.tdd_to_svg(tdd_multi, crossing_gap=custom_gap))
    v1, v2, vx_sng = sorted(v_multi)
    vx_dbl = (v1 + v2) / 2
    doubled_half = (
        svg_module.DOUBLED_LINE_OFFSET
        + svg_module.DOUBLED_VERTICAL_LINE_STROKE_WIDTH / 2
        + custom_gap
    )
    top_segs, bot_segs = h_multi.values()
    assert top_segs == bot_segs and len(top_segs) == 3
    assert (top_segs[0][1], top_segs[1][0]) == (vx_dbl - doubled_half, vx_dbl + doubled_half)
    custom_single_half = svg_module.VERTICAL_LINE_STROKE_WIDTH / 2 + custom_gap
    assert (top_segs[1][1], top_segs[2][0]) == (
        vx_sng - custom_single_half,
        vx_sng + custom_single_half,
    )

    for bad_gap in (-1, float('nan'), float('inf'), float('-inf')):
        with pytest.raises(ValueError, match='crossing_gap must be finite and non-negative'):
            svg_module.tdd_to_svg(tdd, crossing_gap=bad_gap)


def test_box_padding_sizing_and_baselines() -> None:
    a, b = cirq.LineQubit.range(2)
    circuit = cirq.Circuit(cirq.H(a), cirq.rx(0.5).on(a), cirq.CNOT(a, b), cirq.SWAP(a, b))
    root = ET.fromstring(circuit_to_svg(circuit))
    boxes = _gate_box_sizes(root)
    assert len(boxes) == 2
    assert all(h == 26.0 for _, h in boxes)
    ws = sorted(w for w, _ in boxes)
    assert ws[0] == 26.0
    assert _control_dots(root) == [5.0]
    [(_, _, _, cp_r, cp_sw)] = _circled_plus_elements(root)
    assert (cp_r, cp_sw) == (9.0, 2.0)
    texts = _text_elements(root)
    assert texts['H'].attrib['dominant-baseline'] == 'central'
    assert texts['×'].attrib['font-size'] == '20px'
    [(rx_label, rx_el)] = [(k, el) for k, el in texts.items() if k.startswith('Rx(')]
    assert rx_el.attrib['dominant-baseline'] == 'middle'
    rx_text_w, _ = svg_module._get_text_extents(rx_label, fontsize=14)
    assert ws[1] == pytest.approx(rx_text_w + 1 + 2 * svg_module._BOX_PADDING)
    assert ws[1] > ws[0]


def test_whitespace_label_box_padding() -> None:
    tdd = cirq.TextDiagramDrawer()
    tdd.write(0, 0, '0:')
    tdd.write(1, 0, ' ')
    tdd.horizontal_line(0, 0, 1)
    assert _gate_box_sizes(ET.fromstring(svg_module.tdd_to_svg(tdd))) == [(26.0, 26.0)]


@pytest.mark.parametrize(
    'ref_boxwidth,ref_boxheight,expected_box,expected_ctrl_r,expected_cp_r,expected_cp_sw',
    [
        pytest.param(None, 40, (40.0, 40.0), 5.0, 9.0, 2.0, id='height_only_40'),
        pytest.param(None, 48, (48.0, 48.0), 6.0, 10.8, 2.4, id='height_only_48'),
        pytest.param(30, None, (30.0, 26.0), 5.0, 6.75, 1.5, id='width_only_30'),
        pytest.param(80, 30, (80.0, 30.0), 3.75, 6.75, 1.5, id='wide_asymmetric'),
        pytest.param(30, 80, (30.0, 80.0), 10.0, 6.75, 1.5, id='tall_asymmetric'),
    ],
)
def test_tdd_to_svg_explicit_ref_box_overrides(
    ref_boxwidth: float | None,
    ref_boxheight: float | None,
    expected_box: tuple[float, float],
    expected_ctrl_r: float,
    expected_cp_r: float,
    expected_cp_sw: float,
) -> None:
    a, b = cirq.LineQubit.range(2)
    svg = _circuit_tdd_svg(
        cirq.Circuit(cirq.H(a), cirq.CNOT(a, b)),
        ref_boxwidth=ref_boxwidth,
        ref_boxheight=ref_boxheight,
    )
    root = ET.fromstring(svg)
    assert _gate_box_sizes(root) == [expected_box]
    assert _control_dots(root) == [expected_ctrl_r]
    [(_, _, _, cp_r, cp_sw)] = _circled_plus_elements(root)
    assert (cp_r, cp_sw) == (expected_cp_r, expected_cp_sw)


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
    boxes = _gate_box_sizes(ET.fromstring(svg_module.tdd_to_svg(tdd)))
    text_w, text_h = svg_module._get_text_extents(symbol, fontsize=fontsize)
    expected_h = text_h + 1 + 2 * svg_module._BOX_PADDING
    expected_w = max(expected_h, text_w + 1 + 2 * svg_module._BOX_PADDING)
    assert expected_h > 26.0
    assert [h for _, h in boxes] == [expected_h, expected_h]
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
    root = ET.fromstring(circuit_to_svg(circuit))
    assert len(_circled_plus_elements(root)) == expected_count
    boxed = _boxed_labels(root)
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
    root = ET.fromstring(circuit_to_svg(circuit))
    assert not _circled_plus_elements(root)
    assert any('X' in label for label in _boxed_labels(root))


def test_circled_plus_geometry_alignment_and_z_order() -> None:
    a, b, c = cirq.LineQubit.range(3)
    for circuit in (cirq.Circuit(cirq.CNOT(a, b)), cirq.Circuit(cirq.TOFFOLI(a, c, b))):
        root = ET.fromstring(circuit_to_svg(circuit))
        [(cp_idx, cx, cy, r, sw)] = _circled_plus_elements(root)
        _, vert = _wire_lines(root, exclude_crosshairs=True)
        [vline] = vert
        target_y = float(_text_elements(root)['1:'].attrib['y'])
        assert (cx, cy) == (round(float(vline['x1']), 2), round(target_y, 2))
        assert (r, sw) == (9.0, 2.0)
        wire_indices = [
            i
            for i, el in enumerate(root)
            if el.tag == _TAG_LINE and i not in (cp_idx + 1, cp_idx + 2)
        ]
        assert wire_indices and all(i < cp_idx for i in wire_indices)

    # With derived box dimensions, a wide sibling gate leaves the default circled-plus size intact.
    wide = cirq.Circuit(
        cirq.Moment(
            cirq.CNOT(a, b), cirq.PhasedXPowGate(exponent=0.123, phase_exponent=0.456).on(c)
        )
    )
    [(_, _, _, r, sw)] = _circled_plus_elements(ET.fromstring(circuit_to_svg(wide)))
    assert (r, sw) == (9.0, 2.0)


def test_tdd_to_svg_ignores_qubit_column_and_zero_length_vertical_lines() -> None:
    tdd = cirq.TextDiagramDrawer()
    tdd.write(0, 0, '@')
    tdd.write(0, 1, 'X')
    tdd.write(1, 0, 'X')
    tdd.horizontal_line(0, 0, 1)
    tdd.horizontal_line(1, 0, 1)
    tdd.vertical_line(0, 0, 1)
    tdd.vertical_line(1, 0, 0)

    root = ET.fromstring(svg_module.tdd_to_svg(tdd))
    assert not _circled_plus_elements(root)
    assert _boxed_labels(root) == ['X']


def test_svg_classical_controls_doubled_lines() -> None:
    q0, q1 = cirq.LineQubit.range(2)
    circuit = cirq.Circuit(
        cirq.CNOT(q0, q1), cirq.measure(q0, key='m'), cirq.Z(q1).with_classical_controls('m')
    )
    root = ET.fromstring(circuit_to_svg(circuit))
    assert _gate_box_sizes(root) == [(26.0, 26.0), (26.0, 26.0)]
    [(_, x_cnot, _, _, _)] = _circled_plus_elements(root)
    all_line_count = len(root.findall(_TAG_LINE))
    horiz, vert = _wire_lines(root, exclude_crosshairs=True)
    assert len(horiz) + len(vert) == all_line_count - 2

    texts = _text_elements(root)
    offset = svg_module.DOUBLED_LINE_OFFSET
    y0, y1, ym = (float(texts[k].attrib['y']) for k in ('0:', '1:', 'm:'))
    [meas_rect] = [
        el.attrib
        for el in _gate_box_elements(root)
        if float(el.attrib['y']) + float(el.attrib['height']) / 2 == y0
    ]
    x_meas = float(meas_rect['x']) + float(meas_rect['width']) / 2
    x_ctrl = float(texts['Z'].attrib['x'])

    # y1 is crossed non-interactively by measure(q0, key='m') and splits into two segments.
    assert [float(a['y1']) for a in horiz] == [y0, y1, y1, ym - offset, ym + offset]
    assert len({(float(a['x1']), float(a['x2'])) for a in (horiz[0], horiz[3], horiz[4])}) == 1
    assert (float(horiz[1]['x1']), float(horiz[2]['x2'])) == (
        float(horiz[0]['x1']),
        float(horiz[0]['x2']),
    )
    doubled_half = (
        offset + svg_module.DOUBLED_VERTICAL_LINE_STROKE_WIDTH / 2 + svg_module.CROSSING_GAP
    )
    assert float(horiz[1]['x2']) == x_meas - doubled_half
    assert float(horiz[2]['x1']) == x_meas + doubled_half
    assert float(horiz[4]['y1']) - float(horiz[3]['y1']) > float(horiz[3]['stroke-width'])
    assert all(float(a['stroke-width']) == 1 for a in horiz)

    assert [float(a['x1']) for a in vert] == [
        x_cnot,
        x_meas - offset,
        x_meas + offset,
        x_ctrl - offset,
        x_ctrl + offset,
    ]
    [arrow] = root.findall(_TAG_POLYGON)
    arrow_top_y = min(py for _, py in _polygon_points(arrow))
    assert y0 < arrow_top_y < ym
    assert [float(a['y1']) for a in vert] == [y0, y0, y0, y1, y1]
    assert [float(a['y2']) for a in vert] == [y1, arrow_top_y, arrow_top_y, ym, ym]
    assert [float(a['stroke-width']) for a in vert] == [3, 1, 1, 1, 1]


def test_tdd_to_svg_black_horizontal_lines() -> None:
    tdd = cirq.TextDiagramDrawer()
    tdd.write(0, 0, '0:')
    tdd.write(0, 1, '1:')
    tdd.horizontal_line(0, 1, 2, doubled=False)
    tdd.horizontal_line(1, 1, 2, doubled=True)

    root = ET.fromstring(svg_module.tdd_to_svg(tdd))
    texts = _text_elements(root)
    y0, y1 = float(texts['0:'].attrib['y']), float(texts['1:'].attrib['y'])
    lines, vert = _wire_lines(root)
    assert not vert
    offset = svg_module.DOUBLED_LINE_OFFSET
    assert [float(a['y1']) for a in lines] == [y0, y1 - offset, y1 + offset]
    assert all(a['stroke'] == 'black' and float(a['stroke-width']) == 1 for a in lines)
    assert len({(float(a['x1']), float(a['x2'])) for a in lines}) == 1


def test_svg_negative_control() -> None:
    a, b, c = cirq.LineQubit.range(3)
    root = ET.fromstring(
        circuit_to_svg(cirq.Circuit(cirq.X(c).controlled_by(a, b, control_values=[0, 1])))
    )
    assert _open_control_circles(root) == [(4.25, 1.5)]
    assert _control_dots(root) == [5.0]
    assert '(0)' not in _text_elements(root)

    # Negative controls are unboxed and keep a fixed radius alongside default-sized gate boxes.
    neg_z_root = ET.fromstring(
        circuit_to_svg(cirq.Circuit(cirq.Z(b).controlled_by(a, control_values=[0])))
    )
    assert _gate_box_sizes(neg_z_root) == [(26.0, 26.0)]
    assert _open_control_circles(neg_z_root) == [(4.25, 1.5)]
    assert len(neg_z_root.findall(_TAG_CIRCLE)) == 1


def test_svg_qudit_zero_control() -> None:
    q0 = cirq.LineQid(0, dimension=3)
    q1 = cirq.LineQubit(1)
    root = ET.fromstring(
        circuit_to_svg(cirq.Circuit(cirq.X(q1).controlled_by(q0, control_values=[0])))
    )
    assert len(root.findall(_TAG_CIRCLE)) == 1
    assert len(_circled_plus_elements(root)) == 1
    assert '(0)' in _boxed_labels(root)


def test_svg_white_background_and_padding() -> None:
    q0, q1 = cirq.LineQubit.range(2)
    root = ET.fromstring(circuit_to_svg(cirq.Circuit(cirq.H(q0))))
    bg = root[0]
    assert bg.tag == _TAG_RECT
    assert bg.attrib['fill'] == 'white'
    assert 'stroke' not in bg.attrib and 'stroke-width' not in bg.attrib

    vx, vy, vw, vh = (float(v) for v in root.attrib['viewBox'].split())
    assert (float(root.attrib['width']), float(root.attrib['height'])) == (vw, vh)
    assert [float(bg.attrib[k]) for k in ('x', 'y', 'width', 'height')] == [vx, vy, vw, vh]

    label = next(el for el in root.findall(_TAG_TEXT) if el.text == '0: ')
    label_w, _ = svg_module._get_text_extents('0: ')
    wire = root.find(_TAG_LINE)
    [box] = _gate_box_elements(root)
    assert wire is not None
    pad = svg_module._BOX_PADDING
    assert float(label.attrib['x']) - label_w / 2 - vx == pad
    assert (vx + vw) - float(wire.attrib['x2']) == pad
    assert float(box.attrib['y']) - 0.5 - vy == pad
    box_bottom = float(box.attrib['y']) + float(box.attrib['height']) + 0.5
    assert (vy + vh) - box_bottom == pad

    # Unboxed rows tighten the viewBox; keep qubit wire-hiding masks inside it.
    swap_root = ET.fromstring(circuit_to_svg(cirq.Circuit(cirq.SWAP(q0, q1))))
    sx, sy, sw, sh = (float(v) for v in swap_root.attrib['viewBox'].split())
    masks = swap_root.findall(f'{_TAG_RECT}[@stroke-width="0"]')
    assert masks
    for mask in masks:
        mx, my = float(mask.attrib['x']), float(mask.attrib['y'])
        mw, mh = float(mask.attrib['width']), float(mask.attrib['height'])
        assert sx <= mx and mx + mw <= sx + sw
        assert sy <= my and my + mh <= sy + sh


def _color_test_circuit() -> cirq.Circuit:
    q0, q1, q2 = cirq.LineQubit.range(3)
    return cirq.Circuit(
        cirq.H(q0),
        cirq.CNOT(q0, q1),
        cirq.X(q2).controlled_by(q0, control_values=[0]),
        cirq.SWAP(q1, q2),
        cirq.measure(q0, key='m'),
        cirq.measure(q2, key='z'),
        cirq.If('m', cirq.CNOT(q0, q1)),
        cirq.Z(q1).with_classical_controls('m'),
        cirq.X(q0).with_classical_controls(
            cirq.BitMaskKeyCondition('m', equal_target=True, target_value=0)
        ),
    )


def _assert_svg_colors(root: ET.Element, *, foreground: str, fill: str) -> None:
    rects = root.findall(_TAG_RECT)
    boxes = _gate_box_elements(root)
    if fill == 'none':
        assert boxes == rects and all(float(r.attrib['stroke-width']) == 1 for r in boxes)
    else:
        bg, *other_rects = rects
        assert bg is root[0] and bg.attrib['fill'] == fill
        masks = [r for r in other_rects if float(r.attrib['stroke-width']) == 0]
        assert masks and all(
            r.attrib['fill'] == fill and r.attrib['stroke'] == 'none' for r in masks
        )
    assert boxes and all(
        r.attrib['fill'] == fill and r.attrib['stroke'] == foreground for r in boxes
    )
    lines = root.findall(_TAG_LINE)
    assert lines and all(el.attrib['stroke'] == foreground for el in lines)
    texts = root.findall(_TAG_TEXT)
    assert texts and all(el.attrib['fill'] == foreground for el in texts)
    paths = root.findall(_TAG_PATH)
    assert paths and all(
        el.attrib['stroke'] == foreground and el.attrib['fill'] == 'none' for el in paths
    )
    circles = root.findall(_TAG_CIRCLE)
    stroked = [c for c in circles if 'stroke' in c.attrib]
    solid = [c for c in circles if 'stroke' not in c.attrib]
    assert stroked and all(
        c.attrib['stroke'] == foreground and c.attrib['fill'] == fill for c in stroked
    )
    assert solid and all(c.attrib['fill'] == foreground for c in solid)
    polygons = root.findall(_TAG_POLYGON)
    assert polygons and all(el.attrib['fill'] == foreground for el in polygons)


def test_svg_opaque_foreground_and_background_colors() -> None:
    colored = SVGCircuit(
        _color_test_circuit(), foreground='#e0e0e0', background='#1e1e1e'
    )._repr_svg_()
    _assert_svg_colors(ET.fromstring(colored), foreground='#e0e0e0', fill='#1e1e1e')


def test_svg_transparent_background_colors_and_clipping() -> None:
    circuit = _color_test_circuit()
    opaque_root = ET.fromstring(circuit_to_svg(circuit, foreground='white', background='#1e1e1e'))
    transparent = circuit_to_svg(circuit, foreground='white', background='transparent')
    assert transparent == circuit_to_svg(circuit, foreground='white', background=None)
    assert transparent == circuit_to_svg(circuit, foreground='white', background='none')
    root = ET.fromstring(transparent)
    assert root.attrib['viewBox'] == opaque_root.attrib['viewBox']
    _assert_svg_colors(root, foreground='white', fill='none')

    boxes = [
        (
            float(r.attrib['x']),
            float(r.attrib['y']),
            float(r.attrib['width']),
            float(r.attrib['height']),
        )
        for r in _gate_box_elements(root)
    ]
    circles = [
        (float(c.attrib['cx']), float(c.attrib['cy']), float(c.attrib['r']))
        for c in root.findall(_TAG_CIRCLE)
        if 'stroke' in c.attrib
    ]
    label_right_by_y = [
        (
            float(el.attrib['y']),
            float(el.attrib['x']) + svg_module._get_text_extents(el.text)[0] / 2,
        )
        for el in root.findall(_TAG_TEXT)
        if el.text and el.text.rstrip().endswith(':')
    ]
    assert len(label_right_by_y) == 4

    horiz, vert = _wire_lines(root, exclude_crosshairs=True, stroke='white', fill='none')
    assert horiz and vert
    wire_segments = [_line_segment(a) for a in (*horiz, *vert)]

    for seg in wire_segments:
        x1, y1, x2, y2 = seg
        if y1 == y2:
            for ly, edge in label_right_by_y:
                if abs(y1 - ly) <= svg_module.DOUBLED_LINE_OFFSET:
                    assert x1 > edge
        for bx, by, bw, bh in boxes:
            assert not (y1 == y2 and by < y1 < by + bh and x1 < bx + bw and x2 > bx)
            assert not (x1 == x2 and bx < x1 < bx + bw and y1 < by + bh and y2 > by)
        for circle in circles:
            _assert_segment_outside_circle(seg, circle)


def test_svg_transparent_wires_stop_at_box_edges() -> None:
    circuit = cirq.Circuit(cirq.H(cirq.LineQubit(0)))
    opaque, clear = (
        ET.fromstring(circuit_to_svg(circuit, background=bg)) for bg in ('white', None)
    )
    [wire] = opaque.findall(_TAG_LINE)
    mask = opaque.find(f'{_TAG_RECT}[@stroke-width="0"]')
    [box] = _gate_box_elements(clear)
    assert mask is not None
    mask_right = float(mask.attrib['x']) + float(mask.attrib['width'])
    left, right = float(box.attrib['x']), float(box.attrib['x']) + float(box.attrib['width'])
    segments = [(float(e.attrib['x1']), float(e.attrib['x2'])) for e in clear.findall(_TAG_LINE)]
    assert segments == [(mask_right, left), (right, float(wire.attrib['x2']))]


@pytest.mark.parametrize(
    'start,end,cuts,expected',
    [
        pytest.param(0, 10, [], [(0, 10)], id='no_cuts'),
        pytest.param(10, 0, [(2, 3)], [(0, 2), (3, 10)], id='reversed'),
        pytest.param(
            0,
            10,
            [(-5, -1), (6, 8), (2, 4), (7, 9), (11, 12)],
            [(0, 2), (4, 6), (9, 10)],
            id='unsorted_overlapping_outside',
        ),
        pytest.param(0, 10, [(-1, 11)], [], id='fully_hidden'),
        pytest.param(0, 10, [(0, 3), (7, 10)], [(3, 7)], id='flush_ends'),
        pytest.param(5, 5, [], [], id='zero_length'),
    ],
)
def test_subtract_intervals(
    start: float, end: float, cuts: list[tuple[float, float]], expected: list[tuple[float, float]]
) -> None:
    assert svg_module._subtract_intervals(start, end, cuts) == expected


def test_index_cuts() -> None:
    index = svg_module._index_cuts
    assert index([], horizontal=True, rects=[(0, 0, 10, 10)], circles=[(5, 5, 3)]) == {}
    assert index([3], horizontal=True, rects=[], circles=[(10, 0, 5)]) == {3: [(6.0, 14.0)]}
    assert index([10], horizontal=False, rects=[(5, 4, 15, 8)], circles=[]) == {10: [(4, 8)]}
    assert index([2, 6, 8, 10], horizontal=True, rects=[(4, 2, 12, 10)], circles=[]) == {
        2: [],
        6: [(4, 12)],
        8: [(4, 12)],
        10: [],
    }
    assert index([3, 5], horizontal=False, rects=[(5, 4, 15, 8)], circles=[(0, 10, 5)]) == {
        3: [(6.0, 14.0)],
        5: [],
    }


def test_svg_transparent_clips_cross_column_occluders() -> None:
    # Overlapping moments set horizontal_padding=0; narrow boxes let an open
    # control circle or neighboring box clip an adjacent column's vertical wire.
    q0, q1, q2, q3 = cirq.LineQubit.range(4)
    circuit = cirq.Circuit(
        cirq.Moment(cirq.X(q3).controlled_by(q1, control_values=[0]), cirq.CNOT(q0, q2))
    )
    root = ET.fromstring(_circuit_tdd_svg(circuit, ref_boxwidth=4, background=None))
    neg_ctrl = root.find(f'{_TAG_CIRCLE}[@stroke-width="1.5"]')
    assert neg_ctrl is not None
    cx, cy, r = (float(neg_ctrl.attrib[k]) for k in ('cx', 'cy', 'r'))
    _, vert = _wire_lines(root, exclude_crosshairs=True, stroke='black', fill='none')
    checked_adjacent = False
    for a in vert:
        seg = _line_segment(a)
        if seg[0] != cx and abs(seg[0] - cx) < r:
            checked_adjacent = True
        _assert_segment_outside_circle(seg, (cx, cy, r))
    assert checked_adjacent


@pytest.mark.parametrize(
    'kwargs,match',
    [
        pytest.param(
            {'foreground': ''}, r'foreground color must be a non-empty string\.', id='fg_empty'
        ),
        pytest.param(
            {'foreground': None}, r'foreground color must be a non-empty string\.', id='fg_none'
        ),
        pytest.param(
            {'background': '   '},
            r'background color must be None or a non-empty string\.',
            id='bg_whitespace',
        ),
        pytest.param(
            {'background': 123},
            r'background color must be None or a non-empty string\.',
            id='bg_non_str',
        ),
    ],
)
def test_svg_invalid_colors(kwargs: dict[str, Any], match: str) -> None:
    non_empty = cirq.Circuit(cirq.H(cirq.LineQubit(0)))
    with pytest.raises(ValueError, match=match):
        SVGCircuit(non_empty, **kwargs)
    for circuit in (non_empty, cirq.Circuit(cirq.Moment())):
        with pytest.raises(ValueError, match=match):
            circuit_to_svg(circuit, **kwargs)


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
    root = ET.fromstring(circuit_to_svg(circuit))
    paths = [el.attrib for el in root.findall(_TAG_PATH)]
    texts = _text_elements(root)

    assert len(paths) == 2
    assert all(
        p['fill'] == 'none' and p['stroke'] == 'black' and float(p['stroke-width']) == 1
        for p in paths
    )
    assert 'M' not in texts and "M('z')" not in texts
    assert set(_boxed_labels(root)) == {
        '!M',
        '?M',
        "M('')",
        "M('   ')",
        '?',
        'M(X)',
        'M[tag]',
        "M('a')(While=k')",
    }
    assert texts['z'].attrib['font-size'] == '8px'
    assert float(texts['z'].attrib['y']) > float(texts['1:'].attrib['y'])


def test_svg_measurement_box_sizing() -> None:
    q0 = cirq.LineQubit(0)
    tall_key_root = ET.fromstring(circuit_to_svg(cirq.Circuit(cirq.measure(q0, key='Åg'))))
    assert _gate_box_sizes(tall_key_root) == [(26.0, 26.0)]

    long_key = 'long_measurement_key'
    long_key_root = ET.fromstring(circuit_to_svg(cirq.Circuit(cirq.measure(q0, key=long_key))))
    [(w, h)] = _gate_box_sizes(long_key_root)
    key_w, _ = svg_module._get_text_extents(long_key, fontsize=8)
    assert h == 26.0
    assert w == pytest.approx(key_w + 1 + 2 * svg_module._BOX_PADDING)

    root = ET.fromstring(
        _circuit_tdd_svg(cirq.Circuit(cirq.measure(q0, key='z')), ref_boxwidth=40, ref_boxheight=40)
    )
    assert _text_elements(root)['z'].attrib['font-size'] == '12px'


def test_svg_font_family() -> None:
    q0, q1 = cirq.LineQubit.range(2)
    root = ET.fromstring(circuit_to_svg(cirq.Circuit(cirq.X(q0), cirq.SWAP(q0, q1))))
    texts = root.findall(_TAG_TEXT)
    expected = svg_module._font_family(svg_module.FONT)
    assert texts and all(el.attrib['font-family'] == expected for el in texts)
    assert ':' not in expected

    resolved = svg_module.FONT.get_name()
    dedup = matplotlib.font_manager.FontProperties(family=[resolved, 'sans-serif'])
    assert svg_module._font_family(dedup) == f'{resolved}, sans-serif'

    multi = matplotlib.font_manager.FontProperties(family=['Arial', 'sans-serif'])
    parts = svg_module._font_family(multi).split(', ')
    assert parts[0] == multi.get_name()
    assert 'Arial' in parts and parts[-1] == 'sans-serif'
    assert len(parts) == len(set(parts))

    empty = matplotlib.font_manager.FontProperties(family=[])
    assert svg_module._font_family(empty) == empty.get_name()

    quoted = matplotlib.font_manager.FontProperties(family=['"Bad" & <Font>', 'sans-serif'])
    assert '&quot;Bad&quot; &amp; &lt;Font&gt;' in svg_module._font_family(quoted)


def test_svg_classical_arrow_and_control_circles() -> None:
    q0 = cirq.LineQubit(0)
    a, b, c = sympy.symbols('a b c')
    circuit = cirq.Circuit(
        cirq.measure(q0, key='a'),
        cirq.X(q0).with_classical_controls(sympy.And(sympy.Eq(a, 0), sympy.Not(b), sympy.Eq(c, 1))),
        cirq.Z(q0).with_classical_controls(
            cirq.BitMaskKeyCondition('b', equal_target=True, target_value=0), 'c'
        ),
    )
    root = ET.fromstring(circuit_to_svg(circuit))
    boxes = _gate_box_sizes(root)
    assert len(boxes) == 3
    assert all(h == 26.0 for _, h in boxes)
    [arrow] = root.findall(_TAG_POLYGON)
    assert arrow.attrib['fill'] == 'black'
    assert _open_control_circles(root) == [(4.25, 1.5)] * 3
    assert _control_dots(root) == [5.0] * 2
    assert '^' not in _text_elements(root)

    # Arrowhead scales proportionally with resolved box size (26 px default vs explicit 40 px).
    scaled_root = ET.fromstring(_circuit_tdd_svg(circuit, ref_boxwidth=40, ref_boxheight=40))
    for rendered_root, expected_scale in ((root, 26.0 / 40.0), (scaled_root, 1.0)):
        [rendered_arrow] = rendered_root.findall(_TAG_POLYGON)
        pts = _polygon_points(rendered_arrow)
        xs, ys = [px for px, _ in pts], [py for _, py in pts]
        assert max(xs) - min(xs) == pytest.approx(14.0 * expected_scale)
        assert max(ys) - min(ys) == pytest.approx(12.0 * expected_scale)

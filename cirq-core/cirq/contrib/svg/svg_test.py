# pylint: disable=wrong-or-nonexistent-copyright-notice

from __future__ import annotations

import re
import xml.etree.ElementTree as ET
from collections.abc import Iterable
from typing import Any

import IPython.display
import numpy as np
import pytest
import sympy

import cirq
from cirq.contrib.svg import circuit_to_svg, svg as svg_module, SVGCircuit
from cirq.contrib.svg.svg import DOUBLED_LINE_OFFSET, tdd_to_svg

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
_SOLID_DOT_RE = re.compile(rf'<circle cx="{_NUM}" cy="{_NUM}" r="(?P<r>{_NUM})" fill="black" />')


def _crosshair_segments(
    circles: Iterable[tuple[float, float, float]],
) -> set[tuple[float, float, float, float]]:
    return {
        seg
        for cx, cy, r in circles
        for seg in (
            (round(cx - r, 2), cy, round(cx + r, 2), cy),
            (cx, round(cy - r, 2), cx, round(cy + r, 2)),
        )
    }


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
    crosshairs = _crosshair_segments([(cx, cy, r)])
    all_lines = [el.attrib for el in root.findall(f'{_SVG_NS}line')]
    lines = [
        a
        for a in all_lines
        if tuple(float(a[k]) for k in ('x1', 'y1', 'x2', 'y2')) not in crosshairs
    ]
    assert len(lines) == len(all_lines) - 2
    horiz = sorted((a for a in lines if a['y1'] == a['y2']), key=lambda a: float(a['y1']))
    vert = sorted((a for a in lines if a['x1'] == a['x2']), key=lambda a: float(a['x1']))
    texts = {
        el.text.strip(): (float(el.attrib['x']), float(el.attrib['y']))
        for el in root.findall(f'{_SVG_NS}text')
        if el.text
    }
    offset = DOUBLED_LINE_OFFSET
    y0, y1, ym = texts['0:'][1], texts['1:'][1], texts['m:'][1]

    assert len(horiz) + len(vert) == len(lines)
    assert [float(a['y1']) for a in horiz] == [y0, y1, ym - offset, ym + offset]
    assert len({(a['x1'], a['x2']) for a in horiz}) == 1
    assert float(horiz[3]['y1']) - float(horiz[2]['y1']) > float(horiz[2]['stroke-width'])
    assert all(a['stroke-width'] == '1' for a in horiz)

    rects = [
        el.attrib
        for el in root.findall(f'{_SVG_NS}rect')
        if el.attrib.get('stroke-width', '0') != '0'
    ]
    [meas_rect] = [r for r in rects if float(r['y']) + float(r['height']) / 2 == y0]
    x_meas = float(meas_rect['x']) + float(meas_rect['width']) / 2
    x_cnot, x_ctrl = cx, texts['^'][0]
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
    'start,end,at,horizontal,stroke,strokewidth,expected',
    [
        pytest.param(
            10.0,
            59.0,
            20.0,
            True,
            'black',
            1,
            [
                (10.0, 20.0 - DOUBLED_LINE_OFFSET, 59.0, 20.0 - DOUBLED_LINE_OFFSET),
                (10.0, 20.0 + DOUBLED_LINE_OFFSET, 59.0, 20.0 + DOUBLED_LINE_OFFSET),
            ],
            id='horiz',
        ),
        pytest.param(
            59.0,
            10.0,
            0.0,
            True,
            'black',
            1,
            [
                (10.0, -DOUBLED_LINE_OFFSET, 59.0, -DOUBLED_LINE_OFFSET),
                (10.0, DOUBLED_LINE_OFFSET, 59.0, DOUBLED_LINE_OFFSET),
            ],
            id='horiz_rev_origin',
        ),
        pytest.param(
            10.0,
            59.0,
            0.0,
            False,
            'red',
            2,
            [
                (-DOUBLED_LINE_OFFSET, 10.0, -DOUBLED_LINE_OFFSET, 59.0),
                (DOUBLED_LINE_OFFSET, 10.0, DOUBLED_LINE_OFFSET, 59.0),
            ],
            id='vert_origin',
        ),
    ],
)
def test_render_wire_doubled(
    start: float,
    end: float,
    at: float,
    horizontal: bool,
    stroke: str,
    strokewidth: float,
    expected: list[tuple[float, float, float, float]],
) -> None:
    svg = svg_module._render_wire(
        start, end, at, horizontal=horizontal, stroke=stroke, strokewidth=strokewidth, doubled=True
    )
    lines = [el.attrib for el in ET.fromstring(f'<svg>{svg}</svg>').findall('line')]
    assert len(lines) == 2
    assert all(a['stroke'] == stroke and a['stroke-width'] == str(strokewidth) for a in lines)
    assert all(a[k] != '-0.0' for a in lines for k in ('x1', 'x2', 'y1', 'y2'))
    actual = [(float(a['x1']), float(a['y1']), float(a['x2']), float(a['y2'])) for a in lines]
    assert actual == expected
    assert (
        svg_module._render_wire(5.0, 5.0, 7.0, horizontal=True, stroke='black', doubled=True) == ''
    )


def test_svg_negative_control() -> None:
    a, b, c = cirq.LineQubit.range(3)
    svg = circuit_to_svg(cirq.Circuit(cirq.X(c).controlled_by(a, b, control_values=[0, 1])))
    _ = IPython.display.SVG(svg)
    assert re.search(
        r'<circle[^>]*r="4\.25"[^>]*stroke="black" fill="white" stroke-width="1\.5" />', svg
    )
    assert re.search(r'<circle cx="[^"]+" cy="[^"]+" r="5\.0" fill="black" />', svg)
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


def test_svg_white_background_and_padding() -> None:
    q0, q1 = cirq.LineQubit.range(2)
    root = ET.fromstring(circuit_to_svg(cirq.Circuit(cirq.H(q0))))
    bg = root[0]
    assert bg.tag == f'{_SVG_NS}rect'
    assert bg.attrib['fill'] == 'white'
    assert 'stroke' not in bg.attrib and 'stroke-width' not in bg.attrib

    vx, vy, vw, vh = (float(v) for v in root.attrib['viewBox'].split())
    assert (float(root.attrib['width']), float(root.attrib['height'])) == (vw, vh)
    assert [float(bg.attrib[k]) for k in ('x', 'y', 'width', 'height')] == [vx, vy, vw, vh]

    label = next(el for el in root.findall(f'{_SVG_NS}text') if el.text == '0: ')
    label_w, _ = svg_module._get_text_extents('0: ')
    wire = root.find(f'{_SVG_NS}line')
    box = root.find(f'{_SVG_NS}rect[@stroke-width="1"]')
    assert wire is not None and box is not None
    pad = svg_module._BOX_PADDING
    assert float(label.attrib['x']) - label_w / 2 - vx == pytest.approx(pad)
    assert (vx + vw) - float(wire.attrib['x2']) == pytest.approx(pad)
    assert float(box.attrib['y']) - 0.5 - vy == pytest.approx(pad)
    box_bottom = float(box.attrib['y']) + float(box.attrib['height']) + 0.5
    assert (vy + vh) - box_bottom == pytest.approx(pad)

    # Unboxed rows tighten the viewBox; keep qubit wire-hiding masks inside it.
    swap_root = ET.fromstring(circuit_to_svg(cirq.Circuit(cirq.SWAP(q0, q1))))
    sx, sy, sw, sh = (float(v) for v in swap_root.attrib['viewBox'].split())
    masks = swap_root.findall(f'{_SVG_NS}rect[@stroke-width="0"]')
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
    )


def test_svg_opaque_foreground_and_background_colors() -> None:
    colored = SVGCircuit(
        _color_test_circuit(), foreground='#e0e0e0', background='#1e1e1e'
    )._repr_svg_()
    root = ET.fromstring(colored)
    bg, *other_rects = root.findall(f'{_SVG_NS}rect')
    assert bg is root[0] and bg.attrib['fill'] == '#1e1e1e'
    masks = [r for r in other_rects if r.attrib['stroke-width'] == '0']
    boxes = [r for r in other_rects if r.attrib['stroke-width'] != '0']
    assert masks and all(
        r.attrib['fill'] == '#1e1e1e' and r.attrib['stroke'] == 'none' for r in masks
    )
    assert boxes and all(
        r.attrib['fill'] == '#1e1e1e' and r.attrib['stroke'] == '#e0e0e0' for r in boxes
    )
    lines = root.findall(f'{_SVG_NS}line')
    assert lines and all(el.attrib['stroke'] == '#e0e0e0' for el in lines)
    texts = root.findall(f'{_SVG_NS}text')
    assert texts and all(el.attrib['fill'] == '#e0e0e0' for el in texts)
    paths = root.findall(f'{_SVG_NS}path')
    assert paths and all(
        el.attrib['stroke'] == '#e0e0e0' and el.attrib['fill'] == 'none' for el in paths
    )
    circles = root.findall(f'{_SVG_NS}circle')
    stroked_circles = [c for c in circles if 'stroke' in c.attrib]
    solid_circles = [c for c in circles if 'stroke' not in c.attrib]
    assert stroked_circles and all(
        c.attrib['stroke'] == '#e0e0e0' and c.attrib['fill'] == '#1e1e1e' for c in stroked_circles
    )
    assert solid_circles and all(c.attrib['fill'] == '#e0e0e0' for c in solid_circles)


def test_svg_transparent_background_colors_and_clipping() -> None:
    circuit = _color_test_circuit()
    opaque_root = ET.fromstring(circuit_to_svg(circuit, foreground='white', background='#1e1e1e'))
    transparent = circuit_to_svg(circuit, foreground='white', background='transparent')
    assert transparent == circuit_to_svg(circuit, foreground='white', background=None)
    assert transparent == circuit_to_svg(circuit, foreground='white', background='none')
    root = ET.fromstring(transparent)
    assert root.attrib['viewBox'] == opaque_root.attrib['viewBox']

    rects = root.findall(f'{_SVG_NS}rect')
    assert rects and all(
        r.attrib['stroke'] == 'white'
        and r.attrib['fill'] == 'none'
        and r.attrib['stroke-width'] == '1'
        for r in rects
    )
    texts = root.findall(f'{_SVG_NS}text')
    assert texts and all(el.attrib['fill'] == 'white' for el in texts)
    paths = root.findall(f'{_SVG_NS}path')
    assert paths and all(
        el.attrib['stroke'] == 'white' and el.attrib['fill'] == 'none' for el in paths
    )
    all_circles = root.findall(f'{_SVG_NS}circle')
    stroked_circles = [c for c in all_circles if 'stroke' in c.attrib]
    solid_circles = [c for c in all_circles if 'stroke' not in c.attrib]
    assert stroked_circles and all(
        c.attrib['stroke'] == 'white' and c.attrib['fill'] == 'none' for c in stroked_circles
    )
    assert solid_circles and all(c.attrib['fill'] == 'white' for c in solid_circles)

    boxes = [
        (
            float(r.attrib['x']),
            float(r.attrib['y']),
            float(r.attrib['width']),
            float(r.attrib['height']),
        )
        for r in rects
    ]
    circles = [
        (float(c.attrib['cx']), float(c.attrib['cy']), float(c.attrib['r']))
        for c in stroked_circles
    ]
    crosshairs = _crosshair_segments(circles)
    label_right_edges = [
        float(el.attrib['x']) + svg_module._get_text_extents(el.text)[0] / 2
        for el in texts
        if el.text and el.text.rstrip().endswith(':')
    ]
    assert len(label_right_edges) == 4

    all_lines = root.findall(f'{_SVG_NS}line')
    assert all_lines and all(el.attrib['stroke'] == 'white' for el in all_lines)
    wire_segments: list[tuple[float, float, float, float]] = []
    for line in all_lines:
        x1, x2 = sorted((float(line.attrib['x1']), float(line.attrib['x2'])))
        y1, y2 = sorted((float(line.attrib['y1']), float(line.attrib['y2'])))
        if (x1, y1, x2, y2) not in crosshairs:
            wire_segments.append((x1, y1, x2, y2))

    horiz_wires = [seg for seg in wire_segments if seg[1] == seg[3]]
    vert_wires = [seg for seg in wire_segments if seg[0] == seg[2]]
    assert horiz_wires and vert_wires
    assert len(horiz_wires) + len(vert_wires) == len(wire_segments)

    for x1, y1, x2, y2 in wire_segments:
        if y1 == y2:
            assert all(x1 > edge for edge in label_right_edges)
        for bx, by, bw, bh in boxes:
            assert not (y1 == y2 and by < y1 < by + bh and x1 < bx + bw and x2 > bx)
            assert not (x1 == x2 and bx < x1 < bx + bw and y1 < by + bh and y2 > by)
        for cx, cy, r in circles:
            if y1 == y2 and abs(y1 - cy) < r:
                dx = (r * r - (y1 - cy) ** 2) ** 0.5
                assert x2 <= cx - dx + 1e-6 or x1 >= cx + dx - 1e-6
            if x1 == x2 and abs(x1 - cx) < r:
                dy = (r * r - (x1 - cx) ** 2) ** 0.5
                assert y2 <= cy - dy + 1e-6 or y1 >= cy + dy - 1e-6


def test_svg_transparent_wires_stop_at_box_edges() -> None:
    circuit = cirq.Circuit(cirq.H(cirq.LineQubit(0)))
    opaque, clear = (
        ET.fromstring(circuit_to_svg(circuit, background=bg)) for bg in ('white', None)
    )
    [wire] = opaque.findall(f'{_SVG_NS}line')
    mask = opaque.find(f'{_SVG_NS}rect[@stroke-width="0"]')
    box = clear.find(f'{_SVG_NS}rect')
    assert mask is not None and box is not None
    mask_right = float(mask.attrib['x']) + float(mask.attrib['width'])
    left, right = float(box.attrib['x']), float(box.attrib['x']) + float(box.attrib['width'])
    segments = [
        (float(e.attrib['x1']), float(e.attrib['x2'])) for e in clear.findall(f'{_SVG_NS}line')
    ]
    assert segments == [
        pytest.approx((mask_right, left)),
        pytest.approx((right, float(wire.attrib['x2']))),
    ]


@pytest.mark.parametrize(
    'start,end,cuts,expected',
    [
        pytest.param(0, 10, [], [(0, 10)], id='no_cuts'),
        pytest.param(10, 0, [(2, 3)], [(0, 2), (3, 10)], id='reversed'),
        pytest.param(0, 10, [(6, 8), (2, 4)], [(0, 2), (4, 6), (8, 10)], id='unsorted'),
        pytest.param(0, 10, [(-5, -1), (11, 12)], [(0, 10)], id='outside'),
        pytest.param(0, 10, [(-1, 11)], [], id='fully_hidden'),
        pytest.param(0, 10, [(2, 5), (4, 7)], [(0, 2), (7, 10)], id='overlapping'),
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
    tdd = circuit.to_text_diagram_drawer(transpose=False)
    root = ET.fromstring(tdd_to_svg(tdd, ref_boxwidth=4, background=None))
    neg_ctrl = root.find(f'{_SVG_NS}circle[@stroke-width="1.5"]')
    assert neg_ctrl is not None
    cx, cy, r = (float(neg_ctrl.attrib[k]) for k in ('cx', 'cy', 'r'))
    for line in root.findall(f'{_SVG_NS}line'):
        x1, x2 = float(line.attrib['x1']), float(line.attrib['x2'])
        y1, y2 = sorted((float(line.attrib['y1']), float(line.attrib['y2'])))
        if x1 == x2 and abs(x1 - cx) < r:
            dy = (r * r - (x1 - cx) ** 2) ** 0.5
            assert y2 <= cy - dy + 1e-6 or y1 >= cy + dy - 1e-6


def test_svg_text_font_family() -> None:
    root = ET.fromstring(
        circuit_to_svg(cirq.Circuit(cirq.H(cirq.NamedQubit('ancilla_register_0'))))
    )
    texts = root.findall(f'{_SVG_NS}text')
    assert texts
    expected_family = ', '.join(
        dict.fromkeys((svg_module.FONT.get_name(), *svg_module.FONT.get_family()))
    )
    assert all(el.attrib['font-family'] == expected_family for el in texts)
    assert ':' not in expected_family


@pytest.mark.parametrize(
    'kwargs,match',
    [
        pytest.param(
            {'foreground': ''}, r'foreground color must be a non-empty string\.', id='fg_empty'
        ),
        pytest.param(
            {'foreground': '   '},
            r'foreground color must be a non-empty string\.',
            id='fg_whitespace',
        ),
        pytest.param(
            {'foreground': None}, r'foreground color must be a non-empty string\.', id='fg_none'
        ),
        pytest.param(
            {'background': ''},
            r'background color must be None or a non-empty string\.',
            id='bg_empty',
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
    for circuit in (cirq.Circuit(cirq.H(cirq.LineQubit(0))), cirq.Circuit(cirq.Moment())):
        with pytest.raises(ValueError, match=match):
            circuit_to_svg(circuit, **kwargs)
        with pytest.raises(ValueError, match=match):
            SVGCircuit(circuit, **kwargs)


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

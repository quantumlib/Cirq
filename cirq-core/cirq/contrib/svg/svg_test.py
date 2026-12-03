# pylint: disable=wrong-or-nonexistent-copyright-notice

from __future__ import annotations

import re
import xml.etree.ElementTree as ET

import IPython.display
import numpy as np
import pytest

import cirq
from cirq.contrib.svg import circuit_to_svg, SVGCircuit
from cirq.contrib.svg.svg import _line, DOUBLED_LINE_OFFSET, tdd_to_svg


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


_SVG_NS = '{http://www.w3.org/2000/svg}'


def test_svg_classical_controls_doubled_lines() -> None:
    q0, q1 = cirq.LineQubit.range(2)
    circuit = cirq.Circuit(
        cirq.CNOT(q0, q1), cirq.measure(q0, key='m'), cirq.Z(q1).with_classical_controls('m')
    )
    root = ET.fromstring(circuit_to_svg(circuit))
    lines = [el.attrib for el in root.findall(f'{_SVG_NS}line')]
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

    x_cnot, x_meas, x_ctrl = texts['X'][0], texts['M'][0], texts['^'][0]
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


def test_svg_qudit_zero_control() -> None:
    q0 = cirq.LineQid(0, dimension=3)
    q1 = cirq.LineQubit(1)
    svg = circuit_to_svg(cirq.Circuit(cirq.X(q1).controlled_by(q0, control_values=[0])))
    _ = IPython.display.SVG(svg)
    assert '<circle' not in svg
    assert '>(0)</text>' in svg

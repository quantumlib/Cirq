# pylint: disable=wrong-or-nonexistent-copyright-notice

from __future__ import annotations

import re
import xml.etree.ElementTree as ET

import IPython.display
import numpy as np
import pytest
import sympy

import cirq
from cirq.contrib.svg import circuit_to_svg, svg as svg_module, SVGCircuit

_SVG_NS = '{http://www.w3.org/2000/svg}'


def _circled_pluses(root: ET.Element) -> list[tuple[int, float, float, float, float]]:
    """Return `(index, cx, cy, r, stroke_width)` for each valid circled-plus in `root`."""
    children = list(root)
    found: list[tuple[int, float, float, float, float]] = []
    for i, el in enumerate(children):
        if (
            el.tag == f'{_SVG_NS}circle'
            and el.attrib.get('fill') == 'white'
            and i + 2 < len(children)
            and children[i + 1].tag == f'{_SVG_NS}line'
            and children[i + 2].tag == f'{_SVG_NS}line'
        ):
            cx, cy, r = float(el.attrib['cx']), float(el.attrib['cy']), float(el.attrib['r'])
            sw = float(el.attrib['stroke-width'])
            h_el, v_el = sorted(
                children[i + 1 : i + 3],
                key=lambda ln: abs(float(ln.attrib['y1']) - float(ln.attrib['y2'])),
            )
            h, v = h_el.attrib, v_el.attrib
            assert r > 0 and sw > 0
            assert [float(h['stroke-width']), float(v['stroke-width'])] == pytest.approx([sw, sw])
            assert [float(h[k]) for k in ('x1', 'x2', 'y1', 'y2')] == pytest.approx(
                [cx - r, cx + r, cy, cy], abs=0.02
            )
            assert [float(v[k]) for k in ('x1', 'x2', 'y1', 'y2')] == pytest.approx(
                [cx, cx, cy - r, cy + r], abs=0.02
            )
            found.append((i, cx, cy, r, sw))
    return found


def _boxed_labels(root: ET.Element) -> list[str]:
    children = list(root)
    return [
        curr.text or ''
        for prev, curr in zip(children, children[1:])
        if prev.tag == f'{_SVG_NS}rect'
        and float(prev.attrib.get('stroke-width', '0')) > 0
        and curr.tag == f'{_SVG_NS}text'
    ]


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


def _controlled_x_circuits() -> list[tuple[str, cirq.Circuit]]:
    a, b, c = cirq.LineQubit.range(3)
    qd0, qd1 = cirq.LineQid(0, dimension=3), cirq.LineQid(1, dimension=2)
    cond = cirq.SympyCondition(sympy.Eq(sympy.Symbol('m') + 1, 2))
    sop = [(0, 1), (1, 0)]
    return [
        ('cnot', cirq.Circuit(cirq.CNOT(a, b))),
        ('cnot_reversed', cirq.Circuit(cirq.CNOT(b, a))),
        ('toffoli_middle', cirq.Circuit(cirq.TOFFOLI(a, c, b))),
        ('zero_control', cirq.Circuit(cirq.X.controlled(control_values=[0]).on(a, b))),
        (
            'multi_value_qudit',
            cirq.Circuit(
                cirq.X.controlled(control_values=[[0, 1]], control_qid_shape=(3,)).on(qd0, qd1)
            ),
        ),
        (
            'sop_unnamed',
            cirq.Circuit(cirq.X.controlled(control_values=cirq.SumOfProducts(sop)).on(a, b, c)),
        ),
        (
            'sop_one_char_name',
            cirq.Circuit(
                cirq.X.controlled(control_values=cirq.SumOfProducts(sop, name='a')).on(a, b, c)
            ),
        ),
        (
            'sop_nested_parens',
            cirq.Circuit(
                cirq.X.controlled(control_values=cirq.SumOfProducts(sop, name='f(x)')).on(a, b, c)
            ),
        ),
        ('neg_z_x', cirq.Circuit(cirq.PauliInteractionGate(cirq.Z, True, cirq.X, False).on(a, b))),
        ('virtual_tag', cirq.Circuit(cirq.CNOT(a, b).with_tags(cirq.VirtualTag()))),
        ('nested_tag', cirq.Circuit(cirq.CNOT(a, b).with_tags('a[b]'))),
        ('stacked_while', cirq.Circuit(cirq.While('m', cirq.CNOT(a, b).with_tags('t')))),
        ('if_sympy', cirq.Circuit(cirq.If(cond, cirq.CNOT(a, b).with_tags('t')))),
        (
            'stacked_conditions',
            cirq.Circuit(
                cirq.X.controlled(control_values=[0])
                .on(a, b)
                .with_classical_controls(cond)
                .with_tags('t')
            ),
        ),
        (
            'measured_classical',
            cirq.Circuit(cirq.measure(c, key='m'), cirq.If('m', cirq.CNOT(a, b))),
        ),
    ]


@pytest.mark.parametrize(
    'circuit', [pytest.param(c, id=name) for name, c in _controlled_x_circuits()]
)
def test_controlled_x_renders_circled_plus(circuit: cirq.Circuit) -> None:
    root = ET.fromstring(circuit_to_svg(circuit))
    assert len(_circled_pluses(root)) == 1
    boxed = _boxed_labels(root)
    assert 'X' not in boxed
    assert '@' not in boxed


def _ineligible_x_circuits() -> list[tuple[str, cirq.Circuit]]:
    a, b, c = cirq.LineQubit.range(3)
    return [
        ('standalone_x', cirq.Circuit(cirq.X(a))),
        ('cnot_pow_half', cirq.Circuit((cirq.CNOT**0.5).on(a, b))),
        ('ccx_pow_neg1', cirq.Circuit((cirq.CCX**-1).on(a, b, c))),
        (
            'reversed_pauli_pow_half',
            cirq.Circuit((cirq.PauliInteractionGate(cirq.Z, False, cirq.X, False) ** 0.5).on(b, a)),
        ),
        (
            'reversed_sop_pow_half',
            cirq.Circuit(
                cirq.ControlledGate(
                    cirq.X**0.5, control_values=cirq.SumOfProducts([(0, 1), (1, 0)])
                ).on(b, c, a)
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
        # Conservative fallback: unbalanced brackets inside a tag are not peeled.
        ('unbalanced_tag', cirq.Circuit(cirq.CNOT(a, b).with_tags('a]b'))),
        ('tagged_target', cirq.Circuit(cirq.ControlledOperation([a], cirq.X(b).with_tags('t')))),
        ('multiline_control_tag', cirq.Circuit(cirq.CNOT(a, b).with_tags('a\nb'))),
    ]


@pytest.mark.parametrize(
    'circuit', [pytest.param(c, id=name) for name, c in _ineligible_x_circuits()]
)
def test_non_controlled_or_ineligible_x_stays_boxed(circuit: cirq.Circuit) -> None:
    root = ET.fromstring(circuit_to_svg(circuit))
    assert _circled_pluses(root) == []
    assert any('X' in label for label in _boxed_labels(root))


def test_circled_plus_geometry_alignment_and_z_order() -> None:
    a, b, c = cirq.LineQubit.range(3)
    for circuit in (
        cirq.Circuit(cirq.CNOT(a, b)),
        cirq.Circuit(cirq.CNOT(b, a)),
        cirq.Circuit(cirq.TOFFOLI(a, c, b)),
    ):
        root = ET.fromstring(circuit_to_svg(circuit))
        [(cp_idx, cx, cy, r, sw)] = _circled_pluses(root)
        assert (r, sw) == pytest.approx((9.0, 2.0))

        wires = [
            (i, float(el.attrib['y1']))
            for i, el in enumerate(root)
            if el.tag == f'{_SVG_NS}line'
            and el.attrib.get('stroke-width') == '1'
            and el.attrib.get('y1') == el.attrib.get('y2')
        ]
        conns = [
            (i, float(el.attrib['x1']))
            for i, el in enumerate(root)
            if el.tag == f'{_SVG_NS}line'
            and el.attrib.get('stroke-width') == '1.5'
            and el.attrib.get('x1') == el.attrib.get('x2')
        ]
        assert cp_idx > max(i for i, _ in wires + conns)
        assert any(cx == pytest.approx(x, abs=0.02) for _, x in conns)
        assert any(cy == pytest.approx(y, abs=0.02) for _, y in wires)

    # Wide moment column keeps symbol circular; asymmetric box scales by min(w, h).
    wide = cirq.Circuit(
        cirq.Moment(
            cirq.CNOT(a, b), cirq.PhasedXPowGate(exponent=0.123, phase_exponent=0.456).on(c)
        )
    )
    [(_, _, _, wide_r, wide_sw)] = _circled_pluses(ET.fromstring(circuit_to_svg(wide)))
    assert (wide_r, wide_sw) == pytest.approx((9.0, 2.0))

    tdd = cirq.Circuit(cirq.CNOT(a, b)).to_text_diagram_drawer(transpose=False)
    [(_, _, _, r_wide, sw_wide)] = _circled_pluses(
        ET.fromstring(svg_module.tdd_to_svg(tdd, ref_boxwidth=80, ref_boxheight=30))
    )
    [(_, _, _, r_tall, sw_tall)] = _circled_pluses(
        ET.fromstring(svg_module.tdd_to_svg(tdd, ref_boxwidth=30, ref_boxheight=80))
    )
    assert (r_wide, sw_wide) == pytest.approx((r_tall, sw_tall))
    assert r_wide < 9.0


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
    assert _circled_pluses(root) == []
    assert _boxed_labels(root) == ['X']

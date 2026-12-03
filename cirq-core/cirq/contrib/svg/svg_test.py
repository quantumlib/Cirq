# pylint: disable=wrong-or-nonexistent-copyright-notice

from __future__ import annotations

import re
import xml.etree.ElementTree as ET
from typing import Any

import IPython.display
import numpy as np
import pytest
import sympy

import cirq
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


class _SymbolGate(cirq.Gate):
    def __init__(self, symbol: str) -> None:
        self._symbol = symbol

    def _num_qubits_(self) -> int:
        return 1

    def _circuit_diagram_info_(self, _) -> cirq.CircuitDiagramInfo:
        return cirq.CircuitDiagramInfo(wire_symbols=[self._symbol])


def _parse_svg(svg_text: str) -> ET.Element:
    _ = IPython.display.SVG(svg_text)
    return ET.fromstring(svg_text)


def _rect_text_pairs(root: ET.Element, *, stroked: bool) -> list[tuple[ET.Element, ET.Element]]:
    """Return `(rect, text)` pairs for stroked gate boxes or unstroked qubit labels."""
    children = list(root)
    pairs: list[tuple[ET.Element, ET.Element]] = []
    for i, elem in enumerate(children):
        if elem.tag != f'{_SVG_NS}rect':
            continue
        if (float(elem.attrib['stroke-width']) > 0) != stroked:
            continue
        assert i + 1 < len(children)
        next_elem = children[i + 1]
        assert next_elem.tag == f'{_SVG_NS}text'
        pairs.append((elem, next_elem))
    return pairs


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


def test_box_dimensions_increase_monotonically_with_box_padding() -> None:
    q = cirq.LineQubit(0)
    circuit = cirq.Circuit(cirq.H(q), cirq.rx(0.5).on(q))
    prev_dims: list[tuple[float, float]] | None = None
    for pad in (0, 1, 5, 10, 20):
        root = _parse_svg(circuit_to_svg(circuit, box_padding=pad))
        dims = [
            (float(rect.attrib['width']), float(rect.attrib['height']))
            for rect, _ in _rect_text_pairs(root, stroked=True)
        ]
        assert len(dims) == 2
        if prev_dims is not None:
            for (prev_w, prev_h), (cur_w, cur_h) in zip(prev_dims, dims):
                assert cur_w > prev_w
                assert cur_h > prev_h
        prev_dims = dims


def test_dominant_baseline_by_label_kind() -> None:
    a, b = cirq.LineQubit.range(2)
    circuit = cirq.Circuit(cirq.H(a), cirq.rx(0.5).on(b), cirq.SWAP(a, b))
    root = _parse_svg(circuit_to_svg(circuit))

    for _, text in _rect_text_pairs(root, stroked=False):
        assert text.attrib['dominant-baseline'] == 'middle'

    boxed_by_label = {text.text: text for _, text in _rect_text_pairs(root, stroked=True)}
    assert boxed_by_label['H'].attrib['font-size'] == '18px'
    assert boxed_by_label['H'].attrib['dominant-baseline'] == 'central'
    rx_texts = [t for label, t in boxed_by_label.items() if label and label.startswith('Rx(')]
    assert len(rx_texts) == 1
    assert rx_texts[0].attrib['font-size'] == '14px'
    assert rx_texts[0].attrib['dominant-baseline'] == 'middle'

    swap_texts = [elem for elem in root.findall(f'{_SVG_NS}text') if elem.text == '×']
    assert len(swap_texts) == 2
    for swap_text in swap_texts:
        assert swap_text.attrib['font-size'] == '20px'
        assert swap_text.attrib['dominant-baseline'] == 'middle'


@pytest.mark.parametrize('box_padding', [0, 1, 5])
def test_wide_labels_and_non_clipping_invariant(box_padding: float) -> None:
    a, b = cirq.LineQubit.range(2)
    circuit = cirq.Circuit(
        cirq.H(a),
        cirq.X(b),
        cirq.measure(a),
        cirq.measure(b, key='z'),
        cirq.rx(0.5).on(a),
        cirq.ry(0.5).on(b),
        cirq.ISWAP(a, b),
        cirq.PhasedXPowGate(exponent=0.123, phase_exponent=0.456).on(a),
        cirq.MatrixGate(np.eye(2)).on(b),
    )
    root = _parse_svg(circuit_to_svg(circuit, box_padding=box_padding))
    pairs = _rect_text_pairs(root, stroked=True)
    assert len(pairs) == 10

    for rect, text in pairs:
        label = text.text or ''
        fontsize = int(text.attrib['font-size'].removesuffix('px'))
        ink_w, ink_h = svg_module._get_text_extents(label, fontsize=fontsize)
        stroke_w = float(rect.attrib['stroke-width'])
        assert stroke_w == pytest.approx(1.0)
        box_w = float(rect.attrib['width'])
        box_h = float(rect.attrib['height'])
        assert box_h >= ink_h + stroke_w + 2 * box_padding - 1e-9
        assert box_w >= ink_w + stroke_w + 2 * box_padding - 1e-9


def test_tall_unicode_symbol_expands_box_height_at_zero_padding() -> None:
    q = cirq.LineQubit(0)
    circuit = cirq.Circuit(_SymbolGate('∫').on(q))
    ink_w, ink_h = svg_module._get_text_extents('∫', fontsize=18)
    assert ink_h > svg_module._MIN_BOX_CONTENT_HEIGHT

    root = _parse_svg(circuit_to_svg(circuit, box_padding=0))
    pairs = _rect_text_pairs(root, stroked=True)
    assert len(pairs) == 1
    rect, _ = pairs[0]
    box_w = float(rect.attrib['width'])
    box_h = float(rect.attrib['height'])
    assert box_h >= ink_h + 1 - 1e-9
    assert box_w >= ink_w + 1 - 1e-9
    assert box_w == pytest.approx(box_h)


def test_multi_qubit_column_alignment() -> None:
    a, b, c = cirq.LineQubit.range(3)

    meas_root = _parse_svg(circuit_to_svg(cirq.Circuit(cirq.measure(a, b, c, key='z'))))
    meas_rects = [rect for rect, _ in _rect_text_pairs(meas_root, stroked=True)]
    assert len(meas_rects) == 3
    meas_xs = {float(r.attrib['x']) for r in meas_rects}
    meas_ws = {float(r.attrib['width']) for r in meas_rects}
    assert len(meas_xs) == 1
    assert len(meas_ws) == 1

    iswap_root = _parse_svg(circuit_to_svg(cirq.Circuit(cirq.ISWAP(a, b))))
    iswap_rects = [rect for rect, _ in _rect_text_pairs(iswap_root, stroked=True)]
    assert len(iswap_rects) == 2
    assert float(iswap_rects[0].attrib['x']) == pytest.approx(float(iswap_rects[1].attrib['x']))
    assert float(iswap_rects[0].attrib['width']) == pytest.approx(
        float(iswap_rects[1].attrib['width'])
    )


def test_control_dot_circled_plus_and_swap_cross_unaffected_by_box_padding() -> None:
    a, b = cirq.LineQubit.range(2)
    circuit = cirq.Circuit(cirq.CNOT(a, b), cirq.SWAP(a, b))
    for pad in (0, 5, 14):
        root = _parse_svg(circuit_to_svg(circuit, box_padding=pad))
        circles = root.findall(f'{_SVG_NS}circle')
        control_dots = [c for c in circles if c.attrib.get('fill') != 'white']
        circled_pluses = [c for c in circles if c.attrib.get('fill') == 'white']
        assert len(control_dots) == 1
        assert float(control_dots[0].attrib['r']) == pytest.approx(5.0)
        assert len(circled_pluses) == 1
        assert float(circled_pluses[0].attrib['r']) == pytest.approx(9.0)
        assert float(circled_pluses[0].attrib['stroke-width']) == pytest.approx(2.0)
        swap_texts = [e for e in root.findall(f'{_SVG_NS}text') if e.text == '×']
        assert len(swap_texts) == 2
        for swap_text in swap_texts:
            assert swap_text.attrib['font-size'] == '20px'
            assert swap_text.attrib['dominant-baseline'] == 'middle'


def test_overlapping_moment_maintains_clearance_at_zero_padding() -> None:
    a, b, c, d = cirq.LineQubit.range(4)
    circuit = cirq.Circuit(cirq.Moment(cirq.H(c).controlled_by(a), cirq.CZ(b, d)))
    tdd = circuit.to_text_diagram_drawer(transpose=False)
    assert 0 in tdd.horizontal_padding.values()

    root = _parse_svg(circuit_to_svg(circuit, box_padding=0))
    pairs = _rect_text_pairs(root, stroked=True)
    assert len(pairs) == 1
    h_rect, h_text = pairs[0]
    assert h_text.text == 'H'
    h_center = float(h_rect.attrib['x']) + float(h_rect.attrib['width']) / 2
    h_right = float(h_rect.attrib['x']) + float(h_rect.attrib['width'])

    # Find the CZ vertical connector (the column holding the two CZ control dots).
    cz_circle_xs = {
        float(c.attrib['cx'])
        for c in root.findall(f'{_SVG_NS}circle')
        if not np.isclose(float(c.attrib['cx']), h_center)
    }
    assert len(cz_circle_xs) == 1
    x_cz = next(iter(cz_circle_xs))
    cz_vlines = [
        line
        for line in root.findall(f'{_SVG_NS}line')
        if np.isclose(float(line.attrib['x1']), x_cz) and np.isclose(float(line.attrib['x2']), x_cz)
    ]
    assert len(cz_vlines) == 1
    assert x_cz - h_right > 0

    # Overlapping CNOT + CZ also preserves clearance around the unboxed circled-plus symbol.
    cnot_root = _parse_svg(
        circuit_to_svg(cirq.Circuit(cirq.Moment(cirq.CNOT(a, c), cirq.CZ(b, d))), box_padding=0)
    )
    cp_circle = cnot_root.find(f'{_SVG_NS}circle[@fill="white"]')
    assert cp_circle is not None
    cp_right = (
        float(cp_circle.attrib['cx'])
        + float(cp_circle.attrib['r'])
        + float(cp_circle.attrib['stroke-width']) / 2
    )
    cnot_cz_xs = {
        float(elem.attrib['cx'])
        for elem in cnot_root.findall(f'{_SVG_NS}circle')
        if not np.isclose(float(elem.attrib['cx']), float(cp_circle.attrib['cx']), atol=1e-2)
    }
    assert len(cnot_cz_xs) == 1
    assert next(iter(cnot_cz_xs)) - cp_right > 0


@pytest.mark.parametrize(
    'bad',
    [
        -1,
        -0.001,
        float('nan'),
        float('inf'),
        float('-inf'),
        10**400,
        1e308,
        True,
        False,
        np.bool_(True),
        None,
        '5',
    ],
)
def test_invalid_box_padding_raises_value_error(bad: Any) -> None:
    q = cirq.LineQubit(0)
    circuit = cirq.Circuit(cirq.H(q))
    empty_moment_circuit = cirq.Circuit(cirq.Moment())
    tdd = circuit.to_text_diagram_drawer(transpose=False)

    with pytest.raises(ValueError, match='box_padding'):
        circuit_to_svg(circuit, box_padding=bad)
    with pytest.raises(ValueError, match='box_padding'):
        circuit_to_svg(empty_moment_circuit, box_padding=bad)
    with pytest.raises(ValueError, match='box_padding'):
        SVGCircuit(circuit, box_padding=bad)
    with pytest.raises(ValueError, match='box_padding'):
        svg_module.tdd_to_svg(tdd, box_padding=bad)


@pytest.mark.parametrize(
    'empty_like_symbol,expect_box',
    [(' ', True), ('  ', True), ('[<virtual>]', False), ('[cirq.VirtualTag()]', False)],
)
def test_whitespace_or_virtual_only_label_does_not_crash(
    empty_like_symbol: str, expect_box: bool
) -> None:
    assert svg_module._get_text_extents(empty_like_symbol) == (0.0, 0.0)
    q = cirq.LineQubit(0)
    root = _parse_svg(circuit_to_svg(cirq.Circuit(_SymbolGate(empty_like_symbol).on(q))))
    pairs = _rect_text_pairs(root, stroked=True)
    if expect_box:
        assert len(pairs) == 1
        rect, _ = pairs[0]
        assert float(rect.attrib['width']) == pytest.approx(26.0)
        assert float(rect.attrib['height']) == pytest.approx(26.0)
    else:
        assert pairs == []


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

    tdd = cirq.Circuit(cirq.CNOT(a, b)).to_text_diagram_drawer(transpose=False)
    [m_wide] = _CIRCLED_PLUS_RE.finditer(
        svg_module.tdd_to_svg(tdd, ref_boxwidth=80, ref_boxheight=30)
    )
    [m_tall] = _CIRCLED_PLUS_RE.finditer(
        svg_module.tdd_to_svg(tdd, ref_boxwidth=30, ref_boxheight=80)
    )
    [m_width_only] = _CIRCLED_PLUS_RE.finditer(svg_module.tdd_to_svg(tdd, ref_boxwidth=30))
    assert (m_wide.group('r'), m_wide.group('sw')) == ('6.75', '1.5')
    assert (m_tall.group('r'), m_tall.group('sw')) == ('6.75', '1.5')
    assert (m_width_only.group('r'), m_width_only.group('sw')) == ('6.75', '1.5')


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

    x_cnot, x_meas, x_ctrl = cx, texts['M'][0], texts['^'][0]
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

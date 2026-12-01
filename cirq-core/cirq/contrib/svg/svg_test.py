# pylint: disable=wrong-or-nonexistent-copyright-notice

from __future__ import annotations

import fractions
import math
import re
import xml.etree.ElementTree as ET
from typing import Any

import IPython.display
import numpy as np
import pytest

import cirq
from cirq.contrib.svg import circuit_to_svg, svg as svg_module, SVGCircuit

_SVG_NS = '{http://www.w3.org/2000/svg}'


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


def test_control_dot_radius_and_swap_cross_unaffected_by_box_padding() -> None:
    a, b = cirq.LineQubit.range(2)
    circuit = cirq.Circuit(cirq.CNOT(a, b), cirq.SWAP(a, b))
    for pad in (0, 5, 14):
        root = _parse_svg(circuit_to_svg(circuit, box_padding=pad))
        circles = root.findall(f'{_SVG_NS}circle')
        assert len(circles) == 1
        assert float(circles[0].attrib['r']) == pytest.approx(5.0)
        swap_texts = [e for e in root.findall(f'{_SVG_NS}text') if e.text == '×']
        assert len(swap_texts) == 2
        for swap_text in swap_texts:
            assert swap_text.attrib['font-size'] == '20px'
            assert swap_text.attrib['dominant-baseline'] == 'middle'


def test_overlapping_moment_maintains_clearance_at_zero_padding() -> None:
    a, b, c, d = cirq.LineQubit.range(4)
    circuit = cirq.Circuit(cirq.Moment(cirq.CNOT(a, c), cirq.CZ(b, d)))
    tdd = circuit.to_text_diagram_drawer(transpose=False)
    assert 0 in tdd.horizontal_padding.values()

    root = _parse_svg(circuit_to_svg(circuit, box_padding=0))
    pairs = _rect_text_pairs(root, stroked=True)
    assert len(pairs) == 1
    x_rect, x_text = pairs[0]
    assert x_text.text == 'X'
    x_center = float(x_rect.attrib['x']) + float(x_rect.attrib['width']) / 2
    x_right = float(x_rect.attrib['x']) + float(x_rect.attrib['width'])

    # Find the CZ vertical connector (the column holding the two CZ control dots).
    cz_circle_xs = {
        float(c.attrib['cx'])
        for c in root.findall(f'{_SVG_NS}circle')
        if not np.isclose(float(c.attrib['cx']), x_center)
    }
    assert len(cz_circle_xs) == 1
    x_cz = next(iter(cz_circle_xs))
    cz_vlines = [
        line
        for line in root.findall(f'{_SVG_NS}line')
        if np.isclose(float(line.attrib['x1']), x_cz) and np.isclose(float(line.attrib['x2']), x_cz)
    ]
    assert len(cz_vlines) == 1
    assert x_cz - x_right > 0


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


@pytest.mark.parametrize('empty_like_symbol', [' ', '  ', '[<virtual>]', '[cirq.VirtualTag()]'])
def test_whitespace_or_virtual_only_label_does_not_crash(empty_like_symbol: str) -> None:
    assert svg_module._get_text_extents(empty_like_symbol) == (0.0, 0.0)
    q = cirq.LineQubit(0)
    root = _parse_svg(circuit_to_svg(cirq.Circuit(_SymbolGate(empty_like_symbol).on(q))))
    pairs = _rect_text_pairs(root, stroked=True)
    assert len(pairs) == 1
    rect, _ = pairs[0]
    assert float(rect.attrib['width']) == pytest.approx(26.0)
    assert float(rect.attrib['height']) == pytest.approx(26.0)

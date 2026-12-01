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


@pytest.mark.parametrize(
    'op',
    [
        cirq.H(cirq.LineQubit(0)),
        cirq.X(cirq.LineQubit(0)),
        cirq.Z(cirq.LineQubit(0)),
        cirq.T(cirq.LineQubit(0)),
        cirq.measure(cirq.LineQubit(0)),
        cirq.MatrixGate(np.eye(2)).on(cirq.LineQubit(0)),
    ],
)
def test_single_char_box_default_and_legacy_size(op: cirq.Operation) -> None:
    circuit = cirq.Circuit(op)

    default_root = _parse_svg(circuit_to_svg(circuit))
    default_pairs = _rect_text_pairs(default_root, stroked=True)
    assert len(default_pairs) == 1
    rect, text = default_pairs[0]
    assert float(rect.attrib['width']) == pytest.approx(26.0)
    assert float(rect.attrib['height']) == pytest.approx(26.0)
    assert text.attrib['font-size'] == '18px'
    assert text.attrib['dominant-baseline'] == 'central'

    legacy_root = _parse_svg(circuit_to_svg(circuit, box_padding=12.0))
    legacy_pairs = _rect_text_pairs(legacy_root, stroked=True)
    assert len(legacy_pairs) == 1
    legacy_rect, _ = legacy_pairs[0]
    assert float(legacy_rect.attrib['width']) == pytest.approx(40.0)
    assert float(legacy_rect.attrib['height']) == pytest.approx(40.0)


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

    stroke_w = svg_module._BOX_STROKE_WIDTH
    for rect, text in pairs:
        label = text.text or ''
        fontsize = int(text.attrib['font-size'].removesuffix('px'))
        ink_w, ink_h = svg_module._get_text_extents(label, fontsize=fontsize)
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
    assert box_h >= ink_h + svg_module._BOX_STROKE_WIDTH - 1e-9
    assert box_w >= ink_w + svg_module._BOX_STROKE_WIDTH - 1e-9
    assert box_w == pytest.approx(box_h)


@pytest.mark.parametrize('virtual_symbol', ['X[<virtual>]', 'X[cirq.VirtualTag()]'])
def test_virtual_tag_stripped_before_fontsize_and_width_measurement(virtual_symbol: str) -> None:
    q = cirq.LineQubit(0)
    root = _parse_svg(circuit_to_svg(cirq.Circuit(_SymbolGate(virtual_symbol).on(q))))
    pairs = _rect_text_pairs(root, stroked=True)
    assert len(pairs) == 1
    rect, text = pairs[0]
    assert text.text == 'X'
    assert text.attrib['font-size'] == '18px'
    assert text.attrib['dominant-baseline'] == 'central'
    assert float(rect.attrib['width']) == pytest.approx(26.0)
    assert float(rect.attrib['height']) == pytest.approx(26.0)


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


def test_xml_entities_escaped_after_measurement() -> None:
    q = cirq.LineQubit(0)
    # Use box_padding=0 so the measured width exceeds the 16 px square floor if
    # '&lt;a' (5 chars) were measured instead of normalized '<a' (2 chars).
    svg_text = circuit_to_svg(cirq.Circuit(_SymbolGate('<a').on(q)), box_padding=0)
    assert '&lt;a' in svg_text
    root = _parse_svg(svg_text)
    pairs = _rect_text_pairs(root, stroked=True)
    assert len(pairs) == 1
    rect, text = pairs[0]
    assert text.text == '<a'
    normalized_w, _ = svg_module._get_text_extents('<a', fontsize=14)
    escaped_w, _ = svg_module._get_text_extents('&lt;a', fontsize=14)
    expected_w = max(16.0, normalized_w + svg_module._BOX_STROKE_WIDTH)
    assert float(rect.attrib['width']) == pytest.approx(expected_w)
    assert float(rect.attrib['width']) < escaped_w + svg_module._BOX_STROKE_WIDTH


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


def test_qubit_labels_do_not_inflate_box_height_and_keep_fixed_margin() -> None:
    q = cirq.NamedQubit('∫_very_long_qubit_label_name')
    circuit = cirq.Circuit(cirq.H(q))

    root_zero = _parse_svg(circuit_to_svg(circuit, box_padding=0))
    root_default = _parse_svg(circuit_to_svg(circuit, box_padding=svg_module.DEFAULT_BOX_PADDING))
    root_wide = _parse_svg(circuit_to_svg(circuit, box_padding=20))

    # Tall Unicode glyph in qubit label must not inflate gate box height.
    default_gate_rect, _ = _rect_text_pairs(root_default, stroked=True)[0]
    assert float(default_gate_rect.attrib['height']) == pytest.approx(26.0)

    # Long qubit label column width stays fixed across box_padding values.
    q_rect_zero, _ = _rect_text_pairs(root_zero, stroked=False)[0]
    q_rect_wide, _ = _rect_text_pairs(root_wide, stroked=False)[0]
    ink_w, _ = svg_module._get_text_extents('∫_very_long_qubit_label_name: ', fontsize=14)
    expected_q_width = ink_w + 2 * svg_module._QUBIT_LABEL_PADDING
    assert float(q_rect_zero.attrib['width']) == pytest.approx(expected_q_width)
    assert float(q_rect_wide.attrib['width']) == pytest.approx(expected_q_width)


def test_box_padding_propagates_across_public_apis_and_is_keyword_only() -> None:
    a, b = cirq.LineQubit.range(2)
    circuit = cirq.Circuit(cirq.H(a), cirq.CNOT(a, b))
    tdd = circuit.to_text_diagram_drawer(transpose=False)

    assert SVGCircuit(circuit)._repr_svg_() == circuit_to_svg(circuit)
    assert SVGCircuit(circuit, box_padding=3)._repr_svg_() == circuit_to_svg(circuit, box_padding=3)
    assert svg_module.tdd_to_svg(tdd, box_padding=3) == circuit_to_svg(circuit, box_padding=3)
    svg_circuit = SVGCircuit(circuit, box_padding=3)
    assert svg_circuit.box_padding == 3.0

    # Reassigning box_padding after construction updates rendering and re-validates.
    svg_circuit.box_padding = 8
    assert svg_circuit._repr_svg_() == circuit_to_svg(circuit, box_padding=8)
    svg_circuit.box_padding = -1
    with pytest.raises(ValueError, match='box_padding'):
        svg_circuit._repr_svg_()

    with pytest.raises(TypeError):
        circuit_to_svg(circuit, 3)  # type: ignore[misc]  # pylint: disable=too-many-function-args
    with pytest.raises(TypeError):
        SVGCircuit(circuit, 3)  # type: ignore[misc]  # pylint: disable=too-many-function-args
    with pytest.raises(TypeError):
        svg_module.tdd_to_svg(  # type: ignore[misc]  # pylint: disable=too-many-function-args
            tdd, 40, 40, 20, 10, 3
        )


@pytest.mark.parametrize(
    'scalar,expected',
    [
        (np.float32(5.0), 5.0),
        (np.float64(5.0), 5.0),
        (np.int64(5), 5.0),
        (np.int32(2), 2.0),
        (fractions.Fraction(5, 2), 2.5),
        (-0.0, 0.0),
    ],
)
def test_real_scalar_box_padding_coerced_to_float(scalar: Any, expected: float) -> None:
    q = cirq.LineQubit(0)
    circuit = cirq.Circuit(cirq.H(q), cirq.rx(0.5).on(q))
    tdd = circuit.to_text_diagram_drawer(transpose=False)

    expected_svg = circuit_to_svg(circuit, box_padding=expected)
    actual_svg = circuit_to_svg(circuit, box_padding=scalar)
    assert actual_svg == expected_svg
    assert '-0.0' not in actual_svg
    assert svg_module.tdd_to_svg(tdd, box_padding=scalar) == expected_svg

    svg_circuit = SVGCircuit(circuit, box_padding=scalar)
    assert type(svg_circuit.box_padding) is float
    assert svg_circuit.box_padding == expected
    assert math.copysign(1.0, svg_circuit.box_padding) == 1.0
    assert svg_circuit._repr_svg_() == expected_svg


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


def test_legacy_ref_box_args_and_empty_moments_with_box_padding() -> None:
    a, b = cirq.LineQubit.range(2)
    circuit = cirq.Circuit(cirq.CNOT(a, b), cirq.H(a))
    tdd = circuit.to_text_diagram_drawer(transpose=False)

    pos_svg = svg_module.tdd_to_svg(tdd, 40, 40, 20, 10, box_padding=4.5)
    kw_svg = svg_module.tdd_to_svg(
        tdd, ref_boxwidth=40, ref_boxheight=40, col_padding=20, row_padding=10, box_padding=4.5
    )
    assert pos_svg == kw_svg
    root = _parse_svg(pos_svg)
    for rect, _ in _rect_text_pairs(root, stroked=True):
        assert float(rect.attrib['width']) == pytest.approx(40.0)
        assert float(rect.attrib['height']) == pytest.approx(40.0)
    circles = root.findall(f'{_SVG_NS}circle')
    assert len(circles) == 1
    assert float(circles[0].attrib['r']) == pytest.approx(5.0)

    # Passing only ref_boxheight keeps single-character boxes square and scales control dots.
    h_only_root = _parse_svg(svg_module.tdd_to_svg(tdd, ref_boxheight=32))
    for rect, _ in _rect_text_pairs(h_only_root, stroked=True):
        assert float(rect.attrib['width']) == pytest.approx(32.0)
        assert float(rect.attrib['height']) == pytest.approx(32.0)
    h_only_circles = h_only_root.findall(f'{_SVG_NS}circle')
    assert len(h_only_circles) == 1
    assert float(h_only_circles[0].attrib['r']) == pytest.approx(4.0)

    # Empty-moment-only circuit returns '<svg></svg>' for valid box_padding values.
    for pad in (0, svg_module.DEFAULT_BOX_PADDING, 10):
        assert circuit_to_svg(cirq.Circuit(cirq.Moment()), box_padding=pad) == '<svg></svg>'

    # Mixed empty moments render valid SVG across box_padding values.
    mixed_empty = cirq.Circuit(
        cirq.Moment(),
        cirq.Moment(cirq.CNOT(a, b)),
        cirq.Moment(),
        cirq.Moment(cirq.H(a)),
        cirq.Moment(),
    )
    for pad in (0, 5, 10):
        _parse_svg(circuit_to_svg(mixed_empty, box_padding=pad))

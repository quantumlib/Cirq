# pylint: disable=wrong-or-nonexistent-copyright-notice

"""Converts Cirq circuits to SVG diagrams.

This module draws a `cirq.Circuit` as a Scalable Vector Graphics (SVG) image. The diagrams have the
same layout as Cirq's text diagrams, but draw gates as labeled boxes and use graphical symbols for
controls, CNOT targets, and measurements. The generated SVG can be displayed inline in Jupyter or
IPython notebooks, saved to a `.svg` file, or embedded directly in HTML and documentation.

The module provides two ways to produce a diagram:

*   `SVGCircuit`: A wrapper around a circuit that Jupyter and Colab notebooks display as an image
    when it is the value of the last expression in a cell.

*   `circuit_to_svg`: A function that returns the diagram as a string of SVG markup, which can be
    written to a file or embedded in a web page.

Both `circuit_to_svg` and `SVGCircuit` accept optional `foreground` (default `'black'`) and
`background` (default `'white'`) CSS/SVG color keyword arguments. Pass `background=None` (or
`'transparent'` or `'none'`) for a transparent diagram, or `foreground='currentColor',
background=None` for a theme-adaptive inline SVG. For lower-level layout control (such as custom
box dimensions, padding, crossing gaps, or `qubit_order`), build a `cirq.TextDiagramDrawer` with
`circuit.to_text_diagram_drawer(transpose=False, ...)` and pass it to
`cirq.contrib.svg.svg.tdd_to_svg`.

Note that `import cirq` does not load this module; import it explicitly, as in the example below.

Example:

>>> import cirq
>>> from cirq.contrib.svg import SVGCircuit, circuit_to_svg
>>> q0, q1 = cirq.LineQubit.range(2)
>>> circuit = cirq.Circuit(
...     cirq.H(q0), cirq.CNOT(q0, q1), cirq.measure(q0, q1, key='m')
... )
>>> SVGCircuit(circuit)  # This will be displayed as an inline image when run in a notebook.
<cirq.contrib.svg.svg.SVGCircuit object at 0x...>
"""

from cirq.contrib.svg.svg import SVGCircuit as SVGCircuit, circuit_to_svg as circuit_to_svg

# Copyright 2018 The Cirq Developers
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     https://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

"""A simplified time-slice of operations within a sequenced circuit."""

from __future__ import annotations

import collections
import itertools
from collections.abc import Callable, Collection, Hashable, Iterable, Iterator, Mapping, Sequence
from functools import cached_property
from types import NotImplementedType
from typing import Any, cast, overload, Self, TYPE_CHECKING

import numpy as np

from cirq import _compat, ops, protocols, qis
from cirq._import import LazyLoader
from cirq.ops import op_tree, raw_types
from cirq.protocols import circuit_diagram_info_protocol

if TYPE_CHECKING:
    import cirq

# Lazy imports to break circular dependencies.
circuit = LazyLoader("circuit", globals(), "cirq.circuits.circuit")
text_diagram_drawer = LazyLoader(
    "text_diagram_drawer", globals(), "cirq.circuits.text_diagram_drawer"
)


def _default_breakdown(qid: cirq.Qid) -> tuple[Any, Any]:
    # Attempt to convert into a position on the complex plane.
    try:
        plane_pos = complex(qid)  # type: ignore[call-overload]
        return plane_pos.real, plane_pos.imag
    except TypeError:
        return None, qid


class Moment:
    """A time-slice of operations within a circuit.

    Grouping operations into moments is intended to be a strong suggestion to
    whatever is scheduling operations on real hardware. Operations in the same
    moment should execute at the same time (to the extent possible; not all
    operations have the same duration) and it is expected that all operations
    in a moment should be completed before beginning the next moment.

    The operations in a moment must act on disjoint sets of qubits. Their
    measurement and control keys are not validated, so a moment may hold, for
    example, several measurements with the same key. `cirq.Circuit.insert` and
    `cirq.Circuit.append` never pack such operations together on their own,
    but an explicitly constructed `Moment` is always added to a circuit intact.

    Moment can be indexed by qubit or list of qubits:

    *   `moment[qubit]` returns the Operation in the moment which touches the
            given qubit, or throws KeyError if there is no such operation.
    *   `moment[qubits]` returns another Moment which consists only of those
            operations which touch at least one of the given qubits. If there
            are no such operations, returns an empty Moment.
    """

    def __init__(
        self,
        *contents: cirq.OP_TREE,
        _flatten_contents: bool = True,
        tags: tuple[Hashable, ...] = (),
    ) -> None:
        """Constructs a moment with the given operations.

        Args:
            contents: The operations applied within the moment.
                Will be flattened and frozen into a tuple before storing.
            _flatten_contents: If True, use flatten_to_ops to convert
                the OP_TREE of contents into a tuple of Operation. If False,
                we skip flattening and assume that contents already consists
                of individual operations. This is used internally by helper
                methods to avoid unnecessary validation.
            tags:  Optional tags to denote specific Moment objects with meta-data.
                These are a tuple of any Hashable object.  Typically, a class
                will be passed.  Tags apply only to this specific set of operations
                and will be lost on any transformation of the
                Moment.  For instance, if operations are added to the Moment, tags
                will be dropped unless explicitly added back in by the user.

        Raises:
            ValueError: A qubit appears more than once.
        """
        self._operations = (
            _flatten_contents_to_tuple(*contents)
            if _flatten_contents and contents
            else cast(tuple['cirq.Operation', ...], contents)
        )
        self._sorted_operations: tuple[cirq.Operation, ...] | None = None

        # An internal dictionary to support efficient operation access by qubit.
        self._qubit_to_op: dict[cirq.Qid, cirq.Operation] = {}
        for op in self._operations:
            for q in op.qubits:
                # Check that operations don't overlap.
                if q in self._qubit_to_op:
                    raise ValueError(f'Overlapping operations: {self.operations}')
                self._qubit_to_op[q] = op

        self._measurement_key_objs: frozenset[cirq.MeasurementKey] | None = None
        self._control_keys: frozenset[cirq.MeasurementKey] | None = None
        self._tags = tags

    @classmethod
    def from_ops(cls, *ops: cirq.Operation, tags: tuple[Hashable, ...] = ()) -> cirq.Moment:
        """Construct a Moment from the given operations.

        This avoids calling `flatten_to_ops` in the moment constructor, which
        results in better performance in cases where the contents of the moment
        are already in the form of a sequence of operations rather than an
        arbitrary OP_TREE.

        Args:
            *ops: Operations to include in the Moment.
            tags:  Optional tags to denote specific Moment objects with meta-data.
                These are a tuple of any Hashable object.  Tags will be dropped if
                the operations in the Moment are modified or transformed.
        """
        return cls(*ops, _flatten_contents=False, tags=tags)

    @property
    def operations(self) -> tuple[cirq.Operation, ...]:
        return self._operations

    @cached_property
    def qubits(self) -> frozenset[cirq.Qid]:
        return frozenset(self._qubit_to_op)

    @property
    def tags(self) -> tuple[Hashable, ...]:
        """Returns a tuple of the operation's tags."""
        return self._tags

    def with_tags(self, *new_tags: Hashable) -> cirq.Moment:
        """Creates a new Moment with the current ops and the specified tags.

        If the moment already has tags, this will add the new_tags to the
        preexisting tags.

        This method can be used to attach meta-data to moments
        without affecting their functionality.  The intended usage is to
        attach classes intended for this purpose or strings to mark operations
        for specific usage that will be recognized by consumers.

        Tags can be a list of any type of object that is useful to identify
        this operation as long as the type is hashable.  If you wish the
        resulting operation to be eventually serialized into JSON, you should
        also restrict the operation to be JSON serializable.

        Please note that tags should be instantiated if classes are
        used.  Raw types are not allowed.
        """
        if not new_tags:
            return self
        return Moment(*self._operations, _flatten_contents=False, tags=(*self._tags, *new_tags))

    def operates_on_single_qubit(self, qubit: cirq.Qid) -> bool:
        """Determines if the moment has operations touching the given qubit.
        Args:
            qubit: The qubit that may or may not be touched by operations.
        Returns:
            Whether this moment has operations involving the qubit.
        """
        return qubit in self._qubit_to_op

    def operates_on(self, qubits: Iterable[cirq.Qid]) -> bool:
        """Determines if the moment has operations touching the given qubits.

        Args:
            qubits: The qubits that may or may not be touched by operations.

        Returns:
            Whether this moment has operations involving the qubits.
        """
        return not self._qubit_to_op.keys().isdisjoint(qubits)

    def operation_at(self, qubit: raw_types.Qid) -> cirq.Operation | None:
        """Returns the operation on a certain qubit for the moment.

        Args:
            qubit: The qubit on which the returned Operation operates
                on.

        Returns:
            The operation that operates on the qubit for that moment.
        """
        if self.operates_on([qubit]):
            return self.__getitem__(qubit)
        return None

    def with_operation(self, operation: cirq.Operation) -> cirq.Moment:
        """Returns an equal moment, but with the given op added.

        Any tags on the Moment will be dropped.

        Args:
            operation: The operation to append.

        Returns:
            The new moment.

        Raises:
            ValueError: If the operation given overlaps a current operation in the moment.
        """
        if any(q in self._qubit_to_op for q in operation.qubits):
            raise ValueError(f'Overlapping operations: {operation}')

        # Use private variables to facilitate a quick copy.
        m = Moment()
        m._operations = (*self._operations, operation)
        m._sorted_operations = None
        m._qubit_to_op = {**self._qubit_to_op, **dict.fromkeys(operation.qubits, operation)}

        m._measurement_key_objs = self._measurement_key_objs_().union(
            protocols.measurement_key_objs(operation)
        )
        m._control_keys = self._control_keys_().union(protocols.control_keys(operation))

        return m

    def with_operations(self, *contents: cirq.OP_TREE) -> cirq.Moment:
        """Returns a new moment with the given contents added.

        Any tags on the original Moment object are dropped if the Moment
        is changed.

        Args:
            *contents: New operations to add to this moment.

        Returns:
            The new moment.

        Raises:
            ValueError: If the contents given overlaps a current operation in the moment.
        """
        flattened_contents = _flatten_contents_to_tuple(*contents) if contents else ()

        if not flattened_contents:
            return self

        m = Moment()
        # Use private variables to facilitate a quick copy.
        m._qubit_to_op = self._qubit_to_op.copy()
        for op in flattened_contents:
            if any(q in m._qubit_to_op for q in op.qubits):
                raise ValueError(f'Overlapping operations: {op}')
            for q in op.qubits:
                m._qubit_to_op[q] = op

        m._operations = self._operations + flattened_contents
        m._sorted_operations = None
        m._measurement_key_objs = self._measurement_key_objs_().union(
            itertools.chain(*(protocols.measurement_key_objs(op) for op in flattened_contents))
        )
        m._control_keys = self._control_keys_().union(
            itertools.chain(*(protocols.control_keys(op) for op in flattened_contents))
        )

        return m

    def without_operations_touching(self, qubits: Iterable[cirq.Qid]) -> cirq.Moment:
        """Returns an equal moment, but without ops on the given qubits.

        Any tags on the original Moment object are dropped if the Moment
        is changed.

        Args:
            qubits: Operations that touch these will be removed.

        Returns:
            The new moment.
        """
        qubits = frozenset(qubits)
        if not self.operates_on(qubits):
            return self
        return Moment(
            operation for operation in self.operations if qubits.isdisjoint(operation.qubits)
        )

    @_compat.cached_method()
    def _is_parameterized_(self) -> bool:
        return any(protocols.is_parameterized(op) for op in self)

    @_compat.cached_method()
    def _parameter_names_(self) -> frozenset[str]:
        return frozenset().union(*(protocols.parameter_names(op) for op in self))

    def _resolve_parameters_(self, resolver: cirq.ResolvesParams, recursive: bool) -> cirq.Moment:
        changed = False
        resolved_ops: list[cirq.Operation] = []
        for op in self:
            resolved_op = protocols.resolve_parameters(op, resolver, recursive)
            changed = (
                changed
                or resolved_op != op
                or (protocols.is_parameterized(op) and not protocols.is_parameterized(resolved_op))
            )
            resolved_ops.append(resolved_op)
        if not changed:
            return self
        return Moment(resolved_ops)

    def _with_measurement_key_mapping_(self, key_map: Mapping[str, str]):
        return Moment(
            (
                protocols.with_measurement_key_mapping(op, key_map)
                if protocols.measurement_keys_touched(op)
                else op
            )
            for op in self.operations
        )

    @_compat.cached_method()
    def _measurement_key_names_(self) -> frozenset[str]:
        return frozenset(str(key) for key in self._measurement_key_objs_())

    def _measurement_key_objs_(self) -> frozenset[cirq.MeasurementKey]:
        if self._measurement_key_objs is None:
            self._measurement_key_objs = frozenset(
                key for op in self.operations for key in protocols.measurement_key_objs(op)
            )
        return self._measurement_key_objs

    def _control_keys_(self) -> frozenset[cirq.MeasurementKey]:
        if self._control_keys is None:
            self._control_keys = frozenset(
                k for op in self.operations for k in protocols.control_keys(op)
            )
        return self._control_keys

    def _sorted_operations_(self) -> tuple[cirq.Operation, ...]:
        if self._sorted_operations is None:
            self._sorted_operations = tuple(sorted(self._operations, key=lambda op: op.qubits))
        return self._sorted_operations

    def _with_key_path_(self, path: tuple[str, ...]):
        return Moment(
            protocols.with_key_path(op, path) if protocols.is_measurement(op) else op
            for op in self.operations
        )

    def _with_key_path_prefix_(self, prefix: tuple[str, ...]):
        return Moment(
            (
                protocols.with_key_path_prefix(op, prefix)
                if protocols.measurement_keys_touched(op)
                else op
            )
            for op in self.operations
        )

    def _with_rescoped_keys_(
        self, path: tuple[str, ...], bindable_keys: frozenset[cirq.MeasurementKey]
    ):
        return Moment(
            protocols.with_rescoped_keys(op, path, bindable_keys) for op in self.operations
        )

    def __copy__(self):
        return type(self)(self.operations)

    def __bool__(self) -> bool:
        return bool(self.operations)

    def __eq__(self, other) -> bool:
        if not isinstance(other, type(self)):
            return NotImplemented

        return self is other or self._sorted_operations_() == other._sorted_operations_()

    def _approx_eq_(self, other: Any, atol: float) -> bool:
        """See `cirq.protocols.SupportsApproximateEquality`."""
        if not isinstance(other, type(self)):
            return NotImplemented

        return self is other or protocols.approx_eq(
            self._sorted_operations_(), other._sorted_operations_(), atol=atol
        )

    def __ne__(self, other) -> bool:
        return not self == other

    @_compat.cached_method()
    def __hash__(self):
        return hash((Moment, self._sorted_operations_()))

    def __getstate__(self) -> dict[str, Any]:
        # clear cached hash value when pickling, see #6674
        state = self.__dict__
        hash_attr = _compat._method_cache_name(self.__hash__)
        if hash_attr in state:
            state = state.copy()
            del state[hash_attr]
        return state

    def __iter__(self) -> Iterator[cirq.Operation]:
        return iter(self.operations)

    def __pow__(self, power):
        if power == 1:
            return self
        new_ops = []
        for op in self.operations:
            new_op = protocols.pow(op, power, default=None)
            if new_op is None:
                return NotImplemented
            new_ops.append(new_op)
        return Moment(new_ops)

    def __len__(self) -> int:
        return len(self.operations)

    def __repr__(self) -> str:
        if not self.operations:
            return 'cirq.Moment()'

        block = '\n'.join(repr(op) + ',' for op in self.operations)
        indented = '    ' + '\n    '.join(block.split('\n'))

        return f'cirq.Moment(\n{indented}\n)'

    def __str__(self) -> str:
        return self.to_text_diagram()

    def _decompose_(self) -> cirq.OP_TREE:
        """See `cirq.SupportsDecompose`."""
        return self._operations

    def transform_qubits(
        self, qubit_map: dict[cirq.Qid, cirq.Qid] | Callable[[cirq.Qid], cirq.Qid]
    ) -> Self:
        """Returns the same moment, but with different qubits.

        Args:
           qubit_map: A function or a dict mapping each current qubit into a
                      desired new qubit.

        Returns:
            The receiving moment but with qubits transformed by the given
                function.
        """
        return self.__class__(op.transform_qubits(qubit_map) for op in self.operations)

    def expand_to(self, qubits: Iterable[cirq.Qid]) -> cirq.Moment:
        """Returns self expanded to given superset of qubits by making identities explicit.

        Args:
            qubits: Iterable of `cirq.Qid`s to expand this moment to.

        Returns:
            A new `cirq.Moment` with identity operations on the new qubits
            not currently found in the moment.

        Raises:
            ValueError: if this moments' qubits are not a subset of `qubits`.
        """
        if not self.qubits.issubset(qubits):
            raise ValueError(f'{qubits} is not a superset of {self.qubits}')

        operations = list(self.operations)
        for q in set(qubits) - self.qubits:
            operations.append(ops.I(q))
        return Moment(*operations)

    @_compat.cached_method()
    def _has_kraus_(self) -> bool:
        """Returns True if self has a Kraus representation and self uses <= 10 qubits."""
        return (
            all(protocols.has_kraus(op) for op in self.operations) and len(self._qubit_to_op) <= 10
        )

    def _kraus_(self) -> Sequence[np.ndarray]:
        r"""Returns Kraus representation of self.

        The method computes a Kraus representation of self from Kraus representations of its
        constituent operations by taking the tensor product of Kraus operators along all paths
        corresponding to the possible choices of the Kraus operators of the operations. More
        precisely, it computes all terms in the expression

        $$
        \sum_{i_1} \sum_{i_2} \dots \sum_{i_m} \bigotimes_{k=1}^m K_{k,i_k}
        $$

        where $K_{k,j}$ is the jth Kraus operator of the kth operation in self. Each term becomes
        an element in the sequence returned by this method.

        Args:
            self: This Moment.
        Returns:
            A Kraus representation of self if `self._has_kraus_()` is True else `NotImplemented`.
        """
        if not self._has_kraus_():
            return NotImplemented

        qubits = sorted(self._qubit_to_op)
        n = len(qubits)
        if n < 1:
            return (np.array([[1 + 0j]]),)

        qubit_to_row_subscript = dict(zip(qubits, 'abcdefghij'))
        qubit_to_col_subscript = dict(zip(qubits, 'ABCDEFGHIJ'))

        def row_subscripts(qs: Sequence[cirq.Qid]) -> str:
            return ''.join(qubit_to_row_subscript[q] for q in qs)

        def col_subscripts(qs: Sequence[cirq.Qid]) -> str:
            return ''.join(qubit_to_col_subscript[q] for q in qs)

        def kraus_tensors(op: cirq.Operation) -> Sequence[np.ndarray]:
            return tuple(np.reshape(k, (2, 2) * len(op.qubits)) for k in protocols.kraus(op))

        input_subscripts = ','.join(
            row_subscripts(op.qubits) + col_subscripts(op.qubits) for op in self.operations
        )
        output_subscripts = row_subscripts(qubits) + col_subscripts(qubits)
        assert len(input_subscripts) == 2 * n + len(self.operations) - 1
        assert len(output_subscripts) == 2 * n

        transpose = input_subscripts + '->' + output_subscripts

        r = []
        d = 2**n
        kss = [kraus_tensors(op) for op in self.operations]
        for ks in itertools.product(*kss):
            k = np.einsum(transpose, *ks)
            r.append(np.reshape(k, (d, d)))
        return r

    def _has_superoperator_(self) -> bool:
        """Returns True if self has superoperator representation."""
        return self._has_kraus_()

    def _superoperator_(self) -> np.ndarray:
        """Returns superoperator representation of self if possible, else `NotImplemented`."""
        if not self._has_superoperator_():
            return NotImplemented
        return qis.kraus_to_superoperator(self._kraus_())

    def _json_dict_(self) -> dict[str, Any]:
        # For backwards compatibility, only output tags if they exist.
        args = ['operations', 'tags'] if self._tags else ['operations']
        return protocols.obj_to_dict_helper(self, args)

    @classmethod
    def _from_json_dict_(cls, operations, tags=(), **kwargs):
        return cls(*operations, tags=tags)

    def __add__(self, other: cirq.OP_TREE) -> cirq.Moment:
        if isinstance(other, circuit.AbstractCircuit):
            return NotImplemented  # Delegate to Circuit.__radd__.
        return self.with_operations(other)

    def __sub__(self, other: cirq.OP_TREE) -> cirq.Moment:
        must_remove = set(op_tree.flatten_to_ops(other))
        new_ops = []
        for op in self.operations:
            if op in must_remove:
                must_remove.remove(op)
            else:
                new_ops.append(op)
        if must_remove:
            raise ValueError(
                f"Subtracted missing operations from a moment.\n"
                f"Missing operations: {must_remove!r}\n"
                f"Moment: {self!r}"
            )
        return Moment(new_ops)

    @overload
    def __getitem__(self, key: raw_types.Qid) -> cirq.Operation:
        pass

    @overload
    def __getitem__(self, key: Iterable[raw_types.Qid]) -> cirq.Moment:
        pass

    def __getitem__(self, key):
        if isinstance(key, raw_types.Qid):
            if key not in self._qubit_to_op:
                raise KeyError("Moment doesn't act on given qubit")
            return self._qubit_to_op[key]
        elif isinstance(key, Iterable):
            ops_to_keep = frozenset(op for q in key if (op := self._qubit_to_op.get(q)) is not None)
            # preserve the order of operations
            return Moment.from_ops(*(op for op in self if op in ops_to_keep))

    def to_text_diagram(
        self: cirq.Moment,
        *,
        xy_breakdown_func: Callable[[cirq.Qid], tuple[Any, Any]] = _default_breakdown,
        extra_qubits: Iterable[cirq.Qid] = (),
        use_unicode_characters: bool = True,
        precision: int | None = None,
        include_tags: bool | Iterable[type] = True,
    ) -> str:
        """Create a text diagram for the moment.

        Args:
            xy_breakdown_func: A function to split qubits/qudits into x and y
                components. For example, the default breakdown turns
                `cirq.GridQubit(row, col)` into the tuple `(col, row)` and
                `cirq.LineQubit(x)` into `(x, 0)`.
            extra_qubits: Extra qubits/qudits to include in the diagram, even
                if they don't have any operations applied in the moment.
            use_unicode_characters: Whether or not the output should use fancy
                Unicode characters or stick to plain ASCII. Unicode characters
                look nicer, but some environments don't draw them with the same
                width as ASCII characters (which ruins the diagrams).
            precision: How precise numbers, such as angles, should be. Use None
                for infinite precision, or an integer for a certain number of
                digits of precision.
            include_tags: Controls which tags attached to operations are
                included. ``True`` includes all tags, ``False`` includes none,
                or a collection of tag classes may be specified to include only
                those tags.

        Returns:
            The text diagram rendered into text.
        """

        # Figure out where to place everything.
        qs = self._qubit_to_op.keys() | set(extra_qubits)
        points = {q: xy_breakdown_func(q) for q in qs}
        x_keys = sorted({x for x, _ in points.values()}, key=_SortByValFallbackToType)
        y_keys = sorted({y for _, y in points.values()}, key=_SortByValFallbackToType)
        x_map = {x_key: x for x, x_key in enumerate(x_keys)}
        y_map = {y_key: y for y, y_key in enumerate(y_keys)}
        cells = {q: (x_map[a], y_map[b]) for q, (a, b) in points.items()}

        # Put each operation in the first lane where it overlaps no other operation.
        occupied = {cells[q] for q in self._qubit_to_op}
        lanes: dict[int, set[_Slot]] = collections.defaultdict(set)
        lane_of: dict[cirq.Qid, int] = {}
        placed = []
        for op in self._sorted_operations_():
            args = protocols.CircuitDiagramInfoArgs(
                known_qubits=op.qubits,
                known_qubit_count=len(op.qubits),
                use_unicode_characters=use_unicode_characters,
                label_map=None,
                precision=precision,
                include_tags=include_tags,
            )
            info = circuit_diagram_info_protocol._op_info_with_fallback(op, args=args)
            symbols = info._wire_symbols_including_formatted_exponent(args)
            op_cells = [cells[q] for q in op.qubits]
            # Try first the bend that passes over the fewest qubits of other operations (both
            # bends pass over the operation's own qubits). Ties keep the horizontal-first bend.
            routes = sorted(
                dict.fromkeys(_route(op_cells, info.connected, bend) for bend in (False, True)),
                key=lambda route: len(occupied & {(x, y) for x, y, _ in route[1]}),
            )
            lane, (wires, slots) = next(
                (lane, route)
                for lane in itertools.count()
                for route in routes
                if lanes[lane].isdisjoint(route[1])
            )
            lanes[lane] |= slots
            lane_of.update(dict.fromkeys(op.qubits, lane))
            placed.append((lane, list(zip(op_cells, symbols)), wires))

        # Every lane gets its own columns and rows, so wires in different lanes can only
        # cross at right angles. Lanes that a row or column does not use take no space.
        cols = _numbered({(cells[q][0], lane) for q, lane in lane_of.items()}, len(x_keys))
        rows = _numbered({(cells[q][1], lane) for q, lane in lane_of.items()}, len(y_keys))

        diagram = text_diagram_drawer.TextDiagramDrawer()

        def cleanup_key(key: Any) -> Any:
            if isinstance(key, float) and key == int(key):
                return str(int(key))
            return str(key)

        # Add table headers, packing together the lanes that share a header.
        for x, group in itertools.groupby(cols, key=lambda col: col[0]):
            first, *rest = (cols[col] for col in group)
            diagram.write(first, 0, cleanup_key(x_keys[x]))
            for col in rest:
                diagram.force_horizontal_padding_after(col - 1, 0)
        for y, group in itertools.groupby(rows, key=lambda row: row[0]):
            first, *rest = (rows[row] for row in group)
            diagram.write(0, first, cleanup_key(y_keys[y]))
            for row in rest:
                diagram.force_vertical_padding_after(row - 1, 0)
        diagram.horizontal_line(1, 0, len(cols) + 2)
        diagram.vertical_line(1, 0, len(rows) + 2)
        diagram.force_vertical_padding_after(0, 0)
        diagram.force_vertical_padding_after(1, 0)

        # Add operations.
        for lane, labels, wires in placed:
            for (x, y), label in labels:
                diagram.write(cols[x, lane], rows[y, lane], label)
            for (x1, y1), (x2, y2) in wires:
                diagram.grid_line(cols[x1, lane], rows[y1, lane], cols[x2, lane], rows[y2, lane])

        return diagram.render(use_unicode_characters=use_unicode_characters)

    def _commutes_(self, other: Any, *, atol: float = 1e-8) -> bool | NotImplementedType:
        """Determines whether Moment commutes with the other Moment or Operation.

        Args:
            other: An Operation or Moment object to test for commutativity.
            atol: Absolute error tolerance. If all entries in v1@v2 - v2@v1
                have a magnitude less than this tolerance, v1 and v2 can be
                reported as commuting. Defaults to 1e-8.

        Returns:
            True: The Moment commutes with Moment or Operation OR they don't
                have shared qubits.
            False: The two values do not commute.
            NotImplemented: In case we don't know how to check this, e.g.
                the parameter type is not supported or commutativity cannot be
                determined.
        """
        if not isinstance(other, (ops.Operation, Moment)):
            return NotImplemented
        other_operations = other.operations if isinstance(other, Moment) else (other,)
        return raw_types._operations_commutes_impl(self.operations, other_operations, atol=atol)


class _SortByValFallbackToType:
    def __init__(self, value):
        self.value = value

    def __lt__(self, other):
        try:
            return self.value < other.value
        except TypeError:
            t1 = type(self.value)
            t2 = type(other.value)
            return str(t1) < str(t2)


_Cell = tuple[int, int]
_Wire = tuple[_Cell, _Cell]
_Slot = tuple[int, int, bool]


def _flatten_contents_to_tuple(*contents: cirq.OP_TREE) -> tuple[cirq.Operation, ...]:
    """Optimized flattening of positional arguments to `Moment` and `Moment.with_operations`.

    Uses shortcuts when operations are passed as separate arguments or when passed
    in a single container of operations.  Otherwise falls back to the slower `contents`
    traversal using the `flatten_to_ops` generator function.

    Args:
        contents: The operations that need to be flattened to a tuple.

    Returns:
        The tuple of operations.
    """
    if all(issubclass(tp, ops.Operation) for tp in set(map(type, contents))):
        operations = cast(tuple['cirq.Operation', ...], contents)
    elif (
        len(contents) == 1
        and isinstance(contents[0], Collection)
        and all(issubclass(tp, ops.Operation) for tp in set(map(type, contents[0])))
    ):
        operations = tuple(contents[0])
    else:
        operations = tuple(op_tree.flatten_to_ops(contents))
    return operations


def _numbered(used: set[_Cell], num_keys: int) -> dict[_Cell, int]:
    """Numbers (key, lane) pairs in sorted order, leaving room for the table headers.

    A key that no operation uses, such as that of an extra qubit, gets only lane 0.
    """
    unused_keys = set(range(num_keys)) - {key for key, _ in used}
    lanes = used | {(key, 0) for key in unused_keys}
    return {lane: i for i, lane in enumerate(sorted(lanes), start=2)}


def _route(
    cells: Sequence[_Cell], connected: bool, vertical_first: bool
) -> tuple[tuple[_Wire, ...], frozenset[_Slot]]:
    """Returns the wires that join an operation's cells, and the slots it occupies.

    Wires join the cells in row-major order, bending at a corner where a step is
    diagonal. This order ensures that the wires of one operation never cross.

    A slot is an `(x, y, is_vertical)` triple. Symbols, wire ends and corners
    occupy both slots of their cell; wire interiors occupy one; perpendicular
    wires may cross. Two operations whose slots are disjoint thus share no cell,
    except where their wires cross at right angles.

    Returns:
        A `(wires, slots)` tuple where:
            - `wires`: a tuple of `(start_cell, end_cell)` endpoint pairs for
              each horizontal or vertical wire segment.
            - `slots`: a `frozenset` of `(x, y, is_vertical)` triples covering
              every grid position occupied by the operation's symbols or along
              its wire segments (not just endpoints).
    """
    wires: list[_Wire] = []
    ordered = sorted(cells, key=lambda cell: cell[::-1]) if connected else []
    for (x1, y1), (x2, y2) in itertools.pairwise(ordered):
        corner = (x1, y2) if vertical_first else (x2, y1)
        wires += [(a, b) for a, b in (((x1, y1), corner), (corner, (x2, y2))) if a != b]
    slots = {(x, y, axis) for x, y in itertools.chain(cells, *wires) for axis in (False, True)}
    for (x1, y1), (x2, y2) in map(sorted, wires):
        # Every wire is straight, so it is vertical exactly when its ends share an x.
        slots |= {(x, y, x1 == x2) for x in range(x1, x2 + 1) for y in range(y1, y2 + 1)}
    return tuple(wires), frozenset(slots)

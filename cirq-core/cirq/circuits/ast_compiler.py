# Copyright 2026 The Cirq Developers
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

"""AST-based decorator to compile Python functions directly into Cirq 2.0 circuits."""

from __future__ import annotations

import ast
import builtins
import dataclasses
import enum
import inspect
import numbers
import operator
import textwrap
from collections.abc import Callable, Iterable, Mapping, Sequence
from typing import Any, get_args, get_origin, get_type_hints, overload, TYPE_CHECKING

import sympy

from cirq import _compat, devices, ops
from cirq.circuits.call_function_operation import CallFunctionOperation
from cirq.circuits.circuit import Circuit
from cirq.circuits.circuit_function import CircuitFunction
from cirq.circuits.circuit_operation import CircuitOperation
from cirq.circuits.frozen_circuit import FrozenCircuit
from cirq.circuits.moment import Moment

if TYPE_CHECKING:
    import cirq


_BIN_OPS: dict[type[ast.operator], Callable[[Any, Any], Any]] = {
    ast.Add: operator.add,
    ast.Sub: operator.sub,
    ast.Mult: operator.mul,
    ast.Div: operator.truediv,
    ast.FloorDiv: operator.floordiv,
    ast.Mod: operator.mod,
    ast.Pow: operator.pow,
    ast.LShift: operator.lshift,
    ast.RShift: operator.rshift,
    ast.BitOr: operator.or_,
    ast.BitXor: operator.xor,
    ast.BitAnd: operator.and_,
}

_SCALAR_ANNOTATION_TYPES = (int, float, complex, bool, sympy.Symbol, sympy.Expr, sympy.Basic)
_LINE_QUBIT_TYPES = (devices.LineQubit, devices.LineQid)
_GRID_QUBIT_TYPES = (devices.GridQubit, devices.GridQid)
_SEQUENCE_ORIGINS = (list, tuple, Sequence, Iterable)


class _ParamKind(enum.Enum):
    """Classification of formal parameters in a `@cirq.circuit_function`."""

    LINE_QUBIT = "line_qubit"
    GRID_QUBIT = "grid_qubit"
    LINE_QUBIT_SEQ = "line_qubit_seq"
    GRID_QUBIT_SEQ = "grid_qubit_seq"
    SCALAR = "scalar"


@dataclasses.dataclass(frozen=True)
class _ParamSpec:
    """Describes how a Python function parameter maps to CircuitFunction symbols."""

    name: str
    kind: _ParamKind
    symbols: tuple[sympy.Symbol, ...]


def _is_symbolic(val: Any) -> bool:
    return isinstance(val, sympy.Basic)


def _to_sympy_expr(val: Any) -> sympy.Basic:
    """Safely converts a numeric or SymPy value to a `sympy.Basic` expression.

    Explicitly rejects strings and arbitrary objects so `sympy.sympify`'s
    eval-based string parser is never invoked on untrusted input.
    """
    if isinstance(val, sympy.Basic):
        return val
    if isinstance(val, (bool, int, float, complex, numbers.Number)):
        return sympy.sympify(val)
    raise TypeError(
        f"Cannot convert value of type {type(val).__name__!r} to a SymPy expression; "
        "expected a numeric or SymPy value."
    )


def _is_measurement_op(op: Any) -> bool:
    return isinstance(op, ops.GateOperation) and isinstance(op.gate, ops.MeasurementGate)


def _rekey_measurement(op: ops.GateOperation, new_key: str) -> ops.Operation:
    gate = op.gate
    assert isinstance(gate, ops.MeasurementGate)
    return gate.with_key(new_key).on(*op.qubits)


def _collapse_arg(spec: _ParamSpec, val: Any) -> tuple[Any, ...]:
    """Collapses a Python argument (e.g. LineQubit or GridQubit) into CircuitFunction args."""
    match spec.kind:
        case _ParamKind.LINE_QUBIT:
            if isinstance(val, _LINE_QUBIT_TYPES):
                return (val.x,)
            if isinstance(val, ops.VariableLineQid):
                return (val.x,)
            if isinstance(val, (int, sympy.Basic)):
                return (val,)
            raise TypeError(
                f"Expected LineQubit, LineQid, VariableLineQid, or int for parameter "
                f"{spec.name!r}, got {type(val).__name__}."
            )
        case _ParamKind.GRID_QUBIT:
            if isinstance(val, _GRID_QUBIT_TYPES):
                return (val.row, val.col)
            if isinstance(val, ops.VariableGridQid):
                return (val.row, val.col)
            if isinstance(val, tuple) and len(val) == 2:
                return val
            raise TypeError(
                f"Expected GridQubit, GridQid, VariableGridQid, or (row, col) tuple for "
                f"parameter {spec.name!r}, got {type(val).__name__}."
            )
        case _ParamKind.LINE_QUBIT_SEQ:
            item_spec = _ParamSpec(spec.name, _ParamKind.LINE_QUBIT, ())
            out: list[Any] = []
            for item in val:
                out.extend(_collapse_arg(item_spec, item))
            return tuple(out)
        case _ParamKind.GRID_QUBIT_SEQ:
            item_spec = _ParamSpec(spec.name, _ParamKind.GRID_QUBIT, ())
            out_grid: list[Any] = []
            for item in val:
                out_grid.extend(_collapse_arg(item_spec, item))
            return tuple(out_grid)
        case _ParamKind.SCALAR:
            return (val,)


class _BlockBuilder:
    """Accumulates operations into a Circuit while preserving SetVariable & control-flow order."""

    def __init__(self) -> None:
        self._moments: list[Moment] = []
        self._pending_quantum_ops: list[cirq.Operation] = []

    def _flush_pending(self) -> None:
        if self._pending_quantum_ops:
            self._moments.extend(Circuit(self._pending_quantum_ops).moments)
            self._pending_quantum_ops.clear()

    def append_op(self, op_or_tree: cirq.Operation | cirq.OP_TREE) -> None:
        for op in ops.flatten_to_ops(op_or_tree):
            raw_op = getattr(op, "untagged", op)
            if isinstance(raw_op, (ops.SetVariable, ops.If, ops.While, CallFunctionOperation)):
                self._flush_pending()
                self._moments.append(Moment(op))
            else:
                self._pending_quantum_ops.append(op)

    def build(self) -> Circuit:
        self._flush_pending()
        return Circuit(self._moments)


class _ASTCircuitCompiler:
    """Tree-walking AST compiler that translates a Python function body into a `cirq.Circuit`.

    This compiler separates **compile-time Python values** (qubits, gates, modules,
    static booleans, and Python sequences) from **runtime symbolic values**
    (`sympy.Symbol` registers, `SetVariable` targets, and measurement keys).

    Architecture & Extension Guide:
        - `global_env`: Captured module globals and closure variables (read-only).
        - `local_env`: Mutable symbol table mapping local variable names to either
          compile-time objects (e.g. `VariableLineQid`, `tuple` of qubits) or
          runtime `sympy.Symbol` placeholders. Note that after emitting a
          `SetVariable(Symbol('x'), ...)`, `local_env['x']` is bound to
          `Symbol('x')` so later expressions reference the register rather than
          constant-folding the initial value.
        - `compile_block(stmts)` creates a `_BlockBuilder` (which flushes pending
          quantum gates before `SetVariable`, `If`, `While`, or `CallFunctionOperation`
          barriers to preserve causal ordering) and dispatches each `ast.stmt` via
          `_compile_stmt`.
        - To add support for a new Python statement (e.g. `ast.Match` once
          `cirq.Switch` lands), add a branch in `_compile_stmt` delegating to a
          new `_compile_<stmt>` helper.
        - To add support for a new Python expression node, add a branch in
          `_eval_expr` (or a dedicated `_eval_<expr>` helper) ensuring symbolic
          operands lower to SymPy rather than calling `bool()`.
    """

    def __init__(self, global_env: dict[str, Any], local_env: dict[str, Any]) -> None:
        self.global_env = global_env
        self.local_env = dict(local_env)

    def _lookup(self, name: str) -> Any:
        if name in self.local_env:
            return self.local_env[name]
        if name in self.global_env:
            return self.global_env[name]
        if hasattr(builtins, name):
            return getattr(builtins, name)
        raise NameError(f"Name {name!r} is not defined in circuit function.")

    def _eval_expr(self, node: ast.AST) -> Any:
        if isinstance(node, ast.Constant):
            return node.value
        if isinstance(node, ast.Name):
            return self._lookup(node.id)
        if isinstance(node, ast.Attribute):
            return getattr(self._eval_expr(node.value), node.attr)
        if isinstance(node, ast.Subscript):
            val = self._eval_expr(node.value)
            idx = self._eval_expr(node.slice)
            if isinstance(val, sympy.Symbol):
                return sympy.Indexed(sympy.IndexedBase(val.name), idx)
            return val[idx]
        if isinstance(node, ast.Slice):
            lower = self._eval_expr(node.lower) if node.lower else None
            upper = self._eval_expr(node.upper) if node.upper else None
            step = self._eval_expr(node.step) if node.step else None
            return slice(lower, upper, step)
        if isinstance(node, ast.UnaryOp):
            return self._eval_unary(node)
        if isinstance(node, ast.BinOp):
            return self._eval_binop(node)
        if isinstance(node, ast.BoolOp):
            return self._eval_boolop(node)
        if isinstance(node, ast.Compare):
            return self._eval_compare(node)
        if isinstance(node, ast.Call):
            return self._eval_call(node)
        if isinstance(node, ast.List):
            return [self._eval_expr(elt) for elt in node.elts]
        if isinstance(node, ast.Tuple):
            return tuple(self._eval_expr(elt) for elt in node.elts)
        if isinstance(node, ast.Set):
            return {self._eval_expr(elt) for elt in node.elts}
        if isinstance(node, ast.Dict):
            return {
                self._eval_expr(k): self._eval_expr(v)
                for k, v in zip(node.keys, node.values)
                if k is not None
            }
        if isinstance(node, (ast.ListComp, ast.GeneratorExp)):
            return self._eval_comprehension(node.elt, node.generators)
        if isinstance(node, ast.IfExp):
            cond = self._eval_expr(node.test)
            if _is_symbolic(cond):
                raise ValueError(
                    "Ternary expressions cannot depend on symbolic runtime conditions; "
                    "use an `if / else` statement instead."
                )
            return self._eval_expr(node.body) if cond else self._eval_expr(node.orelse)
        raise NotImplementedError(f"Unsupported AST expression node: {type(node).__name__}")

    def _eval_unary(self, node: ast.UnaryOp) -> Any:
        operand = self._eval_expr(node.operand)
        if isinstance(node.op, ast.UAdd):
            return +operand
        if isinstance(node.op, ast.USub):
            return -operand
        if isinstance(node.op, (ast.Not, ast.Invert)):
            if _is_symbolic(operand):
                return sympy.Not(_to_sympy_expr(operand))
            return (not operand) if isinstance(node.op, ast.Not) else ~operand
        raise NotImplementedError(f"Unsupported unary operator: {type(node.op).__name__}")

    def _eval_binop(self, node: ast.BinOp) -> Any:
        left = self._eval_expr(node.left)
        right = self._eval_expr(node.right)
        if _is_symbolic(left) or _is_symbolic(right):
            if isinstance(node.op, ast.BitXor):
                return sympy.Mod(_to_sympy_expr(left) + _to_sympy_expr(right), 2)
            if isinstance(node.op, ast.BitAnd):
                return sympy.And(_to_sympy_expr(left), _to_sympy_expr(right))
            if isinstance(node.op, ast.BitOr):
                return sympy.Or(_to_sympy_expr(left), _to_sympy_expr(right))
        op_fn = _BIN_OPS.get(type(node.op))
        if op_fn is None:
            raise NotImplementedError(f"Unsupported binary operator: {type(node.op).__name__}")
        return op_fn(left, right)

    def _eval_boolop(self, node: ast.BoolOp) -> Any:
        vals = [self._eval_expr(v) for v in node.values]
        if any(_is_symbolic(v) for v in vals):
            sym_vals = [_to_sympy_expr(v) for v in vals]
            if isinstance(node.op, ast.And):
                return sympy.And(*sym_vals)
            if isinstance(node.op, ast.Or):
                return sympy.Or(*sym_vals)
        if isinstance(node.op, ast.And):
            return all(vals)
        if isinstance(node.op, ast.Or):
            return any(vals)
        raise NotImplementedError(f"Unsupported boolean operator: {type(node.op).__name__}")

    def _eval_compare(self, node: ast.Compare) -> Any:
        cur_left = self._eval_expr(node.left)
        comparisons: list[Any] = []
        sym_cmp_map: dict[type[ast.cmpop], Callable[[Any, Any], Any]] = {
            ast.Eq: sympy.Eq,
            ast.NotEq: sympy.Ne,
            ast.Lt: sympy.Lt,
            ast.LtE: sympy.Le,
            ast.Gt: sympy.Gt,
            ast.GtE: sympy.Ge,
        }
        py_cmp_map: dict[type[ast.cmpop], Callable[[Any, Any], bool]] = {
            ast.Eq: operator.eq,
            ast.NotEq: operator.ne,
            ast.Lt: operator.lt,
            ast.LtE: operator.le,
            ast.Gt: operator.gt,
            ast.GtE: operator.ge,
            ast.In: lambda a, b: a in b,
            ast.NotIn: lambda a, b: a not in b,
            ast.Is: operator.is_,
            ast.IsNot: operator.is_not,
        }
        for op, comp_node in zip(node.ops, node.comparators):
            right = self._eval_expr(comp_node)
            if _is_symbolic(cur_left) or _is_symbolic(right):
                fn = sym_cmp_map.get(type(op))
                if fn is None:
                    raise NotImplementedError(
                        f"Unsupported symbolic comparison: {type(op).__name__}"
                    )
                comparisons.append(fn(_to_sympy_expr(cur_left), _to_sympy_expr(right)))
            else:
                fn_py = py_cmp_map.get(type(op))
                if fn_py is None:
                    raise NotImplementedError(f"Unsupported comparison: {type(op).__name__}")
                comparisons.append(fn_py(cur_left, right))
            cur_left = right

        if len(comparisons) == 1:
            return comparisons[0]
        if any(_is_symbolic(c) for c in comparisons):
            return sympy.And(*[_to_sympy_expr(c) for c in comparisons])
        return all(comparisons)

    def _eval_call(self, node: ast.Call) -> Any:
        func = self._eval_expr(node.func)
        args: list[Any] = []
        for arg in node.args:
            if isinstance(arg, ast.Starred):
                args.extend(self._eval_expr(arg.value))
            else:
                args.append(self._eval_expr(arg))
        kwargs: dict[str, Any] = {}
        for kw in node.keywords:
            if kw.arg is None:
                kwargs.update(self._eval_expr(kw.value))
            else:
                kwargs[kw.arg] = self._eval_expr(kw.value)

        if isinstance(func, CompiledCircuitFunction):
            if func.inline:
                return func(*args, **kwargs)
            return func.call(*args, **kwargs)
        if isinstance(func, CircuitFunction):
            collapsed: list[Any] = []
            bound = dict(zip((p.name for p in func.function_params), args)) | kwargs
            for p in func.function_params:
                val = bound[p.name]
                if isinstance(val, _LINE_QUBIT_TYPES):
                    collapsed.append(val.x)
                elif isinstance(val, ops.VariableLineQid):
                    collapsed.append(val.x)
                else:
                    collapsed.append(val)
            return CallFunctionOperation(func, function_args=collapsed)
        return func(*args, **kwargs)

    def _eval_comprehension(self, elt: ast.AST, generators: list[ast.comprehension]) -> list[Any]:
        if not generators:
            return [self._eval_expr(elt)]
        gen = generators[0]
        iterable = self._eval_expr(gen.iter)
        results: list[Any] = []
        saved_env = dict(self.local_env)
        try:
            for item in iterable:
                self._bind_target(gen.target, item)
                if all(self._eval_expr(if_clause) for if_clause in gen.ifs):
                    results.extend(self._eval_comprehension(elt, generators[1:]))
        finally:
            self.local_env = saved_env
        return results

    def _bind_target(self, target: ast.AST, val: Any) -> None:
        if isinstance(target, ast.Name):
            self.local_env[target.id] = val
        elif isinstance(target, (ast.Tuple, ast.List)):
            vals = list(val)
            if len(vals) != len(target.elts):
                raise ValueError(
                    f"Cannot unpack {len(vals)} values into {len(target.elts)} targets."
                )
            for elt, v in zip(target.elts, vals):
                self._bind_target(elt, v)
        else:
            raise NotImplementedError(f"Unsupported assignment target: {type(target).__name__}")

    def _is_op_or_op_tree(self, val: Any) -> bool:
        if isinstance(val, (ops.Operation, Circuit, FrozenCircuit, Moment)):
            return True
        if isinstance(val, (list, tuple)) and val:
            return all(self._is_op_or_op_tree(x) for x in val)
        return False

    def compile_block(self, stmts: list[ast.stmt]) -> Circuit:
        builder = _BlockBuilder()
        for stmt in stmts:
            self._compile_stmt(stmt, builder)
        return builder.build()

    def _compile_stmt(self, stmt: ast.stmt, builder: _BlockBuilder) -> None:
        if isinstance(stmt, ast.Pass):
            return

        if isinstance(stmt, ast.Expr):
            if isinstance(stmt.value, ast.Constant) and isinstance(stmt.value.value, str):
                return
            if isinstance(stmt.value, (ast.Yield, ast.YieldFrom)):
                val = self._eval_expr(stmt.value.value) if stmt.value.value else None
                if val is not None:
                    builder.append_op(val)
                return
            val = self._eval_expr(stmt.value)
            if self._is_op_or_op_tree(val):
                builder.append_op(val)
            return

        if isinstance(stmt, ast.Return):
            if stmt.value is not None:
                val = self._eval_expr(stmt.value)
                if self._is_op_or_op_tree(val):
                    builder.append_op(val)
            return

        if isinstance(stmt, (ast.Assign, ast.AnnAssign)):
            self._compile_assign(stmt, builder)
            return

        if isinstance(stmt, ast.AugAssign):
            self._compile_aug_assign(stmt, builder)
            return

        if isinstance(stmt, ast.If):
            self._compile_if(stmt, builder)
            return

        if isinstance(stmt, ast.While):
            self._compile_while(stmt, builder)
            return

        if isinstance(stmt, ast.For):
            self._compile_for(stmt, builder)
            return

        if isinstance(stmt, ast.Match):
            # TODO: Support match/case once cirq.Switch is added to Cirq.
            raise NotImplementedError(
                "match/case statements are not yet supported; cirq.Switch will be supported "
                "in a future release."
            )

        raise NotImplementedError(
            f"Unsupported Python statement in circuit function: {type(stmt).__name__}"
        )

    def _compile_assign(self, stmt: ast.Assign | ast.AnnAssign, builder: _BlockBuilder) -> None:
        if isinstance(stmt, ast.AnnAssign):
            if stmt.value is None:
                if isinstance(stmt.target, ast.Name):
                    self.local_env[stmt.target.id] = sympy.Symbol(stmt.target.id)
                return
            targets: Sequence[ast.expr] = [stmt.target]
            rhs_node = stmt.value
        else:
            targets = stmt.targets
            rhs_node = stmt.value

        val = self._eval_expr(rhs_node)

        if len(targets) == 1 and isinstance(targets[0], ast.Name):
            var_name = targets[0].id
            if _is_measurement_op(val):
                gate = val.gate
                assert isinstance(gate, ops.MeasurementGate)
                has_explicit_key = isinstance(rhs_node, ast.Call) and any(
                    kw.arg == "key" for kw in rhs_node.keywords
                )
                if not has_explicit_key:
                    val = _rekey_measurement(val, var_name)
                    meas_key_name = var_name
                else:
                    meas_key_name = gate.key
                builder.append_op(val)
                self.local_env[var_name] = sympy.Symbol(meas_key_name)
                return

            if isinstance(val, (ops.Qid, ops.Gate, ops.Operation, Circuit, FrozenCircuit)) or (
                isinstance(val, (list, tuple))
                and val
                and all(isinstance(x, (ops.Qid, ops.Operation)) for x in val)
            ):
                self.local_env[var_name] = val
                return

            if isinstance(val, bool):
                self.local_env[var_name] = val
                return

            if isinstance(val, (int, float, complex, sympy.Basic)):
                target_sym = sympy.Symbol(var_name)
                builder.append_op(ops.SetVariable(target_sym, _to_sympy_expr(val)))
                self.local_env[var_name] = target_sym
                return

        for t in targets:
            self._bind_target(t, val)

    def _compile_aug_assign(self, stmt: ast.AugAssign, builder: _BlockBuilder) -> None:
        if not isinstance(stmt.target, ast.Name):
            raise NotImplementedError("Augmented assignment only supports simple variable names.")
        var_name = stmt.target.id
        current_val = self.local_env.get(var_name, sympy.Symbol(var_name))
        rhs_val = self._eval_expr(stmt.value)
        op_fn = _BIN_OPS.get(type(stmt.op))
        if op_fn is None:
            raise NotImplementedError(
                f"Unsupported augmented assignment operator: {type(stmt.op).__name__}"
            )
        if isinstance(stmt.op, ast.BitXor) and (_is_symbolic(current_val) or _is_symbolic(rhs_val)):
            new_expr: Any = sympy.Mod(_to_sympy_expr(current_val) + _to_sympy_expr(rhs_val), 2)
        else:
            new_expr = op_fn(current_val, rhs_val)
        target_sym = sympy.Symbol(var_name)
        builder.append_op(ops.SetVariable(target_sym, _to_sympy_expr(new_expr)))
        self.local_env[var_name] = target_sym

    def _compile_if(self, stmt: ast.If, builder: _BlockBuilder) -> None:
        cond = self._eval_expr(stmt.test)
        if not _is_symbolic(cond) and isinstance(cond, bool):
            branch = stmt.body if cond else stmt.orelse
            for s in branch:
                self._compile_stmt(s, builder)
            return

        true_circuit = self.compile_block(stmt.body)
        if len(true_circuit) > 0:
            builder.append_op(ops.If(cond, true_circuit))

        if stmt.orelse:
            false_circuit = self.compile_block(stmt.orelse)
            if len(false_circuit) > 0:
                builder.append_op(ops.If(sympy.Not(_to_sympy_expr(cond)), false_circuit))

    def _compile_while(self, stmt: ast.While, builder: _BlockBuilder) -> None:
        for child in ast.walk(stmt):
            if isinstance(child, (ast.Assign, ast.AugAssign)):
                targets = [child.target] if isinstance(child, ast.AugAssign) else child.targets
                for t in targets:
                    if isinstance(t, ast.Name) and t.id not in self.local_env:
                        self.local_env[t.id] = sympy.Symbol(t.id)

        cond = self._eval_expr(stmt.test)
        body_circuit = self.compile_block(stmt.body)
        if len(body_circuit) > 0:
            builder.append_op(ops.While(cond, body_circuit))

    def _compile_for(self, stmt: ast.For, builder: _BlockBuilder) -> None:
        """Compiles an `ast.For` loop using three-mode lowering.

        Modes (attempted in priority order):
            1. **Compact repetition (`CircuitOperation`)**: If iterating over
               `range(N)` (`start == 0`, `step == 1`) and the loop variable is never
               referenced in `stmt.body`, compile the body once and wrap it in
               `CircuitOperation(body.freeze(), repetitions=N)`.
            2. **Hardware counter loop (`SetVariable` + `While`)**: If iterating over
               `range(start, stop, step)` and the loop variable is not used to index
               a concrete Python collection (or bounds are symbolic), bind the loop
               variable to a `sympy.Symbol`, initialize it with `SetVariable`, and
               emit a `While` loop that increments it each iteration. If compiling
               the body raises because a concrete Python `int` is required (e.g.
               `cirq.LineQubit.range(k + 1)`), roll back `local_env` and fall
               through to Mode 3.
            3. **Static compile-time unrolling**: Evaluate `stmt.iter` in Python
               (e.g. `for q in qubits:`) and unroll `stmt.body` once per element.
        """
        # Modes 1 & 2 apply only to `for <name> in range(...)` loops.
        if (
            isinstance(stmt.target, ast.Name)
            and isinstance(stmt.iter, ast.Call)
            and isinstance(stmt.iter.func, ast.Name)
            and stmt.iter.func.id == "range"
        ):
            var_name = stmt.target.id
            range_args = [self._eval_expr(a) for a in stmt.iter.args]
            if len(range_args) == 1:
                start, stop, step = 0, range_args[0], 1
            elif len(range_args) == 2:
                start, stop, step = range_args[0], range_args[1], 1
            elif len(range_args) == 3:
                start, stop, step = range_args[0], range_args[1], range_args[2]
            else:
                raise ValueError("range() expects 1 to 3 arguments.")

            used_names = {
                child.id
                for child in ast.walk(ast.Module(body=stmt.body, type_ignores=[]))
                if isinstance(child, ast.Name)
            }
            # Subscripting a Python list/tuple (e.g. `qs[i]`) requires a concrete int,
            # whereas subscripting a SymPy Symbol (e.g. `m[i]`) is symbolic.
            used_in_subscript = any(
                isinstance(child, ast.Subscript)
                and not (
                    isinstance(child.value, ast.Name)
                    and isinstance(self.local_env.get(child.value.id), sympy.Symbol)
                )
                and any(isinstance(n, ast.Name) and n.id == var_name for n in ast.walk(child.slice))
                for child in ast.walk(ast.Module(body=stmt.body, type_ignores=[]))
            )

            # Mode 1: Unused loop index -> CircuitOperation(repetitions=stop).
            if var_name not in used_names and start == 0 and step == 1:
                body_circuit = self.compile_block(stmt.body)
                if len(body_circuit) > 0:
                    builder.append_op(CircuitOperation(body_circuit.freeze(), repetitions=stop))
                return

            # Mode 2: Try lowering to SetVariable + While hardware loop.
            if not used_in_subscript or any(_is_symbolic(x) for x in (start, stop, step)):
                saved_env = dict(self.local_env)
                try:
                    loop_sym = sympy.Symbol(var_name)
                    self.local_env[var_name] = loop_sym
                    body_circuit = self.compile_block(stmt.body)
                    step_op = ops.SetVariable(loop_sym, loop_sym + _to_sympy_expr(step))
                    body_circuit.append(Moment(step_op))
                    cond = (
                        sympy.Gt(loop_sym, _to_sympy_expr(stop))
                        if (isinstance(step, (int, float)) and step < 0)
                        else sympy.Lt(loop_sym, _to_sympy_expr(stop))
                    )
                    builder.append_op(ops.SetVariable(loop_sym, _to_sympy_expr(start)))
                    builder.append_op(ops.While(cond, body_circuit))
                    return
                except Exception:
                    # Body required a concrete Python int; restore scope and unroll.
                    self.local_env = saved_env

        # Mode 3: Static Python unrolling over the evaluated iterable.
        iterable = self._eval_expr(stmt.iter)
        for item in iterable:
            self._bind_target(stmt.target, item)
            for s in stmt.body:
                self._compile_stmt(s, builder)


class CompiledCircuitFunction(CircuitFunction):
    """A `cirq.CircuitFunction` compiled from a Python function via `@cirq.circuit_function`.

    Calling a `CompiledCircuitFunction` at the top level resolves qubits and parameters
    and returns a `cirq.FrozenCircuit`. Calling it inside another `@cirq.circuit_function`
    (or via `.call(...)`) produces a `cirq.CallFunctionOperation`.

    When any parameter is annotated as a sequence of qubits (e.g., `list[cirq.LineQubit]`),
    the function is specialized and cached on demand for each concrete sequence length.
    """

    def __init__(
        self,
        name: str,
        circuit: cirq.AbstractCircuit,
        function_params: Sequence[sympy.Symbol] | None = None,
        *,
        param_specs: Sequence[
            _ParamSpec | tuple[str, _ParamKind | str, Sequence[sympy.Symbol]]
        ] = (),
        defaults: Mapping[str, Any] | None = None,
        inline: bool = False,
        specialize_fn: Callable[[tuple[int, ...]], CompiledCircuitFunction] | None = None,
    ) -> None:
        """Initializes a `CompiledCircuitFunction`.

        Args:
            name: The name of the circuit function.
            circuit: The compiled template circuit (empty when `specialize_fn` is set,
                in which case concrete circuits are compiled per sequence length).
            function_params: Ordered `sympy.Symbol` parameters exposed by the underlying
                `cirq.CircuitFunction`.
            param_specs: Metadata describing how each Python parameter maps to one or
                more `function_params` symbols (e.g. a `GridQubit` maps to `(row, col)`).
            defaults: Mapping from Python parameter names to default values.
            inline: If True, nested calls from other `@cirq.circuit_function`s inline
                the circuit instead of emitting a `cirq.CallFunctionOperation`.
            specialize_fn: Optional callback used when the function has sequence-typed
                qubit parameters (e.g. `list[cirq.LineQubit]`). Given a tuple of concrete
                sequence lengths `(n_0, n_1, ...)`, it compiles and returns a concrete
                `CompiledCircuitFunction` specialized for those lengths, which is cached
                in `self._specializations`.
        """
        super().__init__(name=name, circuit=circuit, function_params=function_params)
        self._param_specs = tuple(
            s if isinstance(s, _ParamSpec) else _ParamSpec(s[0], _ParamKind(s[1]), tuple(s[2]))
            for s in param_specs
        )
        self._defaults = dict(defaults or {})
        self._inline = inline
        self._specialize_fn = specialize_fn
        # Cache of specialized CompiledCircuitFunctions keyed by sequence parameter lengths.
        self._specializations: dict[tuple[int, ...], CompiledCircuitFunction] = {}
        self._seq_param_indices = tuple(
            i
            for i, s in enumerate(self._param_specs)
            if s.kind in (_ParamKind.LINE_QUBIT_SEQ, _ParamKind.GRID_QUBIT_SEQ)
        )

    def _value_equality_values_(self) -> Any:
        return (
            self._name,
            self._circuit,
            self._function_params,
            self._param_specs,
            tuple(sorted(self._defaults.items())),
            self._inline,
        )

    def _json_dict_(self) -> dict[str, Any]:
        return {
            "name": self._name,
            "circuit": self._circuit,
            "function_params": self._function_params,
            "param_specs": [[s.name, s.kind.value, list(s.symbols)] for s in self._param_specs],
            "defaults": list(self._defaults.items()),
            "inline": self._inline,
        }

    @classmethod
    def _from_json_dict_(
        cls,
        name: str,
        circuit: cirq.FrozenCircuit,
        function_params: Sequence[sympy.Symbol],
        param_specs: Sequence[tuple[str, str, Sequence[sympy.Symbol]]] = (),
        defaults: Sequence[tuple[str, Any]] = (),
        inline: bool = False,
        **kwargs: Any,
    ) -> CompiledCircuitFunction:
        return cls(
            name=name,
            circuit=circuit,
            function_params=function_params,
            param_specs=[(n, _ParamKind(k), tuple(syms)) for n, k, syms in param_specs],
            defaults=dict(defaults),
            inline=inline,
        )

    def __repr__(self) -> str:
        param_items = ", ".join(_compat.proper_repr(p) for p in self._function_params)
        spec_strs: list[str] = []
        for s in self._param_specs:
            syms = ", ".join(_compat.proper_repr(sym) for sym in s.symbols)
            tuple_str = f"({syms},)" if len(s.symbols) == 1 else f"({syms})"
            spec_strs.append(f"({s.name!r}, {s.kind.value!r}, {tuple_str})")
        spec_items = ", ".join(spec_strs)
        return (
            f"cirq.CompiledCircuitFunction("
            f"name={self._name!r}, "
            f"circuit={self._circuit!r}, "
            f"function_params=[{param_items}], "
            f"param_specs=[{spec_items}], "
            f"defaults={_compat.proper_repr(self._defaults)}, "
            f"inline={self._inline!r}"
            f")"
        )

    @property
    def inline(self) -> bool:
        """Whether calls from other decorated functions should inline the circuit."""
        return self._inline

    def specialize(self, *lengths: int) -> CompiledCircuitFunction:
        """Returns a `CompiledCircuitFunction` specialized for the given sequence lengths."""
        if not self._seq_param_indices:
            if lengths:
                raise ValueError(
                    f"CircuitFunction {self.name} has no sequence parameters to specialize."
                )
            return self
        if len(lengths) != len(self._seq_param_indices):
            raise ValueError(
                f"CircuitFunction {self.name} expects {len(self._seq_param_indices)} "
                f"sequence length(s), got {len(lengths)}."
            )
        assert self._specialize_fn is not None
        if lengths not in self._specializations:
            self._specializations[lengths] = self._specialize_fn(lengths)
        return self._specializations[lengths]

    def _bind_arguments(self, *args: Any, **kwargs: Any) -> dict[str, Any]:
        if len(args) > len(self._param_specs):
            raise TypeError(
                f"CircuitFunction {self.name} takes at most {len(self._param_specs)} "
                f"argument(s) but received {len(args)} positional arguments."
            )
        positional_names = {s.name for s in self._param_specs[: len(args)]}
        expected_names = {s.name for s in self._param_specs}

        duplicates = positional_names & kwargs.keys()
        if duplicates:
            names = ", ".join(sorted(duplicates))
            raise TypeError(
                f"CircuitFunction {self.name} called with duplicate parameters: {names}."
            )
        unrecognized = kwargs.keys() - expected_names
        if unrecognized:
            names = ", ".join(sorted(unrecognized))
            raise TypeError(
                f"CircuitFunction {self.name} called with unrecognized keyword arguments: {names}."
            )

        bound = dict(self._defaults)
        bound.update(zip((s.name for s in self._param_specs), args))
        bound.update(kwargs)

        missing = [s.name for s in self._param_specs if s.name not in bound]
        if missing:
            raise TypeError(
                f"CircuitFunction {self.name} missing required argument(s): {', '.join(missing)}."
            )
        return bound

    def _resolve_target_and_args(
        self, *args: Any, **kwargs: Any
    ) -> tuple[CompiledCircuitFunction, tuple[Any, ...]]:
        bound = self._bind_arguments(*args, **kwargs)
        target = self
        if self._seq_param_indices:
            lengths: list[int] = []
            for idx in self._seq_param_indices:
                spec = self._param_specs[idx]
                val = bound[spec.name]
                if not isinstance(val, Sequence) or isinstance(val, (str, bytes)):
                    raise TypeError(
                        f"Expected a sequence of qubits for parameter {spec.name!r}, "
                        f"got {type(val).__name__}."
                    )
                lengths.append(len(val))
            target = self.specialize(*lengths)

        collapsed: list[Any] = []
        for spec in target._param_specs:
            collapsed.extend(_collapse_arg(spec, bound[spec.name]))
        return target, tuple(collapsed)

    def call(self, *args: Any, **kwargs: Any) -> CallFunctionOperation:
        """Creates a `cirq.CallFunctionOperation` invoking this function with bound arguments."""
        target, collapsed = self._resolve_target_and_args(*args, **kwargs)
        return CallFunctionOperation(target, function_args=collapsed)

    def __call__(self, *args: Any, **kwargs: Any) -> FrozenCircuit:
        """Resolves the circuit function with the given qubit and parameter arguments."""
        target, collapsed = self._resolve_target_and_args(*args, **kwargs)
        return CircuitFunction.__call__(target, *collapsed)


def _classify_param_kind(param_name: str, annotation: Any, func_name: str) -> _ParamKind:
    if annotation is inspect.Parameter.empty:
        raise TypeError(
            f"Parameter {param_name!r} in circuit_function {func_name!r} must have a type "
            f"annotation."
        )
    if isinstance(annotation, type) and issubclass(annotation, _LINE_QUBIT_TYPES):
        return _ParamKind.LINE_QUBIT
    if isinstance(annotation, type) and issubclass(annotation, _GRID_QUBIT_TYPES):
        return _ParamKind.GRID_QUBIT

    origin = get_origin(annotation)
    if origin in _SEQUENCE_ORIGINS:
        args = get_args(annotation)
        elem = args[0] if args else None
        if isinstance(elem, type) and issubclass(elem, _LINE_QUBIT_TYPES):
            return _ParamKind.LINE_QUBIT_SEQ
        if isinstance(elem, type) and issubclass(elem, _GRID_QUBIT_TYPES):
            return _ParamKind.GRID_QUBIT_SEQ

    if annotation in _SCALAR_ANNOTATION_TYPES or (
        isinstance(annotation, type) and issubclass(annotation, _SCALAR_ANNOTATION_TYPES)
    ):
        return _ParamKind.SCALAR
    raise TypeError(
        f"Unsupported type annotation {annotation!r} for parameter {param_name!r} in "
        f"circuit_function {func_name!r}. Use cirq.LineQubit, cirq.GridQubit, a sequence "
        f"thereof, or a scalar/SymPy type."
    )


def _make_placeholder(
    param_name: str, kind: _ParamKind, seq_len: int = 0
) -> tuple[_ParamSpec, Any]:
    match kind:
        case _ParamKind.LINE_QUBIT:
            sym = sympy.Symbol(param_name)
            return _ParamSpec(param_name, kind, (sym,)), ops.VariableLineQid(sym)
        case _ParamKind.GRID_QUBIT:
            row_sym = sympy.Symbol(f"{param_name}_row")
            col_sym = sympy.Symbol(f"{param_name}_col")
            return (
                _ParamSpec(param_name, kind, (row_sym, col_sym)),
                ops.VariableGridQid(row_sym, col_sym),
            )
        case _ParamKind.LINE_QUBIT_SEQ:
            syms: list[sympy.Symbol] = []
            qids: list[ops.VariableLineQid] = []
            for i in range(seq_len):
                s = sympy.Symbol(f"{param_name}_{i}")
                syms.append(s)
                qids.append(ops.VariableLineQid(s))
            return _ParamSpec(param_name, kind, tuple(syms)), tuple(qids)
        case _ParamKind.GRID_QUBIT_SEQ:
            syms_g: list[sympy.Symbol] = []
            qids_g: list[ops.VariableGridQid] = []
            for i in range(seq_len):
                r = sympy.Symbol(f"{param_name}_{i}_row")
                c = sympy.Symbol(f"{param_name}_{i}_col")
                syms_g.extend((r, c))
                qids_g.append(ops.VariableGridQid(r, c))
            return _ParamSpec(param_name, kind, tuple(syms_g)), tuple(qids_g)
        case _ParamKind.SCALAR:
            sym = sympy.Symbol(param_name)
            return _ParamSpec(param_name, kind, (sym,)), sym


@overload
def circuit_function(func: Callable[..., Any]) -> CompiledCircuitFunction: ...


@overload
def circuit_function(
    func: None = None, *, name: str | None = None, inline: bool = False
) -> Callable[[Callable[..., Any]], CompiledCircuitFunction]: ...


def circuit_function(
    func: Callable[..., Any] | None = None, *, name: str | None = None, inline: bool = False
) -> CompiledCircuitFunction | Callable[[Callable[..., Any]], CompiledCircuitFunction]:
    """Decorator that compiles a Python function into a `CompiledCircuitFunction`.

    Every formal parameter of `func` must be annotated with `cirq.LineQubit` (or
    `cirq.LineQid`), `cirq.GridQubit` (or `cirq.GridQid`), a sequence of those
    (e.g. `list[cirq.LineQubit]`, `Sequence[cirq.GridQubit]`), or a scalar/SymPy
    type (`int`, `float`, `complex`, `bool`, `sympy.Symbol`, `sympy.Expr`,
    `sympy.Basic`).

    Args:
        func: The Python function to compile.
        name: Optional override for the `CircuitFunction` name (defaults to `func.__name__`).
        inline: If True, calling this function inside another `@cirq.circuit_function` will
            inline its operations instead of emitting a `cirq.CallFunctionOperation`.

    Returns:
        A `CompiledCircuitFunction` instance (subclass of `cirq.CircuitFunction`).
    """

    def decorator(py_func: Callable[..., Any]) -> CompiledCircuitFunction:
        # 1. Extract and parse the Python function's AST.
        source = textwrap.dedent(inspect.getsource(py_func))
        tree = ast.parse(source)
        func_defs = [node for node in tree.body if isinstance(node, ast.FunctionDef)]
        if not func_defs:
            raise ValueError(f"Could not find FunctionDef in source of {py_func!r}.")
        func_def = func_defs[0]

        # 2. Capture module globals and any enclosing closure variables.
        global_env = dict(py_func.__globals__)
        if py_func.__closure__:
            for cell_name, cell in zip(py_func.__code__.co_freevars, py_func.__closure__):
                try:
                    global_env[cell_name] = cell.cell_contents
                except ValueError:  # pragma: no cover
                    pass

        # 3. Resolve type annotations and classify every formal parameter.
        sig = inspect.signature(py_func)
        type_hints = get_type_hints(py_func, globalns=global_env, localns=global_env)

        param_kinds: list[tuple[str, _ParamKind]] = []
        defaults: dict[str, Any] = {}
        for p_name, sig_param in sig.parameters.items():
            if sig_param.default is not inspect.Parameter.empty:
                defaults[p_name] = sig_param.default
            annotation = type_hints.get(p_name, inspect.Parameter.empty)
            kind = _classify_param_kind(p_name, annotation, py_func.__name__)
            param_kinds.append((p_name, kind))

        func_name = name or py_func.__name__
        has_seq = any(
            kind in (_ParamKind.LINE_QUBIT_SEQ, _ParamKind.GRID_QUBIT_SEQ)
            for _, kind in param_kinds
        )

        # 4. Build a compiler callback for a concrete tuple of sequence lengths.
        def compile_for_lengths(lengths: tuple[int, ...]) -> CompiledCircuitFunction:
            local_env: dict[str, Any] = {}
            function_params: list[sympy.Symbol] = []
            param_specs: list[_ParamSpec] = []
            len_iter = iter(lengths)
            for p_name, kind in param_kinds:
                seq_len = (
                    next(len_iter)
                    if kind in (_ParamKind.LINE_QUBIT_SEQ, _ParamKind.GRID_QUBIT_SEQ)
                    else 0
                )
                spec, placeholder = _make_placeholder(p_name, kind, seq_len=seq_len)
                param_specs.append(spec)
                function_params.extend(spec.symbols)
                local_env[p_name] = placeholder

            compiler = _ASTCircuitCompiler(global_env=global_env, local_env=local_env)
            compiled_circuit = compiler.compile_block(func_def.body)
            specialized_name = (
                f"{func_name}_{'_'.join(str(n) for n in lengths)}" if lengths else func_name
            )
            return CompiledCircuitFunction(
                name=specialized_name,
                circuit=compiled_circuit,
                function_params=function_params,
                param_specs=param_specs,
                defaults=defaults,
                inline=inline,
            )

        # 5. Compile eagerly if all parameter shapes are fixed; otherwise defer to specialize().
        if not has_seq:
            return compile_for_lengths(())

        placeholder_specs = [_ParamSpec(p_name, kind, ()) for p_name, kind in param_kinds]
        return CompiledCircuitFunction(
            name=func_name,
            circuit=Circuit(),
            function_params=(),
            param_specs=placeholder_specs,
            defaults=defaults,
            inline=inline,
            specialize_fn=compile_for_lengths,
        )

    if func is not None:
        return decorator(func)
    return decorator

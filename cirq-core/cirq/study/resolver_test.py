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

"""Tests for parameter resolvers."""

from __future__ import annotations

import dataclasses
import fractions
import re
from typing import Any

import numpy as np
import pytest
import sympy

import cirq


def test_symbol() -> None:
    x = cirq.symbol("x")
    assert isinstance(x, sympy.Symbol)
    assert str(x) == "x"


@pytest.mark.parametrize(
    'val',
    [
        None,
        3.2,
        np.float32(3.2),
        1,
        np.int32(45),
        np.float64(6.3),
        np.int32(2),
        np.complex64(1j),
        np.complex128(2j),
        1j,
        fractions.Fraction(3, 2),
    ],
)
def test_value_of_pass_through_types(val) -> None:
    _assert_consistent_resolution(val, val)


@pytest.mark.parametrize(
    'val,resolved',
    [(sympy.pi, np.pi), (sympy.S.NegativeOne, -1), (sympy.S.Half, 0.5), (sympy.S.One, 1)],
)
def test_value_of_transformed_types(val, resolved) -> None:
    _assert_consistent_resolution(val, resolved)


@pytest.mark.parametrize('val,resolved', [(sympy.I, 1j)])
def test_value_of_substituted_types(val, resolved) -> None:
    _assert_consistent_resolution(val, resolved)


def _assert_consistent_resolution(v, resolved):
    """Asserts that parameter resolution works consistently.

    The ParamResolver.value_of method can resolve any SymPy expression -
    subclasses of sympy.Basic. In the generic case, it calls `sympy.Basic.subs`
    to substitute symbols with values specified in a dict, which is known to be
    very slow. Instead value_of defines a pass-through shortcut for known
    numeric types. For a given value `v` it is asserted that value_of resolves
    it to `resolved`, with the exact type of `resolved`.`subs_called` indicates
    whether it is expected to have `subs` called or not during the resolution.

    Args:
        v: the value to resolve
        resolved: the expected resolution result

    Raises:
        AssertionError in case resolution assertion fail.
    """

    class SubsAwareSymbol(sympy.Symbol):
        """A Symbol that registers a call to its `subs` method."""

        def __init__(self, sym: str):
            self.called = False
            self.symbol = sympy.Symbol(sym)

        # note: super().subs() doesn't resolve based on the param_dict properly
        # for some reason, that's why a delegate (self.symbol) is used instead
        def subs(self, *args, **kwargs):  # pragma: no cover
            self.called = True
            return self.symbol.subs(*args, **kwargs)

    r = cirq.ParamResolver({'a': v})

    # symbol based resolution
    s = SubsAwareSymbol('a')
    assert r.value_of(s) == resolved, f"expected {resolved}, got {r.value_of(s)}"
    assert r[s] == resolved, f"expected {resolved}, got {r.value_of(s)}"
    assert not s.called, f"For pass-through type {type(v)} sympy.subs shouldn't have been called."
    assert isinstance(
        r.value_of(s), type(resolved)
    ), f"expected {type(resolved)} got {type(r.value_of(s))}"

    # string based resolution (which in turn uses symbol based resolution)
    assert r.value_of('a') == resolved, f"expected {resolved}, got {r.value_of('a')}"
    assert isinstance(
        r.value_of('a'), type(resolved)
    ), f"expected {type(resolved)} got {type(r.value_of('a'))}"

    # value based resolution
    assert r.value_of(v) == resolved, f"expected {resolved}, got {r.value_of(v)}"
    assert isinstance(
        r.value_of(v), type(resolved)
    ), f"expected {type(resolved)} got {type(r.value_of(v))}"


def test_value_of_strings() -> None:
    assert cirq.ParamResolver().value_of('x') == sympy.Symbol('x')


def test_value_of_calculations() -> None:
    assert not bool(cirq.ParamResolver())

    r = cirq.ParamResolver({'a': 0.5, 'b': 0.1, 'c': 1 + 1j})
    assert bool(r)

    assert r.value_of(2 * sympy.pi) == 2 * np.pi
    assert r.value_of(4 ** sympy.Symbol('a') + sympy.Symbol('b') * 10) == 3
    assert r.value_of(sympy.I * sympy.pi) == np.pi * 1j
    assert r.value_of(sympy.Symbol('a') * 3) == 1.5
    assert r.value_of(sympy.Symbol('b') / 0.1 - sympy.Symbol('a')) == 0.5


def test_resolve_integer_division() -> None:
    r = cirq.ParamResolver({'a': 1, 'b': 2})
    resolved = r.value_of(sympy.Symbol('a') / sympy.Symbol('b'))
    assert resolved == 0.5


def test_resolve_symbol_division() -> None:
    B = sympy.Symbol('B')
    r = cirq.ParamResolver({'a': 1, 'b': B})
    resolved = r.value_of(sympy.Symbol('a') / sympy.Symbol('b'))
    assert resolved == sympy.core.power.Pow(B, -1)


def test_param_dict() -> None:
    r = cirq.ParamResolver({'a': 0.5, 'b': 0.1})
    r2 = cirq.ParamResolver(r)
    assert r2 is r
    assert r.param_dict == {'a': 0.5, 'b': 0.1}


def test_param_dict_iter() -> None:
    r = cirq.ParamResolver({'a': 0.5, 'b': 0.1})
    assert list(r) == ['a', 'b']
    assert [r.value_of(key) for key in r] == [0.5, 0.1]
    assert list(r) == ['a', 'b']


def test_formulas_in_param_dict() -> None:
    """Tests that formula keys are rejected in a `param_dict`."""
    a = sympy.Symbol('a')
    b = sympy.Symbol('b')
    c = sympy.Symbol('c')
    e = sympy.Symbol('e')
    with pytest.raises(TypeError, match='formula'):
        _ = cirq.ParamResolver({a: b + 1, b: 2, b + c: 101, 'd': 2 * e})


def test_recursive_evaluation() -> None:
    a = sympy.Symbol('a')
    b = sympy.Symbol('b')
    c = sympy.Symbol('c')
    d = sympy.Symbol('d')
    e = sympy.Symbol('e')
    r = cirq.ParamResolver({a: a, b: e + 2, c: b + d, d: a + 3, e: 0})

    # sympy.Basic.subs evaluates in alphabetical order.
    assert c.subs(r.param_dict) == b + a + 3

    assert r.value_of(a) == a
    assert sympy.Eq(r.value_of(b), 2)
    assert sympy.Eq(r.value_of(c), a + 5)
    assert sympy.Eq(r.value_of(d), a + 3)
    assert sympy.Eq(r.value_of(e), 0)


def test_resolution_of_unknown_formulas() -> None:
    a = sympy.Symbol('a')
    b = sympy.Symbol('b')

    r = cirq.ParamResolver({a: b - 2})
    assert r.value_of(sympy.sin(a), recursive=False) == sympy.sin(b - 2)


@pytest.mark.parametrize('expr_str', ['exec("assert False")', '[1]'])
def test_does_not_eval_param_dict_keys(expr_str: str) -> None:
    a = sympy.Symbol('a')
    r = cirq.ParamResolver({a: sympy.pi / 4, expr_str: 0})
    with pytest.warns(UserWarning, match=f"Casting param_dict key.*{re.escape(expr_str)}"):
        resolved = r.value_of(sympy.sin(a), recursive=False)
    assert np.allclose(resolved, np.sqrt(0.5))


@pytest.mark.parametrize('expr_str', ['exec("assert False")', '[1]'])
def test_does_not_eval_param_dict_vals(expr_str: str) -> None:
    a = sympy.Symbol('a')
    r = cirq.ParamResolver({a: expr_str})
    with pytest.warns(UserWarning, match=f"Casting param_dict value.*{re.escape(expr_str)}"):
        resolved = r.value_of(sympy.sin(a), recursive=False)
    assert isinstance(resolved, sympy.Expr)


def test_unbound_recursion_halted() -> None:
    a = sympy.Symbol('a')
    b = sympy.Symbol('b')
    c = sympy.Symbol('c')

    # Non-recursive resolution ignores loops
    r = cirq.ParamResolver({a: b, b: a})
    assert r.value_of(a, recursive=False) == b
    assert r.value_of(r.value_of(a, recursive=False), recursive=False) == a

    # Self-definition is OK (this is a terminal symbol)
    r = cirq.ParamResolver({a: a})
    assert r.value_of(a) == a

    r = cirq.ParamResolver({a: a + 1})
    with pytest.raises(RecursionError):
        _ = r.value_of(a)

    r = cirq.ParamResolver({a: b, b: a})
    with pytest.raises(RecursionError):
        _ = r.value_of(a)

    r = cirq.ParamResolver({a: b, b: c, c: b})
    with pytest.raises(RecursionError):
        _ = r.value_of(a)

    r = cirq.ParamResolver({a: b + c, b: 1, c: a})
    with pytest.raises(RecursionError):
        _ = r.value_of(a)


def test_resolve_unknown_type() -> None:
    a = sympy.Symbol('a')
    b = sympy.Symbol('b')
    r = cirq.ParamResolver({a: b})
    assert r.value_of(cirq.X) == cirq.X


def test_custom_resolved_value() -> None:
    class Foo:
        def _resolved_value_(self):
            return self

    class Baz:
        def _resolved_value_(self):
            return 'Baz'

    foo = Foo()
    baz = Baz()

    a = sympy.Symbol('a')
    b = sympy.Symbol('c')
    r = cirq.ParamResolver({a: foo, b: baz})
    assert r.value_of(a) is foo
    assert r.value_of(b) == 'Baz'


def test_custom_value_not_implemented() -> None:
    class BarImplicit:
        pass

    class BarExplicit:
        def _resolved_value_(self):
            return NotImplemented

    for cls in [BarImplicit, BarExplicit]:
        b = sympy.Symbol('b')
        bar = cls()
        r = cirq.ParamResolver({b: bar})
        assert r.value_of(b) == b


def test_compose() -> None:
    """Tests that cirq.resolve_parameters on a ParamResolver composes."""
    a = sympy.Symbol('a')
    b = sympy.Symbol('b')
    c = sympy.Symbol('c')
    d = sympy.Symbol('d')
    r1 = cirq.ParamResolver({a: b})
    r2 = cirq.ParamResolver({b: c + d})
    r3 = cirq.ParamResolver({c: 12})

    r12 = cirq.resolve_parameters(r1, r2)
    assert r12.value_of('a') == c + d

    r23 = cirq.resolve_parameters(r2, r3)
    assert sympy.Eq(r23.value_of('b'), 12 + d)

    r123 = cirq.resolve_parameters(r12, r3)
    assert sympy.Eq(r123.value_of('a'), 12 + d)

    r13 = cirq.resolve_parameters(r1, r3)
    assert r13.value_of('a') == b


@pytest.mark.parametrize(
    'p1, p2, p3',
    [
        ({'a': 1}, {}, {}),
        ({}, {'a': 1}, {}),
        ({}, {}, {'a': 1}),
        ({'a': 'b'}, {}, {'b': 'c'}),
        ({'a': 'b'}, {'c': 'd'}, {'b': 'c'}),
        ({'a': 'b'}, {'c': 'a'}, {'b': 'd'}),
        ({'a': 'b'}, {'c': 'd', 'd': 1}, {'d': 2}),
        ({'a': 'b'}, {'c': 'd', 'd': 'a'}, {'b': 2}),
    ],
)
@pytest.mark.parametrize('resolve_fn', [cirq.resolve_parameters, cirq.resolve_parameters_once])
def test_compose_associative(p1, p2, p3, resolve_fn) -> None:
    r1, r2, r3 = [
        cirq.ParamResolver(
            {sympy.Symbol(k): (sympy.Symbol(v) if isinstance(v, str) else v) for k, v in pd.items()}
        )
        for pd in [p1, p2, p3]
    ]
    assert sympy.Eq(
        resolve_fn(r1, resolve_fn(r2, r3)).param_dict, resolve_fn(resolve_fn(r1, r2), r3).param_dict
    )


def test_equals() -> None:
    et = cirq.testing.EqualsTester()
    et.add_equality_group(
        cirq.ParamResolver(),
        cirq.ParamResolver(None),
        cirq.ParamResolver({}),
        cirq.ParamResolver(cirq.ParamResolver({})),
    )
    et.make_equality_group(lambda: cirq.ParamResolver({'a': 0.0}))
    et.add_equality_group(cirq.ParamResolver({'a': 0.1}))
    et.add_equality_group(cirq.ParamResolver({'a': 0.0, 'b': 0.1}))
    et.add_equality_group(cirq.ParamResolver({'a': 0.3, 'b': 0.1}))
    et.add_equality_group(cirq.ParamResolver({'b': 0.1}))
    et.add_equality_group(cirq.ParamResolver({'c': 0.1}))


def test_repr() -> None:
    cirq.testing.assert_equivalent_repr(cirq.ParamResolver())
    cirq.testing.assert_equivalent_repr(cirq.ParamResolver({'a': 2.0}))
    cirq.testing.assert_equivalent_repr(cirq.ParamResolver({'a': sympy.Symbol('a')}))
    cirq.testing.assert_equivalent_repr(
        cirq.ParamResolver({sympy.Symbol('a'): sympy.Symbol('b') + 1})
    )


def test_abstract_param_resolver_cannot_instantiate() -> None:
    with pytest.raises(TypeError, match='abstract'):
        # pylint: disable=abstract-class-instantiated
        _ = cirq.AbstractParamResolver()  # type: ignore[abstract]

    class MissingGet(cirq.AbstractParamResolver):
        @property
        def param_dict(self) -> cirq.ParamMappingType:
            return {}  # pragma: no cover

    class MissingParamDict(cirq.AbstractParamResolver):
        def _get(self, key: str | sympy.Symbol, default: Any = None) -> Any:
            return default  # pragma: no cover

    with pytest.raises(TypeError, match='_get'):
        # pylint: disable=abstract-class-instantiated
        _ = MissingGet()  # type: ignore[abstract]

    with pytest.raises(TypeError, match='param_dict'):
        # pylint: disable=abstract-class-instantiated
        _ = MissingParamDict()  # type: ignore[abstract]


def test_custom_abstract_param_resolver_does_not_materialize_param_dict() -> None:
    @dataclasses.dataclass(frozen=True)
    class LazyResolver(cirq.AbstractParamResolver):
        values: tuple[tuple[str, Any], ...]

        @property
        def param_dict(self) -> cirq.ParamMappingType:
            raise AssertionError('param_dict should not be accessed')  # pragma: no cover

        def _get(self, key: str | sympy.Symbol, default: Any = None) -> Any:
            name = key.name if isinstance(key, sympy.Symbol) else key
            for k, v in self.values:
                if k == name:
                    return v
            return default

    a, b, c = sympy.symbols('a b c')
    r = LazyResolver((('a', 0.5), ('b', a + 1), ('c', sympy.Symbol('b') * 2)))

    # Scalar, symbol, arithmetic, recursive, and non-recursive SymPy resolution
    # must work without accessing param_dict or mutating the frozen resolver.
    assert r.value_of(2.5) == 2.5
    assert r.value_of('a') == 0.5
    assert r.value_of(a) == 0.5
    assert r.value_of('missing') == sympy.Symbol('missing')
    assert r.value_of(b, recursive=False) == a + 1
    assert r.value_of(b, recursive=True) == 1.5
    assert r.value_of(c, recursive=True) == 3.0
    assert r.value_of(a**2 + b * 2) == 3.25
    assert r.value_of(sympy.sin(a), recursive=False) == pytest.approx(np.sin(0.5))
    assert r.value_of(sympy.sin(b), recursive=True) == pytest.approx(np.sin(1.5))
    assert r.value_of(sympy.sin(sympy.Symbol('x') + a), recursive=False) == sympy.sin(
        sympy.Symbol('x') + 0.5
    )

    # Resolving circuits, gates, and CircuitOperation must not touch param_dict.
    q = cirq.LineQubit(0)
    sub = cirq.FrozenCircuit(cirq.X(q) ** a)
    circuit = cirq.Circuit(cirq.Y(q) ** b, cirq.CircuitOperation(sub).with_params({a: c}))
    resolved = cirq.resolve_parameters(circuit, r)
    assert resolved == cirq.Circuit(
        cirq.Y(q) ** 1.5, cirq.CircuitOperation(sub).with_params({a: 3.0})
    )

    # Non-identifier string values in custom resolver subs warn safely.
    r_str = LazyResolver((('a', 'b'), ('x', '[1]')))
    assert r_str.value_of(sympy.sin(a), recursive=False) == sympy.sin(b)
    with pytest.warns(UserWarning, match=r'Casting param_dict value.*\[1\]'):
        resolved_str = r_str.value_of(sympy.sin(sympy.Symbol('x')), recursive=False)
    assert isinstance(resolved_str, sympy.Expr)

    # Cycle detection works on frozen custom resolvers.
    r_cycle = LazyResolver((('a', b + c), ('b', 1), ('c', a)))
    with pytest.raises(RecursionError, match='indirectly contains itself'):
        _ = r_cycle.value_of(a)

    # Self-mapping terminates cleanly.
    r_self = LazyResolver((('a', a),))
    assert r_self.value_of(a) == a


def test_custom_abstract_param_resolver_interop() -> None:
    class DictBackedCustomResolver(cirq.AbstractParamResolver):
        def __init__(self, data: dict[str, Any]) -> None:
            self._data = data

        @property
        def param_dict(self) -> cirq.ParamMappingType:
            return self._data

        def _get(self, key: str | sympy.Symbol, default: Any = None) -> Any:
            name = key.name if isinstance(key, sympy.Symbol) else key
            return self._data.get(name, default)

    custom = DictBackedCustomResolver({'a': 0.5, 'b': 1.0})
    wrapped = cirq.ParamResolver(custom)
    assert isinstance(wrapped, cirq.ParamResolver)
    assert wrapped.param_dict == {'a': 0.5, 'b': 1.0}

    # Composing a concrete ParamResolver with a custom AbstractParamResolver.
    r1 = cirq.ParamResolver({'x': sympy.Symbol('a') + 1})
    composed = cirq.resolve_parameters(r1, custom)
    assert composed.value_of('x') == 1.5
    assert composed.value_of('b') == 1.0


def test_param_resolver_get() -> None:
    a = sympy.Symbol('a')
    r = cirq.ParamResolver({a: 1.5, 'b': 2.5})
    assert r._get('a') == 1.5
    assert r._get(a) == 1.5
    assert r._get('b') == 2.5
    assert r._get(sympy.Symbol('b')) == 2.5
    assert r._get('missing', -1) == -1
    assert r._get(sympy.Symbol('missing')) is None


def test_resolves_params_protocol_without_inheritance() -> None:
    class StandaloneResolver:
        """Implements `cirq.ResolvesParams` structurally (no base class or registration)."""

        def __init__(self, data: dict[str, float]) -> None:
            self._data = data
            self.param_dict_calls = 0

        @property
        def param_dict(self) -> cirq.ParamMappingType:
            self.param_dict_calls += 1
            return self._data

        def value_of(
            self, value: cirq.TParamKey | cirq.TParamValComplex, recursive: bool = True
        ) -> cirq.TParamValComplex:
            if isinstance(value, sympy.Symbol):
                return self._data.get(value.name, value)
            if isinstance(value, str):
                return self._data.get(value, sympy.Symbol(value))
            return value  # pragma: no cover

    standalone = StandaloneResolver({'t': 0.25, 'u': 0.5})
    ext: cirq.ResolvesParams = standalone
    assert not isinstance(ext, cirq.AbstractParamResolver)
    assert not isinstance(ext, cirq.ParamResolver)
    assert ext.value_of('t') == 0.25

    # Resolving gates, circuits, and CircuitOperations must work without accessing param_dict.
    q = cirq.LineQubit(0)
    t, u = sympy.symbols('t u')
    sub = cirq.FrozenCircuit(cirq.X(q) ** t)
    circuit = cirq.Circuit(cirq.X(q) ** t, cirq.CircuitOperation(sub).with_params({t: u}))
    resolved = cirq.resolve_parameters(circuit, ext)
    assert resolved == cirq.Circuit(
        cirq.X(q) ** 0.25, cirq.CircuitOperation(sub).with_params({t: 0.5})
    )
    assert standalone.param_dict_calls == 0

    # Converting to ParamResolver and composing with ParamResolver both work via param_dict.
    wrapped = cirq.ParamResolver(ext)
    assert isinstance(wrapped, cirq.ParamResolver)
    assert wrapped.param_dict == {'t': 0.25, 'u': 0.5}
    assert standalone.param_dict_calls == 1

    composed = cirq.resolve_parameters(cirq.ParamResolver({'a': t}), ext)
    assert composed.value_of('a') == 0.25
    assert composed.value_of('u') == 0.5

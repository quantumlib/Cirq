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

"""Resolves ParameterValues to assigned values."""

from __future__ import annotations

import abc
import numbers
import warnings
from collections.abc import Iterator, Mapping
from typing import Any, cast, Protocol, TYPE_CHECKING, Union

import numpy as np
import sympy
from sympy.core import numbers as sympy_numbers

from cirq._compat import proper_repr
from cirq._doc import document

if TYPE_CHECKING:
    import cirq


ParamDictType = dict['cirq.TParamKey', 'cirq.TParamValComplex']
ParamMappingType = Mapping['cirq.TParamKey', 'cirq.TParamValComplex']
document(ParamDictType, """Dictionary from symbols to values.""")
document(ParamMappingType, """Immutable map from symbols to values.""")

ParamResolverOrSimilarType = Union['cirq.ResolvesParams', ParamMappingType, None]
document(
    ParamResolverOrSimilarType, """Something that can be used to turn parameters into values."""
)

# Used to mark values that are not found in a dict.
_NOT_FOUND = object()

# Used to mark values that are being resolved recursively to detect loops.
_RECURSION_FLAG = object()


def symbol(name: str) -> sympy.Symbol:
    """Creates a SymPy Symbol for use in sweeps.

    We export this from cirq to allow constructing basic parametrizable objects
    without additional imports beyond cirq itself.
    """
    return sympy.Symbol(name)


class ResolvesParams(Protocol):
    """Protocol for objects that resolve parameters to values.

    This minimal structural interface is what `_resolve_parameters_` methods
    expect. Types do not need to inherit from `AbstractParamResolver` or
    `ParamResolver` to implement this protocol (for example, resolvers
    implemented in native extension modules only need to expose `param_dict`
    and `value_of`).
    """

    @property
    def param_dict(self) -> ParamMappingType:
        """A mapping from parameter keys (`str` or `sympy.Symbol`) to assigned values."""

    def value_of(
        self, value: cirq.TParamKey | cirq.TParamValComplex, recursive: bool = True
    ) -> cirq.TParamValComplex:
        """Attempt to resolve a parameter to its assigned value."""


class AbstractParamResolver(abc.ABC):
    """Abstract base class for Python implementations of `ResolvesParams`.

    A parameter is a variable whose value has not been determined.
    An `AbstractParamResolver` is a convenience base class for implementing
    `ResolvesParams` in Python.

    Subclasses must implement `param_dict` and `_get`. The concrete `value_of`
    method delegates symbol lookups to `_get` so that custom implementations
    do not need to materialize `param_dict` during parameter resolution.
    """

    @property
    @abc.abstractmethod
    def param_dict(self) -> ParamMappingType:
        """A mapping from parameter keys (`str` or `sympy.Symbol`) to assigned values."""

    @abc.abstractmethod
    def _get(self, key: str | sympy.Symbol, default: Any = None) -> Any:
        """Looks up the raw assigned value for a parameter name or symbol.

        This internal method is used by `value_of` so that subclasses can
        resolve individual parameters without materializing `param_dict`.

        Args:
            key: The parameter name (`str`) or `sympy.Symbol` to look up.
            default: The value to return if `key` is not present.

        Returns:
            The assigned value for `key`, or `default` if not present.
        """

    def value_of(
        self, value: cirq.TParamKey | cirq.TParamValComplex, recursive: bool = True
    ) -> cirq.TParamValComplex:
        """Attempt to resolve a parameter to its assigned value.

        Scalars are returned without modification.  Strings are resolved via
        the parameter mapping with exact match only.  Otherwise, strings
        are considered to be sympy.Symbols with the name as the input string.

        A sympy.Symbol is first checked for exact match in the parameter
        mapping. Otherwise, it is treated as a sympy.Basic.

        A sympy.Basic is resolved using sympy substitution.

        Note that passing a formula to this resolver can be slow due to the
        underlying SymPy library.  For circuits relying on quick performance,
        it is recommended that all formulas are flattened before-hand using
        cirq.flatten or other means so that formula resolution is avoided.
        If unable to resolve a sympy.Symbol, returns it unchanged.
        If unable to resolve a name, returns a sympy.Symbol with that name.

        Args:
            value: The parameter to try to resolve.
            recursive: Whether to recursively evaluate formulas.

        Returns:
            The value of the parameter as resolved by this resolver.

        Raises:
            RecursionError: If the resolver detects a loop in recursive
                resolution.
            sympy.SympifyError: If the resulting value cannot be interpreted.
        """
        return self._value_of(value, recursive, None)

    def _value_of(
        self,
        value: cirq.TParamKey | cirq.TParamValComplex,
        recursive: bool,
        eval_map: dict[cirq.TParamKey, Any] | None,
    ) -> cirq.TParamValComplex:
        # Handle string or symbol
        original_value = value
        if isinstance(value, sympy.Symbol):
            value = value.name
        if isinstance(value, str):
            param_value = self._get(value, _NOT_FOUND)
            if isinstance(param_value, float):
                return param_value
            if param_value is _NOT_FOUND:
                # Symbol or string cannot be resolved if not in param dict; return as symbol.
                return sympy.Symbol(value)
            v = _resolve_value(param_value)
            if v is not NotImplemented:
                return v
            if isinstance(param_value, str):
                param_value = sympy.Symbol(param_value)
            elif not isinstance(param_value, sympy.Basic):
                return original_value
            if recursive:
                param_value = self._value_of_recursive(value, eval_map)
            return param_value

        # Input is a pass through type, no resolution needed: return early
        v = _resolve_value(value)
        if v is not NotImplemented:
            return v

        if not isinstance(value, sympy.Basic):
            # No known way to resolve this variable, return unchanged.
            return value

        # The following resolves common SymPy expressions
        # If SymPy did its job and wasn't slower than molasses,
        # we wouldn't need the following block.
        if isinstance(value, sympy.Float):
            return float(value)
        if isinstance(value, sympy.Add):
            summation = self._value_of(value.args[0], recursive, eval_map)
            for addend in value.args[1:]:
                summation += self._value_of(addend, recursive, eval_map)
            return summation
        if isinstance(value, sympy.Mul):
            product = self._value_of(value.args[0], recursive, eval_map)
            for factor in value.args[1:]:
                product *= self._value_of(factor, recursive, eval_map)
            return product
        if isinstance(value, sympy.Pow) and len(value.args) == 2:
            base = self._value_of(value.args[0], recursive, eval_map)
            exponent = self._value_of(value.args[1], recursive, eval_map)
            # Casts because NumPy can handle expressions (by delegating to __pow__), but does
            # not have signature that will support this.
            if isinstance(base, numbers.Number):
                return np.float_power(cast(complex, base), cast(complex, exponent))
            return np.power(cast(complex, base), cast(complex, exponent))

        # Input is either a SymPy formula or the mapping resolves to a
        # formula.  Use SymPy to resolve the value.
        # Note that sympy.subs() is slow, so we want to avoid this and
        # only use it for cases that require complicated resolution.
        if not recursive:
            # Resolves one step at a time. For example:
            # a.subs({a: b, b: c}) == b
            #
            # Note that a sympy.SympifyError here likely means
            # that one of the expressions was not parsable by SymPy
            # (such as a function returning NotImplemented)
            v = value.subs(self._get_safe_subs(value), simultaneous=True)

            if v.free_symbols:
                return v
            elif sympy.im(v):
                # Technically, this should not return complex, but changing
                # type signature to complex would cause many cascading issues
                return complex(v)
            else:
                return float(v)

        return self._value_of_recursive(value, eval_map)

    def _get_safe_subs(self, value: sympy.Basic) -> ParamDictType:
        safe: ParamDictType = {}
        for sym in value.free_symbols:
            if isinstance(sym, sympy.Symbol):
                val = self._get(sym.name, _NOT_FOUND)
                if val is not _NOT_FOUND:
                    if isinstance(val, str):
                        if not val.isidentifier():
                            warnings.warn(f'Casting param_dict value {val!r} to Symbol')
                        val = sympy.Symbol(val)
                    safe[sym] = val
        return safe

    def _value_of_recursive(
        self, value: cirq.TParamKey, eval_map: dict[cirq.TParamKey, Any] | None = None
    ) -> cirq.TParamValComplex:
        # Recursive parameter resolution. We can safely assume that value is a
        # single symbol, since combinations are handled earlier in the method.
        if eval_map is None:
            eval_map = {}
        if value in eval_map:
            v = eval_map[value]
            if v is _RECURSION_FLAG:
                raise RecursionError(f'Evaluation of {value} indirectly contains itself.')
            return v

        # There isn't a full evaluation for 'value' yet. Until it's ready,
        # map value to _RECURSION_FLAG to identify loops in component evaluation.
        eval_map[value] = _RECURSION_FLAG

        v = self._value_of(value, recursive=False, eval_map=None)
        if v == value or (isinstance(v, sympy.Symbol) and v.name == value):
            eval_map[value] = v
        else:
            eval_map[value] = self._value_of(v, recursive=True, eval_map=eval_map)
        return eval_map[value]


class ParamResolver(AbstractParamResolver):
    """Resolves parameters to actual values.

    A parameter is a variable whose value has not been determined.
    A ParamResolver is an object that can be used to assign values for these
    variables.

    ParamResolvers are hashable; their param_dict must not be mutated.

    Attributes:
        param_dict: A dictionary from the ParameterValue key (str) to its
            assigned value.

    Raises:
        TypeError if formulas are passed as keys.
    """

    def __new__(cls, param_dict: cirq.ParamResolverOrSimilarType = None):
        if isinstance(param_dict, ParamResolver):
            return param_dict
        return super().__new__(cls)

    def __init__(self, param_dict: cirq.ParamResolverOrSimilarType = None) -> None:
        if hasattr(self, '_param_dict'):
            return  # Already initialized. Got wrapped as part of the __new__.

        self._param_hash: int | None = None
        if callable(getattr(param_dict, 'value_of', None)):
            param_dict = cast(ResolvesParams, param_dict).param_dict
        self._param_dict = cast(ParamDictType, {} if param_dict is None else param_dict)
        self._param_dict_with_str_keys = self._param_dict
        # This is passed to sympy's subs(), which calls eval() on its
        # arguments. It is initialized the first time that we need it.
        self._safe_param_dict: ParamDictType | None = None
        generate_str_keys = False
        for key in self._param_dict:
            if isinstance(key, sympy.Expr):
                if isinstance(key, sympy.Symbol):
                    generate_str_keys = True
                else:
                    raise TypeError(f'ParamResolver keys cannot be (non-symbol) formulas ({key})')
        if generate_str_keys:
            # Remake dictionary with string keys for faster access
            self._param_dict_with_str_keys = {
                (key.name if isinstance(key, sympy.Symbol) else key): value
                for key, value in self._param_dict.items()
            }
        self._deep_eval_map: dict[cirq.TParamKey, Any] = {}

    @property
    def param_dict(self) -> ParamMappingType:
        return self._param_dict

    def _get(self, key: str | sympy.Symbol, default: Any = None) -> Any:
        if isinstance(key, sympy.Symbol):
            key = key.name
        return self._param_dict_with_str_keys.get(key, default)

    def _get_safe_subs(self, value: sympy.Basic) -> ParamDictType:
        if self._safe_param_dict is None:
            self._safe_param_dict = _make_safe_dict(self._param_dict)
        return self._safe_param_dict

    def _value_of_recursive(
        self, value: cirq.TParamKey, eval_map: dict[cirq.TParamKey, Any] | None = None
    ) -> cirq.TParamValComplex:
        return super()._value_of_recursive(
            value, self._deep_eval_map if eval_map is None else eval_map
        )

    def _resolve_parameters_(self, resolver: ResolvesParams, recursive: bool) -> ParamResolver:
        new_dict: dict[cirq.TParamKey, float | str | sympy.Symbol | sympy.Expr] = {
            k: k for k in resolver.param_dict
        }
        new_dict.update({k: self.value_of(k, recursive) for k in self})
        new_dict.update({k: resolver.value_of(v, recursive) for k, v in new_dict.items()})
        if recursive and self._param_dict:
            new_resolver = ParamResolver(cast(ParamDictType, new_dict))
            # Resolve down to single-step mappings.
            return ParamResolver()._resolve_parameters_(new_resolver, recursive=True)
        return ParamResolver(cast(ParamDictType, new_dict))

    def __iter__(self) -> Iterator[str | sympy.Expr]:
        return iter(self._param_dict)

    def __bool__(self) -> bool:
        return bool(self._param_dict)

    def __getitem__(self, key: cirq.TParamKey | cirq.TParamValComplex) -> cirq.TParamValComplex:
        return self.value_of(key)

    def __hash__(self) -> int:
        if self._param_hash is None:
            self._param_hash = hash(frozenset(self._param_dict.items()))
        return self._param_hash

    def __getstate__(self) -> dict[str, Any]:
        # clear cached hash value when pickling, see #6674
        state = self.__dict__
        if state["_param_hash"] is not None:
            state = state.copy()
            state["_param_hash"] = None
        return state

    def __eq__(self, other):
        if not isinstance(other, ParamResolver):
            return NotImplemented
        return self._param_dict == other._param_dict

    def __ne__(self, other):
        return not self == other

    def __repr__(self) -> str:
        param_dict_repr = (
            '{'
            + ', '.join(f'{proper_repr(k)}: {proper_repr(v)}' for k, v in self._param_dict.items())
            + '}'
        )
        return f'cirq.ParamResolver({param_dict_repr})'

    def _json_dict_(self) -> dict[str, Any]:
        return {
            # JSON requires mappings to have keys of basic types.
            'param_dict': list(self._param_dict.items())
        }

    @classmethod
    def _from_json_dict_(cls, param_dict, **kwargs):
        return cls(dict(param_dict))


def _resolve_value(val: Any) -> Any:
    if isinstance(val, float) or val is None:
        return val
    if isinstance(val, numbers.Number) and not isinstance(val, sympy.Basic):
        return val
    if isinstance(val, sympy_numbers.IntegerConstant):
        return val.p
    if isinstance(val, sympy_numbers.RationalConstant):
        return val.p / val.q
    if val is sympy.pi:
        return np.pi

    getter = getattr(val, '_resolved_value_', None)
    result = NotImplemented if getter is None else getter()
    return result


def _make_safe_dict(unsafe_dict: ParamDictType) -> ParamDictType:
    safe = {}
    for key, val in unsafe_dict.items():
        if isinstance(key, str):
            if not key.isidentifier():
                warnings.warn(f'Casting param_dict key {key!r} to Symbol')
            key = sympy.Symbol(key)
        if isinstance(val, str):
            if not val.isidentifier():
                warnings.warn(f'Casting param_dict value {val!r} to Symbol')
            val = sympy.Symbol(val)
        safe[key] = val
    return safe

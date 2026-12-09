# Copyright 2020 The Cirq Developers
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

from __future__ import annotations

import pathlib
import types

import pytest

from cirq.testing.json import ModuleJsonTestSpec, spec_for


def test_module_missing_json_test_data() -> None:
    with pytest.raises(ValueError, match="json_test_data"):
        spec_for('cirq.testing.test_data.test_module_missing_json_test_data')


def test_module_missing_testspec() -> None:
    with pytest.raises(ValueError, match="TestSpec"):
        spec_for('cirq.testing.test_data.test_module_missing_testspec')


def test_missing_module() -> None:
    with pytest.raises(ModuleNotFoundError):
        spec_for('non_existent')


def test_find_classes_skips_type_checking() -> None:
    class PublicClass:
        pass

    mod = types.ModuleType('fake_pkg')
    setattr(mod, 'TYPE_CHECKING', False)
    setattr(mod, 'PublicClass', PublicClass)
    setattr(mod, 'PUBLIC_SINGLETON', 1)
    setattr(mod, '_PRIVATE', 2)

    spec = ModuleJsonTestSpec(
        name='fake_pkg',
        packages=[mod],
        test_data_path=pathlib.Path('.'),
        not_yet_serializable=[],
        should_not_be_serialized=[],
        resolver_cache={},
        deprecated={},
    )
    assert spec.find_classes_that_should_serialize() == {
        ('PublicClass', PublicClass),
        ('PUBLIC_SINGLETON', int),
    }

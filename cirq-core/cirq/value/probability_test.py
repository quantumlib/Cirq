# Copyright 2019 The Cirq Developers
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

import numpy as np
import pytest

import cirq


@pytest.mark.parametrize('p', [0.0, 0.1, 0.6, 1.0])
def test_validate_probability_valid(p) -> None:
    assert p == cirq.validate_probability(p, 'p')


@pytest.mark.parametrize('p', [-0.1, 1.1])
def test_validate_probability_invalid(p) -> None:
    with pytest.raises(ValueError, match='p'):
        cirq.validate_probability(p, 'p')


@pytest.mark.parametrize(
    'state_vector, expected',
    [
        (np.array([1, 0, 0, 0], dtype=np.complex64), [1.0, 0.0, 0.0, 0.0]),
        (np.array([1, 1], dtype=np.complex64) / np.sqrt(2), [0.5, 0.5]),
        (np.array([1, 0, 0, 1], dtype=np.complex64) / np.sqrt(2), [0.5, 0.0, 0.0, 0.5]),
        (np.array([1, 1, 1, 1], dtype=np.complex64) / 2, [0.25, 0.25, 0.25, 0.25]),
        (np.array([0.6, 0.8j], dtype=np.complex64), [0.36, 0.64]),
    ],
)
def test_state_vector_to_probabilities_known_values(state_vector, expected) -> None:
    np.testing.assert_allclose(
        cirq.state_vector_to_probabilities(state_vector), expected, atol=1e-6
    )


@pytest.mark.parametrize(
    'state_vector',
    [
        np.array([1, 0], dtype=np.complex64),
        np.array([1, 1], dtype=np.complex64) / np.sqrt(2),
        np.array([0.6, 0.8j], dtype=np.complex64),
        np.array([1, 1, 1, 1], dtype=np.complex64) / 2,
    ],
)
def test_state_vector_to_probabilities_is_valid_distribution(state_vector) -> None:
    probabilities = cirq.state_vector_to_probabilities(state_vector)
    assert np.isrealobj(probabilities)
    assert np.all(probabilities >= 0)
    np.testing.assert_allclose(np.sum(probabilities), 1.0, atol=1e-6)
    assert len(probabilities) == len(state_vector)

# pylint: disable=wrong-or-nonexistent-copyright-notice
"""Functions for JSON serialization and de-serialization for classes in Contrib."""

from __future__ import annotations

import functools

from cirq.protocols.json_serialization import _register_resolver, ObjectFactory


@functools.cache
def _class_resolver_dictionary() -> dict[str, ObjectFactory]:
    from cirq.contrib.acquaintance import SwapPermutationGate
    from cirq.contrib.bayesian_network import BayesianNetworkGate
    from cirq.contrib.noise_models import (
        DampedReadoutNoiseModel,
        DepolarizingNoiseModel,
        DepolarizingWithDampedReadoutNoiseModel,
        DepolarizingWithReadoutNoiseModel,
        ReadoutNoiseModel,
    )
    from cirq.contrib.quantum_volume import QuantumVolumeResult

    classes = [
        BayesianNetworkGate,
        QuantumVolumeResult,
        SwapPermutationGate,
        DepolarizingNoiseModel,
        ReadoutNoiseModel,
        DampedReadoutNoiseModel,
        DepolarizingWithReadoutNoiseModel,
        DepolarizingWithDampedReadoutNoiseModel,
    ]
    return {cls.__name__: cls for cls in classes}


_register_resolver(_class_resolver_dictionary)

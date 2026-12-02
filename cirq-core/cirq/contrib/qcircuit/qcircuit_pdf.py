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

from __future__ import annotations

import errno
import os
from typing import TYPE_CHECKING

from pylatex import Document, NoEscape, Package

from cirq import _compat
from cirq.contrib.qcircuit.qcircuit_diagram import circuit_to_latex_using_qcircuit
from cirq.contrib.qcircuit.qcircuit_diagram_info import (
    _DEPRECATION_DEADLINE,
    _DEPRECATION_FIX_MSG,
    _DEPRECATION_MATCH,
)

if TYPE_CHECKING:
    import cirq


@_compat.deprecated(deadline=_DEPRECATION_DEADLINE, fix=_DEPRECATION_FIX_MSG)
def circuit_to_pdf_using_qcircuit_via_tex(
    circuit: cirq.Circuit,
    filepath: str,
    pdf_kwargs=None,
    qcircuit_kwargs=None,
    clean_ext=('dvi', 'ps'),
    documentclass='article',
) -> None:
    """Compiles the QCircuit-based LaTeX diagram of the given circuit.

    Args:
        circuit: The circuit to produce a PDF of.
        filepath: Where to output the pdf.
        pdf_kwargs: The arguments to pass to generate_pdf.
        qcircuit_kwargs: The arguments to pass to
            circuit_to_latex_using_qcircuit.
        clean_ext: The file extensions to clean up after compilation. By
            default, latexmk is used with the '-pdfps' flag, which produces
            intermediary dvi and ps files.
        documentclass: The documentclass of the LaTeX file.

    Raises:
        OSError, IOError: If cleanup fails.
    """
    pdf_kwargs = {
        'compiler': 'latexmk',
        'compiler_args': ['-pdfps'],
        **({} if pdf_kwargs is None else pdf_kwargs),
    }
    qcircuit_kwargs = {} if qcircuit_kwargs is None else qcircuit_kwargs
    with _compat.block_overlapping_deprecation(_DEPRECATION_MATCH):
        tex = circuit_to_latex_using_qcircuit(circuit, **qcircuit_kwargs)
    doc = Document(documentclass=documentclass, document_options='dvips')
    doc.packages.append(Package('amsmath'))
    doc.packages.append(Package('qcircuit'))
    doc.preamble.append(Package('inputenc', options=['utf8']))
    doc.append(NoEscape(tex))
    doc.generate_pdf(filepath, **pdf_kwargs)
    for ext in clean_ext:
        try:
            os.remove(filepath + '.' + ext)
        except (OSError, IOError) as e:
            if e.errno != errno.ENOENT:
                raise  # pragma: nocover

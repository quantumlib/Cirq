# Google devices

This section describes the devices in Cirq for Google hardware devices and their usage.
Since quantum hardware is an active area of research, hardware specifications and best
practices are constantly evolving in an attempt to continuously improve performance.
While this information should be a solid base for beginning your quantum application,
please work with your Google sponsor to obtain the latest information on devices that
you plan to use.

## General limitations

Qubits on Google devices are laid out in a grid structure. Connectivity is limited to
adjacent qubits, either horizontally or vertically.

Measurement takes much longer than other gates. By default, most processors
are configured for terminal measurement in the final moment of a circuit;
check with your Google sponsor or the device specification if your circuit
requires mid-circuit measurement.

Most devices have a limited set of gates that can be applied. Gates not in that set
must be decomposed into an equivalent circuit using gates within the set.
See below for those restrictions.

There are some limitations to the total circuit length due to hardware limitations.
Several factors can influence this limit, but this can be estimated at about 40 microseconds
of total circuit run-time. Circuits that exceed this limit will return a
"Program too long" error code.


### Moment structure

The hardware will attempt to run your circuit as it exists in Cirq to the
extent possible.  The device will respect the moment structure of your circuit
and will execute successive moments in a serial fashion.

The main exception is that identity gates (`cirq.I`) and virtual Z gates
(such as `cirq.Z` and `cirq.ZPowGate`, including `cirq.Z ** 0`; see below) do
not perform physical hardware pulses. If a moment contains only these virtual
gates, it adds zero duration to the circuit. By contrast, zero-angle microwave
gates (such as `cirq.X ** 0`) and `cirq.CZ ** 0` (on processors supporting
`cirq.CZPowGate`) retain their full gate duration by default unless tagged with
`cirq_google.CompressDurationTag()`.

For example, this circuit will execute the two gates in parallel:

```python
cirq.Circuit(
    cirq.Moment(cirq.X(cirq.GridQubit(4, 4)), cirq.X(cirq.GridQubit(4, 5)))
)
```

This circuit will execute the two gates in serial:


```python
cirq.Circuit(
    cirq.Moment(cirq.X(cirq.GridQubit(4, 4))),
    cirq.Moment(cirq.X(cirq.GridQubit(4, 5))),
)
```

Lastly, this circuit will only execute one physical gate, since the first gate
is virtual and its moment adds zero duration:

```python
cirq.Circuit(
    cirq.Moment(cirq.Z(cirq.GridQubit(4, 4))),
    cirq.Moment(cirq.X(cirq.GridQubit(4, 5))),
)
```

The duration of a moment is the time of its longest gate.  For example,
if a moment has gates of duration 12ns, 25ns, and 32ns, the entire moment
will take 32ns.  Qubits executing the shorter gates will idle during the rest
of the time.  To minimize the duration of the circuit, it is best to align
gates of the same duration together when possible.  See the
[best practices](./best_practices.ipynb) for more details.

## Device Parameter Sweeps

Certain device parameters can be changed for the duration of
a circuit in order to support hardware parameter sweeps.  For instance,
frequencies, amplitudes, and various other parameters can be modified
in order to find optimal values or explore the parameter space.

These parameter names are generally not public, so you will need to
work with a Google sponsor or resident in order to access the proper
key names.  These parameters are specified as lists of strings representing
a path from the device config's folder (or the "sample folder").

These keys can be swept like any other symbol using the
`cirq_google.study.DeviceParameter` variable.  For instance, the
following code will sweep qubit (4,8)'s pi amplitude from 0.0 to 1.0
in 0.02 increments.


```python
descriptor = cirq_google.study.DeviceParameter(["q4_8", "piAmp"])
sweep = cirq.Linspace("q4_8.piAmp", 0, 1, 51, metadata=descriptor)
```

Any `DeviceParameter` keys that are set to a single value using a `cirq.Points`
object will change that value for all circuits run.

If units are required, they should be specified as a string (such as 'MHz')
using the `units` argument of the `DeviceParameter`.

## Gates supported

The following lists the gates supported by Google devices.
Please note that gate durations are subject to change as hardware is
updated and modified, so please refer to the
[device specification](./specification.md)
to get up-to-date information on supported gates and durations for
specific processors.

In addition, please note that all gates will have variations and
errors that vary from device to device and from qubit to qubit.
This can include both incoherent as well as coherent error.

Note: gate durations are subject to change based on device or
configuration.  To get gates durations for a specific device, see the
[Device specification](./specification.md#gate-durations) page.  Also
note that some gates (such as Z gates or FSim gates) have multiple
variations that can have different durations.

### One qubit gates

Google devices support arbitrary one-qubit gates of any rotation.
The full complement of these rotations can be accessed by using the
`cirq.PhasedXZGate`.  More restrictive one-qubit gates, such as
the Pauli gates `cirq.X`, `cirq.Y`, `cirq.Z`, as well as the
gate `cirq.PhasedXPowGate` can also be natively executed.
One qubit rotations have a duration of 25 ns on most Google devices.

#### Virtual Z gates

Rotation around the Z axis is not a hardware operation on its own.
Instead, the hardware compiler tracks Z phase rotations in software,
propagating them forward through the circuit by adjusting the phase of
subsequent microwave pulses (and swapping phases across swap-like gates such as
`cirq_google.SYC`).  This compilation is handled automatically for you.  Adding
a virtual Z gate does not add duration to the circuit, though it may modify how
subsequent gates are applied.

What this means is that `cirq.Z` and `cirq.ZPowGate` gates have zero duration
on the device, and moments containing only virtual Z gates add no execution
time.  Even when accumulated virtual Z phases reach a non-commuting gate such
as `cirq.ISWAP ** 0.5`, those gates already include pre-gate physical Z
phase-matching pulses that absorb the tracked phases, so adding virtual Z gates
still does not add duration to the circuit.

#### Physical Z gates

While most applications prefer shorter circuit durations and virtual Z gates,
Google hardware also supports applying physical Z gates that use a calibrated
frequency-detuning pulse on the qubit.

Attach an instance of `cirq_google.PhysicalZTag()` to request a physical Z
pulse on a Z gate (or on the trailing Z component of a `cirq.PhasedXZGate`,
`cirq.HPowGate`, or `cirq.ops.SingleQubitCliffordGate`), or to force physical Z
phase matching instead of virtual Z phase matching on a two-qubit entangling
gate such as `cirq.CZ`, `cirq.CZPowGate`, or `cirq_google.SYC`:

```python
cirq.Z(cirq.GridQubit(5, 5)).with_tags(cirq_google.PhysicalZTag())
cirq.CZ(cirq.GridQubit(5, 5), cirq.GridQubit(5, 6)).with_tags(
    cirq_google.PhysicalZTag()
)
```

Physical Z gates typically have a duration of 20–22 ns depending on the
processor (check the [device specification](./specification.md#gate-durations)
for exact durations).

### Two Qubit Gates

Google devices provide several options for two-qubit gates.
The availability of these gates is controlled by the gateset
parameter that is used.

Note that current hardware gates are noisy and not homogeneous
across the device.  Unitaries provided below are for the ideal case.
Real unitaries applied to the qubit may vary from qubit to qubit
and may drift over time.

#### Sycamore Gate

The hardware provides a gate known as the Sycamore gate that can
be accessed using `cirq_google.SYC`.  This gate is equivalent to
an FSimGate(π/2, π/6).  That is, it performs an iSWAP-like swap and a
controlled phase rotation of the |11⟩ state.

The unitary of this gate, which can also be found via the `cirq.unitary`
function, is:

$$
\left[
\begin{matrix}
1 & 0 & 0 & 0 \\
0 & 0 & -i & 0 \\
0 & -i & 0 & 0 \\
0 & 0 & 0 & e^{-i \frac{\pi}{6}}
\end{matrix}
\right]
$$

This gate has a duration of 12ns. Because `SYC` has swap angle π/2, virtual Z
rotations pass through it by swapping between the two qubits, so phase
matching is performed virtually by default (unless tagged with
`cirq_google.PhysicalZTag()`).

#### Willow Gate

The hardware provides a gate known as the Willow gate that can
be accessed using `cirq_google.WILLOW`.  This gate is equivalent to
an FSimGate(π/2, π/9).  That is, it performs an iSWAP-like swap and a
controlled phase rotation of the |11⟩ state.

The unitary of this gate, which can also be found via the `cirq.unitary`
function, is:

$$
\left[
\begin{matrix}
1 & 0 & 0 & 0 \\
0 & 0 & -i & 0 \\
0 & -i & 0 & 0 \\
0 & 0 & 0 & e^{-i \frac{\pi}{9}}
\end{matrix}
\right]
$$

This gate can be performed on Google's Willow chip. Note that on hardware
this gate will be transformed to an "ISWAP-like" gate and that the C-phase
angle (phi) may change from processor to processor.

#### Square root of iSWAP

The hardware provides the square root of the iSWAP gate
using `cirq.ISWAP ** 0.5`.  This gate is equivalent to an FSimGate(-π/4, 0).
The inverse (`cirq.ISWAP ** -0.5`) is also available.

The unitary of this gate, which can also be found via the `cirq.unitary`
function, is:

$$
\left[
\begin{matrix}
1 & 0 & 0 & 0 \\
0 & \frac{1}{\sqrt{2}} & \frac{i}{\sqrt{2}} & 0 \\
0 & \frac{i}{\sqrt{2}}& \frac{1}{\sqrt{2}} & 0 \\
0 & 0 & 0 & 1
\end{matrix}
\right]
$$

This gate has a duration of 32ns.

This gate is implemented by using an entangling gate surrounded by
Z gates.  The preceding Z gates are physical Z gates that perform phase
matching and absorb any phases accumulated through virtual Z gates.
Following the entangler are virtual Z gates to transform back to each qubit's
rest frame.  Both `cirq.ISWAP ** 0.5` and `cirq.ISWAP ** -0.5` include these
physical Z phase-matching pulses and take the same duration to execute.  All
of this is computed and handled for the user automatically.

Users should note that this gate is approximate and calibrated for
average performance across the entire processor.  In particular,
average variations of the 'phi' angle of about π/24 have been observed
on some devices.

#### CZ gate

The controlled-Z gate `cirq.CZ` is natively supported on Willow processors,
as well as experimentally available on some older devices.  Be sure to check
with your sponsor or in the device specification to see if it is available
on the processor you are using.

This gate is equivalent to FSimGate(0, π).  It has an approximate duration
of 42ns on Willow processors (and 26ns on some earlier devices).  Because `CZ`
is diagonal and commutes with single-qubit Z rotations, it uses virtual Z phase
matching by default (or physical Z phase matching when tagged with
`cirq_google.PhysicalZTag()`).  For precise, up-to-date gate durations, ask
your Google contact.

### Wait gate

For decay experiments and other applications, a WaitGate is provided
that causes the device to idle for a specified amount of time.
This can be accomplished by specifying a `cirq.WaitGate`.


### Subcircuits

Circuits with a repetitive structure can benefit from using
`cirq.CircuitOperation` to specify "subcircuits" within the overall circuit.
Using this type condenses the serialized representation of the circuit, which
may help for circuits that would otherwise run into size limitations.

### Parameterized Gates

Circuits for Google devices could contain gates parameterized by SymPy
expressions, but only a subset of SymPy expression types are supported:
`sympy.Symbol`, `sympy.Add`, `sympy.Mul`, and `sympy.Pow`.

## Specific Device Layouts

The following devices are provided as part of Cirq and can help you get your
circuit ready for running on hardware by verifying that you are using
appropriate qubits.

Note that real hardware does not always have all qubits enabled, and it
is important to check the device specification for the processor that you
will attempt to run on to make sure that the qubits your circuit uses
are actually active.  Regular calibration and maintenance can disable
and enable misbehaving qubits, so the grid configuration can change on a
daily basis.

Note that `cirq_google.Sycamore` and `cirq_google.Sycamore23` represent static layouts for earlier 54-qubit and 23-qubit Sycamore processors, while `cirq_google.Willow105` provides a static 105-qubit layout for Willow. Specific layouts can also be queried directly from the Quantum Engine API using `engine.get_processor(processor_id).get_device()` or `cirq_google.SimulatedProcessorWithLocalDeviceRecord('willow_pink').get_device()`.

### Willow105

The Willow105 device is a 105-qubit layout representing Google's Willow processor family.

It can be accessed by using `cirq_google.Willow105`. This device supports:

*   Controlled-Z gate (`cirq.CZ`).
*   Arbitrary single-qubit rotations (`cirq.PhasedXZGate`).

### Sycamore

The Sycamore device is a 54 qubit device introduced in 2019 with a
[publication in Nature](https://www.nature.com/articles/s41586-019-1666-5).
Note that the beyond-classical result in the paper utilized a device that had 53 qubits since
one qubit had malfunctioned.

It can be accessed using `cirq.GridQubit(row, col)` using grid coordinates specified below.

```
  0123456789
0 -----AB---
1 ----ABCD--
2 ---ABCDEF-
3 --ABCDEFGH
4 -ABCDEFGHI
5 ABCDEFGHI-
6 -CDEFGHI--
7 --EFGHI---
8 ---GHI----
9 ----I-----
```

It can be accessed by using `cirq_google.Sycamore`. This device has two possible
two-qubits gates that can be used.

*  Square root of ISWAP. The gate `cirq.ISWAP ** 0.5` or `cirq.ISWAP ** -0.5` can be
   used on this device.
*  Sycamore gate. This gate, equivalent to FSimGate(π/2, π/6) can be used as `cirq_google.SYC`
   or by using `cirq.FSimGate(numpy.pi/2, numpy.pi/6)`.


### Sycamore23

The Sycamore23 chip is a 23-qubit subset of the Sycamore chip that is easier to work
with and presents less hardware-related complications than using the full Sycamore device.


```
  0123456789
0 ----------
1 ----------
2 ----------
3 --A-------
4 -ABC------
5 ABCDE-----
6 -CDEFG----
7 --EFGHI---
8 ---GHI----
9 ----I-----
```

This grid can be accessed using `cirq_google.Sycamore23` and uses the same gate sets and
compilation as the Sycamore device.

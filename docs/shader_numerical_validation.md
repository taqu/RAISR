# Numerical validation

Three reference modes: FP64 master, FP64 with FP32-rounded coefficients, FP32 shader-order NumPy (`reference/polyphase_fp32.py`, *not* bit-exact GPU emulation).
Stages: luma/gradient/tensor/eigen parity → feature probes → hash agreement with every mismatch classified → fixed-hash filtering → full output → boundary sizes (1×1 … 33×1) → raw-vs-debug bitwise identity and repeat-dispatch identity.
Tolerances are the brief's provisional engineering targets; none were relaxed. No snapping, epsilon or approximation was added to the shader to make parity pass.

Known behaviour: the DXC build emits `fmul fast`/`fadd fast` for luma, so luma agrees with a plain FP32 expression to ≤1 ulp, not bitwise. GPU `atan2` near exactly π/4 flips the angle bin on adversarial inputs (see report).

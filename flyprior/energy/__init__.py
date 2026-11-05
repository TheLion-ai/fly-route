"""The energy protocol (SPEC section 14). Secondary; reported in the supplement only.

- `nvml`: GPU power readings through NVML, a background power sampler, energy integration,
  and fixed-clock locking through nvidia-smi.
- `protocol`: the measurement itself, on each arm's median-accuracy final model, over
  validation images; writes results/summary/energy.json via scripts/energy.py.
"""

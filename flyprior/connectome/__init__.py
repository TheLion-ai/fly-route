"""Connectome metrics, run unchanged on the Hoeller optic-lobe connectome and on networks.

- `fly_reference`: the fly's published values (the only place they live).
- `flow`: input normalization, flow-model layers, theta calibration, FF/lateral/FB classes.
- `barcode`: feedforward trimming, input-group effective weights, barcodes, effective
  number of input channels, Ward pathway classes.
- `liketolike`: edge weight against barcode similarity, with a block-shuffle control.
- `crosscheck`: the Hoeller cross-check (SPEC.md section 11.6).

Shared conventions: scipy sparse matrices with ``W[source, target]`` (row = source, column
= target); node metadata as numpy arrays; every tunable an explicit argument.
"""

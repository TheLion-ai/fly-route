"""The paper's five figures (SPEC section 17), vector PDF from matplotlib.

- `style`: one style for every figure (colorblind-safe colors, sizes, PDF output).
- `panels`: shared data access and the per-arm dot panel used by figures 2 to 4.
- `fig1_map`: source-to-architecture map, drawn from a declarative table.
- `fig2_a`, `fig3_b`, `fig4_c`: results of principles A, B and C.
- `fig5_recovery`: the recovery table as a figure.

Figures read only run records (`flyprior.report.records`) and the fly reference values
(`flyprior.connectome.fly_reference`). A figure whose data is not there yet raises
`panels.MissingData`.
"""

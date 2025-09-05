# Harmonic Feature Variants

This document summarizes the auxiliary harmonic features used by the string classifier.

## Legacy **HARM16** (deprecated)

An earlier 16‑channel block built from six harmonic peaks was evaluated but
ultimately abandoned due to poor downstream performance.  The project no longer
uses this format and the remainder of this document focuses on the compact
replacements.

## Compact modes **HARM1/2/3**

To reduce dimensionality, ratios of the first six harmonics are collapsed into small
logarithmic descriptors.  Let
`\mathrm{lnr}(x) = \mathrm{clip}(\ln(x), -3, 3)` and `\varepsilon` be a tiny constant.

- **HARM1** (1 ch): `lnr((H1 + \varepsilon) / (H2 + \varepsilon))`
- **HARM2** (2 ch): `HARM1` plus `lnr((H1 + H2 + \varepsilon)/(H3 + H4 + \varepsilon))`
- **HARM3** (3 ch): `HARM2` plus `lnr((H1 + H3 + H5 + \varepsilon)/(H2 + H4 + H6 + \varepsilon))`

Each log‑ratio is clipped to the range `[-3, 3]` before any subsequent z‑score
normalization.

## Integration in `build_aux_features`

`build_aux_features` concatenates the harmonic block with other auxiliaries in the
following order: `[RMS(1), Attack(1), Harmonic, Spectral4, F0Dist6, Wound6, EQ5]`.
The previous 39‑dimensional layout that used **HARM16** is obsolete.

With compact harmonic modes the overall dimensionality becomes:

| Harmonic mode | Output dim |
|---------------|------------|
| `harm3`       | 26 |
| `harm2`       | 25 |
| `harm1`       | 24 |

The harmonic mode is selected via a configuration flag (e.g.
`AuxConfig.harmonic_mode` or an equivalent argument to
`build_aux_features`).  Valid values are `"harm1"`, `"harm2"`, and
`"harm3"`; the discontinued `"harm16"` option should not be used.

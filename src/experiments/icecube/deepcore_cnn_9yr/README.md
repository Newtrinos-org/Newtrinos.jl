# IceCube DeepCore 9.3 yr (CNN), χ² maps

Source: IceCube, "Measurement of atmospheric neutrino oscillation parameters using convolutional neural networks with
9.3 years of data in IceCube DeepCore", arXiv:2405.02163; public release doi:10.7910/DVN/U20MMB (Harvard Dataverse).

`no_map.txt`, `io_map.txt`: the released −2ΔlogL maps (sin²θ₂₃, Δm²₃₂ in eV², −2ΔlogL), converted from the release's
numpy files; each relative to the best fit of its ordering (NO: sin²θ₂₃ = 0.5437, Δm²₃₂ = 2.401e-3; IO: 0.5349,
−2.42e-3). The NO–IO difference was not released (`configure(; nmo_offset)`, default 0). Fixed in the maps:
θ₁₃ = 8.61°, δCP = 0, θ₁₂ = 33.82°, Δm²₂₁ = 7.39e-5 eV².

Use instead of `deepcore_8y` (overlapping data).

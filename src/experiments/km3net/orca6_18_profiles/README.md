# KM3NeT/ORCA6-18 profiles (preliminary)

Source: C. Sironneau (KM3NeT), "Atmospheric oscillations with KM3NeT", talk at NOW 2026 (Neutrino Oscillation
Workshop, INFN agenda event 50058), slide 23 ("ORCA6-18: NO+IO contours", KM3NeT/ORCA Preliminary) and slide 24 (ordering
test statistic of the data, −0.18); slides: https://agenda.infn.it/event/50058/contributions/299886/attachments/154098/236734/Atmospheric%20oscillations%20KM3NeT%20-%20NOW-1.pdf No χ² maps are released; the slide shows the 1D profiles of −2ΔlnL in sin²θ₂₃ and |Δm²₃₁|
per ordering (up to 5) next to the 90% contours.

`{no,io}_s23.txt`: digitised by hand (P. Eller). `{no,io}_dm31.txt`: digitised from the slide's raster image (axis calibration from the tick
marks; frame and tick artefacts removed; clipped ends cut; below −2ΔlnL = 0.3, where the curves run along the axis, a
parabola fitted to the points below 1.5), each shifted to its own ordering's minimum (the data's ordering Δχ² is −0.18,
slide 24: 0.18 in favour of IO), which `configure(; nmo_offset = -0.18)` puts back by default.

The module sums the two profiles (correlation ignored) and continues them beyond the plotted range as parabolas. Use instead of `orca` (ORCA6, overlapping data).

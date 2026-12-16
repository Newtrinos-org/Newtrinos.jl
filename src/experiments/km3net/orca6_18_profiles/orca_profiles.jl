module orca6_18_profiles

import ..Newtrinos
using DelimitedFiles

"""
KM3NeT/ORCA6-18 (preliminary; C. Sironneau, talk at NOW 2026, slide 23; source in README.md) as a χ² term built from the published 1D profiles of
−2ΔlnL in sin²θ₂₃ and |Δm²₃₁| per ordering, digitised from the slide (raster image): χ² = χ²(sin²θ₂₃) + χ²(|Δm²₃₁|),
i.e. the correlation between the two is ignored (each profile is already minimised over the other). Other oscillation
and all nuisance parameters are profiled inside; replaces `orca` (ORCA6 433 kt·yr, overlapping data), never added to it.

Each profile is relative to its own ordering's minimum; the ordering difference is put back by `nmo_offset` (χ²_IO − χ²_NO
of this sample), default −0.18, the data value of slide 24 (0.18 in favour of IO; the NO profiles of slide 23 sit 0.18
above zero accordingly).

The profiles are plotted up to −2ΔlnL = 5 only (|Δm²₃₁| ≈ 1.9–2.4e-3 eV²); outside, each branch is continued as a
parabola χ² = (x − x₀)²/σ²: √χ² linear, with the slope fitted to the branch's points above χ² = 1, continuous at the
last point.
"""
@kwdef struct OrcaProfiles <: Newtrinos.Experiment
    physics::NamedTuple
    params::NamedTuple
    priors::NamedTuple
    assets::NamedTuple
    forward_model::Function
end

default_physics() = (; osc = Newtrinos.osc.configure())

"χ² of a digitised profile on the regular grid `ax`, continued as a parabola outside the table."
function tabulate(file, ax)
    t = readdlm(file; comments = true); x = t[:, 1]; y = t[:, 2]; n = length(x); imin = argmin(y)
    function slope(k)   # of √χ², least squares over the branch's points above 1
        k = [i for i in k if y[i] > 1]; xs, zs = x[k], sqrt.(y[k]); xm, zm = sum(xs) / length(xs), sum(zs) / length(zs)
        abs(sum((xs .- xm) .* (zs .- zm)) / sum((xs .- xm) .^ 2))
    end
    lo, hi = slope(1:imin), slope(imin:n)
    function f(v)
        v < x[1] && return (sqrt(y[1]) + lo * (x[1] - v))^2
        v > x[end] && return (sqrt(y[end]) + hi * (v - x[end]))^2
        j = clamp(searchsortedlast(x, v), 1, n - 1); y[j] + (y[j+1] - y[j]) * (v - x[j]) / (x[j+1] - x[j])
    end
    f.(ax)
end

function configure(physics = default_physics(); nmo_offset::Real = -0.18, datadir = @__DIR__)
    dm = range(1.0, 3.5, 501); s = range(0.2, 0.8, 121)            # |Δm²₃₁| in 1e-3 eV², sin²θ₂₃
    m(o) = (dm = Newtrinos.chi2map.configure((p -> 1e3 * abs(p.Δm²₃₁),), (dm,), tabulate(joinpath(datadir, "$(o)_dm31.txt"), dm); title = "ORCA6-18 $o |Δm²₃₁|"),
            s23 = Newtrinos.chi2map.configure((p -> sin(p.θ₂₃)^2,), (s,), tabulate(joinpath(datadir, "$(o)_s23.txt"), s); title = "ORCA6-18 $o sin²θ₂₃"))
    maps = (NO = m("no"), IO = m("io"))
    χ²(mp, p) = Newtrinos.chi2map.value(mp.dm, p) + Newtrinos.chi2map.value(mp.s23, p)
    OrcaProfiles(physics = (; physics.osc), params = (;), priors = (;),
                 assets = (observed = 0.0, maps = maps, nmo_offset = nmo_offset),
                 forward_model = p -> Newtrinos.chi2map.Chi2Penalty(p.Δm²₃₁ > 0 ? χ²(maps.NO, p) : χ²(maps.IO, p) + nmo_offset))
end

end

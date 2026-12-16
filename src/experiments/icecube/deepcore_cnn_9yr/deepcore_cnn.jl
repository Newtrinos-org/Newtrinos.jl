module deepcore_cnn_9yr

import ..Newtrinos
using DelimitedFiles

"""
IceCube DeepCore 9.3 years, CNN reconstruction (arXiv:2405.02163), as published −2ΔlogL maps in (sin²θ₂₃, Δm²₃₂) per
ordering (Harvard Dataverse doi:10.7910/DVN/U20MMB; `no_map.txt`, `io_map.txt` are the released tables). The other
oscillation parameters and all nuisance parameters are profiled (θ₁₃, δCP fixed) inside the maps, so correlations with
other experiments through shared systematics are lost; replaces `deepcore_8y` (overlapping data), never added to it.

The release removed the difference between the two orderings' best fits: each map is relative to its own minimum, so the
sample's own NO–IO preference is unknown and set by `nmo_offset` (χ²_IO − χ²_NO of this sample, default 0). The maps
still constrain Δm²₃₂ and θ₂₃ per ordering, which enters the ordering through the other experiments.
"""
@kwdef struct DeepCoreCNN <: Newtrinos.Experiment
    physics::NamedTuple
    params::NamedTuple
    priors::NamedTuple
    assets::NamedTuple
    forward_model::Function
end

default_physics() = (; osc = Newtrinos.osc.configure())

"The map of one ordering as a `Chi2Map` on the regular grid (θ₂₃ in degrees, uniform; Δm²₃₂ in eV², uniform)."
function load_map(file)
    t = readdlm(file; comments = true)
    th = sort(unique(round.(rad2deg.(asin.(sqrt.(t[:, 1]))); digits = 6))); dm = sort(unique(t[:, 2]))
    χ = fill(NaN, length(th), length(dm))
    for r in eachrow(t)
        χ[searchsortedfirst(th, round(rad2deg(asin(sqrt(r[1]))); digits = 6)), searchsortedfirst(dm, r[2])] = r[3]
    end
    any(isnan, χ) && error("$file: incomplete grid")
    axes = (range(th[1], th[end], length(th)), range(dm[1], dm[end], length(dm)))
    Newtrinos.chi2map.configure((p -> rad2deg(p.θ₂₃), p -> p.Δm²₃₁ - p.Δm²₂₁), axes, χ; title = basename(file))
end

function configure(physics = default_physics(); nmo_offset::Real = 0.0, datadir = @__DIR__)
    m = (NO = load_map(joinpath(datadir, "no_map.txt")), IO = load_map(joinpath(datadir, "io_map.txt")))
    χ²(p) = p.Δm²₃₁ > 0 ? Newtrinos.chi2map.value(m.NO, p) : Newtrinos.chi2map.value(m.IO, p) + nmo_offset
    DeepCoreCNN(physics = (; physics.osc), params = (;), priors = (;),
                assets = (observed = 0.0, maps = m, nmo_offset = nmo_offset),
                forward_model = p -> Newtrinos.chi2map.Chi2Penalty(χ²(p)))
end

end

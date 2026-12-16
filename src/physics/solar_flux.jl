module solar_flux

using DelimitedFiles
using Interpolations
using Distributions
using LinearAlgebra
using ..Newtrinos

export SolarFluxConfig, B23, B16, SSMPriors, CorrelatedSSMPriors

const datadir = joinpath(@__DIR__, "solar")

"""
Solar neutrino flux components, in the order used by the B23 tables.
"""
const COMPONENTS = (:pp, :pep, :hep, :be7, :b8, :n13, :o15, :f17)

"""
Mono-energetic components: line energies [MeV] and branching ratios.
"""
const LINES = (
    be7 = (E = [0.8613, 0.3843], br = [0.8956, 0.1044]),
    pep = (E = [1.442], br = [1.0]),
)

"""
    SolarModel

Abstract type for standard solar models, providing total neutrino fluxes per component,
their uncertainties and correlations, and the solar structure (electron density and
neutrino production distributions).
"""
abstract type SolarModel end

"""
    B23 <: SolarModel

B23 standard solar models (Herrera & Serenelli 2023, v1.2, doi:10.5281/zenodo.10822316; concept
doi:10.5281/zenodo.10174170), computed with SF-III nuclear rates. This is the solar model used in
NuFIT 6.0. Fluxes, uncertainties and correlations are the package's `fluxes_SF3_*.dat`; the structure
tables (`b23_*_structure.csv`, centre to surface) are written from its `struct+nu_SF3_*.dat` by
`solar/make_b23_structure.py`.

# Fields
- `composition::Symbol = :MB22m`: solar surface composition, one of `:MB22m` (Magg et al.
  2022, meteoritic; NuFIT 6.0 reference), `:MB22p`, `:AAG21`, `:GS98`, `:AGSS09`, `:C11`.
"""
@kwdef struct B23 <: SolarModel
    composition::Symbol = :MB22m
end

"""
    B16 <: SolarModel

B16 standard solar models (Vinyoles et al., ApJ 835, 202 (2017), arXiv:1611.09867), computed with SF-II nuclear rates;
the solar model of the SK-IV and Borexino Phase-III analyses and of NuFIT 5. For cross-checks against B23 and against
analyses that used B16. Tables `b16_*_fluxes.dat` and `b16_*_structure.csv`, written by `solar/make_b16_structure.py`
from the files of the (now offline) Barcelona solar-model page. The B16 flux correlations were not archived: the
correlation matrix of B23 for the same composition is used.

# Fields
- `composition::Symbol = :GS98`: `:GS98` or `:AGSS09` (AGSS09met).
"""
@kwdef struct B16 <: SolarModel
    composition::Symbol = :GS98
end

table_prefix(model::B23) = "b23_$(model.composition)"
table_prefix(model::B16) = "b16_$(model.composition)"

"""
    SolarFluxSystematics

Abstract type for the treatment of solar flux uncertainties.
"""
abstract type SolarFluxSystematics end

"""
    SSMPriors <: SolarFluxSystematics

One normalisation parameter per flux component (`solar_norm_pp`, ..., nominal 1) with a
Gaussian prior of the solar-model fractional uncertainty, truncated to positive values, plus
`solar_b8_shape` (prior `Normal(0, 1)`) shifting the ⁸B spectral shape by its ±1σ variation
(positive values give a harder spectrum).

The priors are independent, so single components can be fixed, scanned or freed by name;
[`CorrelatedSSMPriors`](@ref) includes the solar-model correlations.
"""
struct SSMPriors <: SolarFluxSystematics end

"""
    CorrelatedSSMPriors <: SolarFluxSystematics

Flux normalisations as one vector parameter `solar_norms` (nominal 1, entries in
[`COMPONENTS`](@ref) order) with the correlated solar-model prior `MvNormal(1, Σ)`, where Σ is
built from the fractional uncertainties and the correlation matrix of the solar model (see
[`ssm_prior`](@ref)), plus `solar_b8_shape` as in [`SSMPriors`](@ref). Default.
"""
struct CorrelatedSSMPriors <: SolarFluxSystematics end

"""
    SolarFluxConfig{M<:SolarModel, S<:SolarFluxSystematics}

# Fields
- `model::M = B23()`: standard solar model.
- `systematics::S = CorrelatedSSMPriors()`: flux uncertainty treatment.
- `n_production::Int = 40`: number of radial sample points per component used to average the
  oscillation probability over the production region.
- `b8_spectrum::Symbol = :winter`: nominal ⁸B spectrum, `:winter` (Winter et al. 2006, the
  spectrum used by SK, SNO and Borexino) or `:bahcall` (Bahcall et al. 1996); see [`read_spectra`](@ref).
"""
@kwdef struct SolarFluxConfig{M<:SolarModel, S<:SolarFluxSystematics}
    model::M = B23()
    systematics::S = CorrelatedSSMPriors()
    n_production::Int = 40
    b8_spectrum::Symbol = :winter
end

"""
    SolarFlux <: Newtrinos.Physics

Configured solar neutrino flux model.

# Fields
- `cfg::SolarFluxConfig`: configuration.
- `params`, `priors`: flux nuisance parameters and their priors.
- `nominal::NamedTuple`: total flux per component [cm⁻² s⁻¹].
- `fractional_error::NamedTuple`: solar-model fractional uncertainty per component.
- `correlation::Matrix{Float64}`: solar-model correlation matrix, in [`COMPONENTS`](@ref) order.
- `production::NamedTuple`: per component, the production region `(r, ne, nn, w, profile)` with
  `r` in R☉, electron and neutron densities in mol/cm³, weights summing to 1, and the solar
  density profile `profile = (r, ne, nn)` (used for non-adiabatic conversion); the
  format expected by `Newtrinos.osc` `solar_prob`.
- `flux::Function`: `flux(comp, params)`, total flux of a component [cm⁻² s⁻¹].
- `spectrum::Function`: `spectrum(comp, E, params)`, differential flux dΦ/dE
  [cm⁻² s⁻¹ MeV⁻¹] of a continuous component at energies `E` [MeV].
- `lines::NamedTuple`: energies [MeV] and branching ratios of the mono-energetic components.
"""
@kwdef struct SolarFlux{Tcfg<:SolarFluxConfig, Tparams<:NamedTuple, Tpriors<:NamedTuple, Tnominal<:NamedTuple, Tfractional_error<:NamedTuple, Tproduction<:NamedTuple, Tflux<:Function, Tspectrum<:Function, Tlines<:NamedTuple} <: Newtrinos.Physics
    # one type parameter per field that would otherwise be abstract (`Function`, `NamedTuple`, ...), so that calls
    # through the fields, and everything computed from their results, are inferred
    cfg::Tcfg
    params::Tparams
    priors::Tpriors
    nominal::Tnominal
    fractional_error::Tfractional_error
    correlation::Matrix{Float64}
    production::Tproduction
    flux::Tflux
    spectrum::Tspectrum
    lines::Tlines
end

"""
    configure(cfg::SolarFluxConfig=SolarFluxConfig()) -> SolarFlux

Create a configured solar flux physics module.

# Examples
```julia
sf = Newtrinos.solar_flux.configure()
sf.spectrum(:b8, [5.0, 10.0], sf.params)          # dΦ/dE [cm⁻² s⁻¹ MeV⁻¹]
osc.solar_prob(E_GeV, sf.production.b8, osc_params) # oscillation probability
```
"""
function configure(cfg::SolarFluxConfig=SolarFluxConfig())
    nominal, frac_err, corr = read_fluxes(cfg.model)
    shapes = read_spectra(cfg.b8_spectrum)
    SolarFlux(
        cfg = cfg,
        params = get_params(cfg.systematics),
        priors = get_priors(cfg.systematics, frac_err, corr),
        nominal = nominal,
        fractional_error = frac_err,
        correlation = corr,
        production = read_production(cfg.model, cfg.n_production),
        flux = get_flux(cfg.systematics, nominal),
        spectrum = get_spectrum(cfg.systematics, nominal, shapes),
        lines = LINES,
    )
end

norm_param(comp::Symbol) = Symbol(:solar_norm_, comp)

get_params(::SSMPriors) = merge(NamedTuple(norm_param(c) => 1.0 for c in COMPONENTS), (solar_b8_shape = 0.0,))

function get_priors(::SSMPriors, frac_err, corr)
    merge(NamedTuple(norm_param(c) => truncated(Normal(1.0, frac_err[c]), 0.0, 1.0 + 5 * frac_err[c]) for c in COMPONENTS),
          (solar_b8_shape = Truncated(Normal(0.0, 1.0), -3, 3),))
end

get_params(::CorrelatedSSMPriors) = (solar_norms = ones(length(COMPONENTS)), solar_b8_shape = 0.0)

get_priors(::CorrelatedSSMPriors, frac_err, corr) =
    (solar_norms = ssm_prior(frac_err, corr), solar_b8_shape = Truncated(Normal(0.0, 1.0), -3, 3))

"""
    ssm_prior(sf::SolarFlux) -> MvNormal
    ssm_prior(frac_err, corr) -> MvNormal

Correlated solar-model prior on the flux normalisations (in [`COMPONENTS`](@ref) order), the
prior of `solar_norms` with [`CorrelatedSSMPriors`](@ref).
"""
ssm_prior(sf::SolarFlux) = ssm_prior(sf.fractional_error, sf.correlation)

function ssm_prior(frac_err, corr)
    σ = [frac_err[c] for c in COMPONENTS]
    # dense covariance: cholesky(::Symmetric) leaves the unused triangle of its factors uninitialised, which made the
    # prior's content hash (fit cache key) differ between sessions
    MvNormal(ones(length(σ)), Matrix(Symmetric(Diagonal(σ) * corr * Diagonal(σ))))
end

"""
    flux_norm(systematics, comp, params)

Normalisation (relative to the solar model) of flux component `comp` for the given parameters.
"""
flux_norm(::SSMPriors, comp::Symbol, params) = params[norm_param(comp)]
flux_norm(::CorrelatedSSMPriors, comp::Symbol, params) = params.solar_norms[component_index(comp)]

component_index(comp::Symbol) = findfirst(==(comp), COMPONENTS)

"""
    read_fluxes(model::SolarModel) -> (nominal, fractional_error, correlation)

Read total fluxes [cm⁻² s⁻¹], fractional uncertainties and the correlation matrix.
"""
function read_fluxes(model::SolarModel)
    lines = filter(!isempty, strip.(readlines(joinpath(datadir, "$(table_prefix(model))_fluxes.dat"))))
    n = length(COMPONENTS)
    flux = parse.(Float64, split(lines[3])[1:n])
    err = parse.(Float64, split(lines[4])[1:n])
    corr_rows = filter(l -> startswith(l, "+") || (startswith(l, "-") && !startswith(l, "--")), lines)
    corr = reduce(vcat, [permutedims(parse.(Float64, split(l)[1:n])) for l in corr_rows])
    size(corr) == (n, n) || error("unexpected solar-model flux file format")
    NamedTuple{COMPONENTS}(flux), NamedTuple{COMPONENTS}(err), corr
end

"""
    read_production(model::SolarModel, n) -> NamedTuple

Production regions per component, compressed to `n` sample points of equal production
probability (quantiles of the radial distribution), each carrying the production-weighted mean
electron and neutron densities of its quantile bin.
"""
function read_production(model::SolarModel, n)
    data, header = readdlm(joinpath(datadir, "$(table_prefix(model))_structure.csv"), ',', Float64, '\n'; header=true, comments=true)
    col(name) = data[:, findfirst(==(name), vec(header))]
    r, ne, ρ, X = col("r"), col("ne"), col("rho"), col("X")
    nn = ρ .* (1 .- X) ./ 2  # neutrons per nucleon ≈ ½ for everything but hydrogen
    # the full density profile (centre to surface) is attached for the level-crossing probability
    # (see osc.solar_mass_fractions)
    profile = (r = r, ne = ne, nn = nn)
    NamedTuple{COMPONENTS}(merge(compress_production(r, ne, nn, col(String(c)), n), (profile = profile,)) for c in COMPONENTS)
end

function compress_production(r, ne, nn, dndr, n)
    w = dndr ./ sum(dndr)
    cdf = cumsum(w)
    bin = clamp.(ceil.(Int, cdf .* n .- 1e-9), 1, n)
    out = (r = zeros(n), ne = zeros(n), nn = zeros(n), w = zeros(n))
    for (i, b) in enumerate(bin)
        out.w[b] += w[i]
        out.r[b] += w[i] * r[i]
        out.ne[b] += w[i] * ne[i]
        out.nn[b] += w[i] * nn[i]
    end
    keep = out.w .> 0
    (r = out.r[keep] ./ out.w[keep], ne = out.ne[keep] ./ out.w[keep], nn = out.nn[keep] ./ out.w[keep], w = out.w[keep])
end

function read_shape(name)
    data, header = readdlm(joinpath(datadir, "spectrum_$(name).csv"), ',', Float64, '\n'; header=true, comments=true)
    E = data[:, 1]
    norm = sum(diff(E) .* (data[1:end-1, 2] .+ data[2:end, 2]) ./ 2)
    [linear_interpolation(E, data[:, k] ./ norm, extrapolation_bc=0.0) for k in 2:size(data, 2)]
end

"""
    read_spectra(b8_spectrum=:winter) -> NamedTuple

Normalised spectral shapes [MeV⁻¹] of the continuous components as interpolators. For ⁸B, the
best estimate and the shapes at ±3σ of `solar_b8_shape`, `(best, soft3, hard3)`.

The ±3σ variations are those of Bahcall et al. (1996), applied as differences to the nominal
spectrum. With `b8_spectrum = :winter` the nominal is Winter et al., PRC 73, 025503 (2006),
Table IV (recommended by Solar fusion II), which is 1.1σ harder than Bahcall's best estimate. Its
own quoted 1σ is only a quarter of Bahcall's, but the later α-spectrum measurements differ from
it by up to ≈5 % below 15 MeV (Solar fusion III, Sec. II.D.3), so the wider Bahcall variation is
kept. The table ends at 15.2 MeV; above, Bahcall's shape is scaled to match (≈10⁻⁵ of the flux).
"""
function read_spectra(b8_spectrum::Symbol=:winter)
    b8 = read_shape("b8")
    if b8_spectrum == :winter
        best, soft3, hard3 = b8
        data, _ = readdlm(joinpath(datadir, "spectrum_b8_winter.csv"), ',', Float64, '\n'; header=true, comments=true)
        Ew, Pw = data[:, 1], data[:, 2]
        @assert Ew ≈ 0.1:0.1:15.5
        winter = cubic_spline_interpolation(0.0:0.1:15.5, vcat(0.0, Pw), extrapolation_bc=0.0)
        E_end = Ew[findlast(>(0), Pw)]
        tail = winter(E_end) / best(E_end)
        E = best.itp.knots[1]
        w = [e <= E_end ? max(winter(e), 0.0) : tail * best(e) for e in E]
        w ./= sum(diff(E) .* (w[1:end-1] .+ w[2:end]) ./ 2)
        shape(y) = linear_interpolation(E, y, extrapolation_bc=0.0)
        b8 = (shape(w), shape(w .+ soft3.(E) .- best.(E)), shape(w .+ hard3.(E) .- best.(E)))
    elseif b8_spectrum != :bahcall
        throw(ArgumentError("unknown b8_spectrum $b8_spectrum, expected :winter or :bahcall"))
    end
    (pp = only(read_shape("pp")), hep = only(read_shape("hep")), n13 = only(read_shape("n13")),
     o15 = only(read_shape("o15")), f17 = only(read_shape("f17")), b8 = b8)
end

function get_flux(sys::SolarFluxSystematics, nominal)
    flux(comp::Symbol, params) = nominal[comp] * flux_norm(sys, comp, params)
end

function get_spectrum(sys::SolarFluxSystematics, nominal, shapes)
    function spectrum(comp::Symbol, E, params)
        Φ = nominal[comp] * flux_norm(sys, comp, params)
        if comp == :b8
            # positive shifts towards the harder spectrum (Bahcall's "-3σ" variation)
            best, soft3, hard3 = shapes.b8
            s = params.solar_b8_shape
            return Φ .* (best.(E) .+ s .* (hard3.(E) .- soft3.(E)) ./ 6)
        end
        Φ .* shapes[comp].(E)
    end
end

"""
    nadir_exposure(latitude_deg; cz_edges=range(-1, 1, length=41), n_days=730, n_hours=720)
        -> NamedTuple

Yearly distribution of the Sun's direction at a detector at geographic latitude
`latitude_deg`, weighted by the solar neutrino flux (∝ 1/d², with d the Earth–Sun distance).

Returns `(cz_edges, cz, w)` where `w[k]` is the fraction of the yearly flux arriving with
cos(zenith) in bin `k`; `cz` is the cosine of the zenith angle of the Sun, i.e. of the
direction the neutrinos come from, so `cz < 0` is night (Earth crossing), in the convention
of `Newtrinos.earth_layers.compute_paths`.
"""
function nadir_exposure(latitude_deg; cz_edges=range(-1, 1, length=41), n_days=730, n_hours=720)
    φ = deg2rad(latitude_deg)
    ε = deg2rad(23.44)
    w = zeros(length(cz_edges) - 1)
    for t in range(0, 1, length=n_days + 1)[1:end-1]
        g = 2π * t  # mean anomaly
        λ = deg2rad(282.94) + g + deg2rad(1.915) * sin(g) + deg2rad(0.020) * sin(2g)
        δ = asin(sin(ε) * sin(λ))
        d = 1.00014 - 0.01671 * cos(g) - 0.00014 * cos(2g)
        for H in range(0, 2π, length=n_hours + 1)[1:end-1]
            cz = sin(φ) * sin(δ) + cos(φ) * cos(δ) * cos(H)
            k = clamp(searchsortedlast(cz_edges, cz), 1, length(w))
            w[k] += 1 / d^2
        end
    end
    (cz_edges = collect(cz_edges), cz = (cz_edges[1:end-1] .+ cz_edges[2:end]) ./ 2, w = w ./ sum(w))
end

end

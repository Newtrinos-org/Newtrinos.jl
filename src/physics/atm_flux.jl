module atm_flux

using DelimitedFiles
using Interpolations
using DataStructures
using Distributions
using LinearAlgebra
using TypedTables
using HDF5
using ..Newtrinos

export AtmFluxConfig, HKKM, Barr, BarrEnergyBands, Daemonflux, Daemon

const datadir = @__DIR__ 

"""
    NominalFluxModel

Abstract type for atmospheric neutrino flux predictions.

Each subtype provides a recipe for computing the unoscillated neutrino flux as a function
of energy and zenith angle. Implementations are [`HKKM`](@ref) and [`Daemonflux`](@ref).
"""
abstract type NominalFluxModel end

"""
    HKKM <: NominalFluxModel

Honda–Kajita–Kasahara–Midorikawa (HKKM) atmospheric neutrino flux model.

Reads a site-specific flux table (`.d` file) and constructs cubic-spline interpolations
over ``\\log_{10}(E)`` and ``\\cos\\theta_z`` for each neutrino flavour
(``\\nu_\\mu``, ``\\bar\\nu_\\mu``, ``\\nu_e``, ``\\bar\\nu_e``).

# Fields
- `fname::String = "spl-nu-20-01-000.d"`: filename of the HKKM flux table (relative to
  the `physics/` data directory).
"""
@kwdef struct HKKM <: NominalFluxModel
    fname::String = "spl-nu-20-01-000.d"
end

"""
    FluxSystematicsModel

Abstract type for atmospheric flux systematic uncertainty models.

Each subtype defines a set of nuisance parameters and a function that modifies the
nominal flux to account for systematic uncertainties. Implementations are [`Barr`](@ref),
[`BarrEnergyBands`](@ref) and [`Daemon`](@ref).
"""
abstract type FluxSystematicsModel end

"""
    Barr <: FluxSystematicsModel

Barr systematic uncertainty model for atmospheric neutrino fluxes.

Parametrizes flux uncertainties as energy- and zenith-dependent modifications following
Barr et al., "Uncertainties in Atmospheric Neutrino Fluxes." The systematics cover:

| Parameter                          | Description                               |
|:---------------------------------- |:----------------------------------------- |
| `atm_flux_nuenuebar_sigma`         | ``\\nu_e / \\bar\\nu_e`` ratio uncertainty  |
| `atm_flux_numunumubar_sigma`       | ``\\nu_\\mu / \\bar\\nu_\\mu`` ratio uncertainty |
| `atm_flux_nuenumu_sigma`           | ``\\nu_e / \\nu_\\mu`` ratio uncertainty    |
| `atm_flux_delta_spectral_index`    | Spectral index tilt                       |
| `atm_flux_uphorizontal_sigma`      | Up/horizontal anisotropy                  |
| `atm_flux_updown_sigma`            | Up/down asymmetry                         |

All sigma parameters are centred at 0 with unit Gaussian priors (truncated at ±3).

See [`BarrEnergyBands`](@ref) for a variant that splits each flux-ratio uncertainty into
independent sub-GeV/1-10 GeV/\\>10 GeV energy-range parameters with additional
coszen-dependent shaping.
"""
struct Barr <: FluxSystematicsModel end

"""
    BarrEnergyBands <: FluxSystematicsModel

Barr systematic uncertainty model for atmospheric neutrino fluxes, with each flux-ratio
uncertainty split into three independent energy-range parameters.

Like [`Barr`](@ref), but each flux-ratio uncertainty is split into three independent
energy-range parameters (`_lo` for sub-GeV, `_mid` for 1–10 GeV, `_hi` for >10 GeV), and
the coszen-dependent shape of the modulation within each range is set by the helper
functions `fun_nuenuebar`, `fun_numunumubar`, and `fun_numunue`. The systematics cover:

| Parameter                                           | Description                               |
|:---------------------------------------------------- |:----------------------------------------- |
| `atm_flux_nuenuebar_sigma_lo/_mid/_hi`               | ``\\nu_e / \\bar\\nu_e`` ratio uncertainty, per energy range |
| `atm_flux_numunumubar_sigma_lo/_mid/_hi`             | ``\\nu_\\mu / \\bar\\nu_\\mu`` ratio uncertainty, per energy range |
| `atm_flux_nuenumu_sigma_lo/_mid/_hi`                 | ``\\nu_e / \\nu_\\mu`` ratio uncertainty, per energy range |
| `atm_flux_delta_spectral_index`                      | Spectral index tilt                       |
| `atm_flux_uphorizontal_sigma`                        | Up/horizontal anisotropy                  |
| `atm_flux_updown_sigma`                              | Up/down asymmetry                         |

All sigma parameters are centred at 0 with unit Gaussian priors (truncated at ±3).
"""
struct BarrEnergyBands <: FluxSystematicsModel end

"""
    AtmFluxConfig{F, S}

Configuration for the atmospheric neutrino flux module.

# Fields
- `nominal_model::F = HKKM()`: nominal flux prediction model ([`NominalFluxModel`](@ref)).
- `systematics_model::S = Barr()`: systematic uncertainty model ([`FluxSystematicsModel`](@ref)).
"""
@kwdef struct AtmFluxConfig{F<:NominalFluxModel, S<:FluxSystematicsModel}
    nominal_model::F = HKKM()
    systematics_model::S = Barr()
end

"""
    AtmFlux <: Newtrinos.Physics

Configured atmospheric flux physics module, returned by [`configure`](@ref).

# Fields
- `cfg::AtmFluxConfig`: the configuration used to build this module.
- `params::NamedTuple`: default systematic parameter values.
- `priors::NamedTuple`: prior distributions for each systematic parameter.
- `nominal_flux::Function`: closure
  `nominal_flux(energy, coszen) -> Table` returning the unoscillated flux on a
  fine ``(E, \\cos\\theta_z)`` grid.
- `sys_flux::Function`: closure
  `sys_flux(flux, params) -> NamedTuple` applying systematic modifications to the
  nominal flux and returning per-flavour flux arrays.
"""
@kwdef struct AtmFlux{Tcfg<:AtmFluxConfig, Tparams<:NamedTuple, Tpriors<:NamedTuple, Tnominal_flux<:Function, Tsys_flux<:Function} <: Newtrinos.Physics
    # one type parameter per field that would otherwise be abstract (`Function`, `NamedTuple`, ...), so that calls
    # through the fields, and everything computed from their results, are inferred
    cfg::Tcfg
    params::Tparams
    priors::Tpriors
    nominal_flux::Tnominal_flux
    sys_flux::Tsys_flux
end

"""
    configure(cfg::AtmFluxConfig=AtmFluxConfig()) -> AtmFlux

Create a fully configured atmospheric flux physics module.

# Arguments
- `cfg::AtmFluxConfig`: flux configuration (defaults to [`HKKM`](@ref) nominal model with
  [`Barr`](@ref) systematics).

# Returns
An [`AtmFlux`](@ref) instance.

# Examples
```julia
using Newtrinos

# Default South Pole flux
flux_physics = Newtrinos.atm_flux.configure()

# Another site: Kamioka, solar minimum (tables shipped in src/physics)
flux_physics = Newtrinos.atm_flux.configure(
    AtmFluxConfig(nominal_model=HKKM(fname="kam-ally-20-01-solmin.d"))
)
```
"""
function configure(cfg::AtmFluxConfig=AtmFluxConfig())
    AtmFlux(
        cfg=cfg,
        params = get_params(cfg.systematics_model),
        priors = get_priors(cfg.systematics_model),
        nominal_flux = get_nominal_flux(cfg.nominal_model),
        sys_flux = get_sys_flux(cfg.systematics_model)
        )
end

"""
    get_params(cfg::FluxSystematicsModel) -> NamedTuple

Return the default systematic parameter values for the given flux systematics model.

# Arguments
- `cfg::FluxSystematicsModel`: a [`Barr`](@ref) or [`BarrEnergyBands`](@ref) instance.

# Returns
A `NamedTuple` mapping parameter names to their nominal values (all default to `0.0`).
"""
function get_params(cfg::Barr)
    params = (
        atm_flux_nuenuebar_sigma = 0.,
        atm_flux_numunumubar_sigma = 0.,
        atm_flux_nuenumu_sigma = 0.,
        atm_flux_delta_spectral_index = 0.,
        atm_flux_uphorizontal_sigma = 0.,
        atm_flux_updown_sigma = 0.,
        )
end

"""
    get_params(cfg::BarrEnergyBands) -> NamedTuple

Return the default systematic parameter values for the [`BarrEnergyBands`](@ref) model.

# Returns
A `NamedTuple` mapping parameter names to their nominal values (all default to `0.0`),
covering the `_lo`/`_mid`/`_hi` energy-range variants of the ``\\nu_e/\\bar\\nu_e``,
``\\nu_\\mu/\\bar\\nu_\\mu``, and ``\\nu_e/\\nu_\\mu`` ratio uncertainties, plus the
spectral index, up/horizontal, and up/down parameters.
"""
function get_params(cfg::BarrEnergyBands)
    params = (
        atm_flux_nuenuebar_sigma_lo = 0.,
        atm_flux_nuenuebar_sigma_mid = 0.,
        atm_flux_nuenuebar_sigma_hi = 0.,
        atm_flux_numunumubar_sigma_lo = 0.,
        atm_flux_numunumubar_sigma_mid = 0.,
        atm_flux_numunumubar_sigma_hi = 0.,
        atm_flux_nuenumu_sigma_lo = 0.,
        atm_flux_nuenumu_sigma_mid = 0.,
        atm_flux_nuenumu_sigma_hi = 0.,
        atm_flux_delta_spectral_index = 0.,
        atm_flux_uphorizontal_sigma = 0.,
        atm_flux_updown_sigma = 0.,
        )
end

"""
    get_priors(cfg::FluxSystematicsModel) -> NamedTuple

Return prior distributions for each flux systematic parameter.

All sigma parameters use `Truncated(Normal(0, 1), -3, 3)` and the spectral index uses
`Truncated(Normal(0, 0.1), -0.3, 0.3)`.

# Arguments
- `cfg::FluxSystematicsModel`: a [`Barr`](@ref) or [`BarrEnergyBands`](@ref) instance.

# Returns
A `NamedTuple` of `Symbol => Distribution` priors.
"""
function get_priors(cfg::Barr)
    priors = (
        atm_flux_nuenuebar_sigma = Truncated(Normal(0., 1.), -3, 3),
        atm_flux_numunumubar_sigma = Truncated(Normal(0., 1.), -3, 3),
        atm_flux_nuenumu_sigma = Truncated(Normal(0., 1.), -3, 3),
        atm_flux_delta_spectral_index = Truncated(Normal(0., 0.1), -0.3, 0.3),
        atm_flux_uphorizontal_sigma = Truncated(Normal(0., 1.), -3, 3),
        atm_flux_updown_sigma = Truncated(Normal(0., 1.), -3, 3),
        )
end

"""
    get_priors(cfg::BarrEnergyBands) -> NamedTuple

Return prior distributions for each flux systematic parameter of the
[`BarrEnergyBands`](@ref) model.

All sigma parameters (including the `_lo`/`_mid`/`_hi` energy-range variants) use
`Truncated(Normal(0, 1), -3, 3)` and the spectral index uses
`Truncated(Normal(0, 0.1), -0.3, 0.3)`.

# Returns
A `NamedTuple` of `Symbol => Distribution` priors.
"""
function get_priors(cfg::BarrEnergyBands)
    priors = (
        atm_flux_nuenuebar_sigma_lo = Truncated(Normal(0., 1.), -3, 3),
        atm_flux_nuenuebar_sigma_mid = Truncated(Normal(0., 1.), -3, 3),
        atm_flux_nuenuebar_sigma_hi = Truncated(Normal(0., 1.), -3, 3),
        atm_flux_numunumubar_sigma_lo = Truncated(Normal(0., 1.), -3, 3),
        atm_flux_numunumubar_sigma_mid = Truncated(Normal(0., 1.), -3, 3),
        atm_flux_numunumubar_sigma_hi = Truncated(Normal(0., 1.), -3, 3),
        atm_flux_nuenumu_sigma_lo = Truncated(Normal(0., 1.), -3, 3),
        atm_flux_nuenumu_sigma_mid = Truncated(Normal(0., 1.), -3, 3),
        atm_flux_nuenumu_sigma_hi = Truncated(Normal(0., 1.), -3, 3),
        atm_flux_delta_spectral_index = Truncated(Normal(0., 0.1), -0.3, 0.3),
        atm_flux_uphorizontal_sigma = Truncated(Normal(0., 1.), -3, 3),
        atm_flux_updown_sigma = Truncated(Normal(0., 1.), -3, 3),
        )
end

"""
    get_hkkm_flux(filename) -> OrderedDict{Symbol, Extrapolation}

Read an HKKM flux table and return cubic-spline interpolations for each flavour.

Parses the fixed-format `.d` file into 20 cosine-zenith chunks of 101 energy bins each,
then builds 2D cubic-spline interpolations over ``(\\log_{10}(E/\\text{GeV}),\\, \\cos\\theta_z)``.

# Arguments
- `filename::String`: absolute path to the HKKM flux data file.

# Returns
An `OrderedDict` with keys `:numu`, `:numubar`, `:nue`, `:nuebar`, each mapping to a
`Interpolations.Extrapolation` with linear extrapolation boundary conditions.
"""
function get_hkkm_flux(filename)    

    table = readdlm(filename)
    flux_chunks = Matrix{Float32}[]
    for i in 19:-1:0
        idx = i*103 + 3: (i+1)*103
        push!(flux_chunks, Float32.(table[idx, 2:5]))
    end
    
    log10_energy_flux_values = LinRange(-1, 4, 101)
    
    cz_flux_bins = LinRange(-1, 1, 21);
    energy_flux_values = 10 .^ log10_energy_flux_values;
    
    cz_flux_values = LinRange(-0.95, 0.95, 20);
    
    hkkm_flux = permutedims(stack(flux_chunks), [1, 3, 2]);
    
    flux = OrderedDict{Symbol, Interpolations.Extrapolation}()
    
    flux[:numu] = cubic_spline_interpolation((log10_energy_flux_values, cz_flux_values), hkkm_flux[:, :, 1], extrapolation_bc = Line());
    flux[:numubar] = cubic_spline_interpolation((log10_energy_flux_values, cz_flux_values), hkkm_flux[:, :, 2], extrapolation_bc = Line());
    flux[:nue] = cubic_spline_interpolation((log10_energy_flux_values, cz_flux_values), hkkm_flux[:, :, 3], extrapolation_bc = Line());
    flux[:nuebar] = cubic_spline_interpolation((log10_energy_flux_values, cz_flux_values), hkkm_flux[:, :, 4], extrapolation_bc = Line());

    return flux
end

"""
    get_nominal_flux(cfg::NominalFluxModel) -> Function

Construct the nominal flux closure for the given flux model.

For [`HKKM`](@ref), returns a function `nominal_flux(energy, coszen) -> Table` that
evaluates the HKKM spline interpolations on a meshgrid of `energy` [GeV] and `coszen`
values. The returned `Table` contains columns `true_energy`, `log10_true_energy`,
`true_coszen`, and per-flavour flux values (`:numu`, `:numubar`, `:nue`, `:nuebar`).

# Arguments
- `cfg::NominalFluxModel`: a [`HKKM`](@ref) instance.

# Returns
A closure `nominal_flux(energy, coszen) -> Table`.
"""
function get_nominal_flux(cfg::HKKM)
    # load the table and build splines once, not on every call
    flux_splines = get_hkkm_flux(joinpath(datadir, cfg.fname))
    function nominal_flux(energy, coszen)
        # make fine grid
        e_fine_meshgrid = vec(energy .* ones(length(coszen))')
        log10e_fine_meshgrid = log10.(e_fine_meshgrid)
        cz_fine_meshgrid = vec(ones(length(energy)) .* coszen')


        flux = FlexTable(true_energy=e_fine_meshgrid, log10_true_energy=log10e_fine_meshgrid, true_coszen=cz_fine_meshgrid)
        for key in keys(flux_splines)
            setproperty!(flux, key, flux_splines[key].(flux.log10_true_energy, flux.true_coszen))
        end
    
        flux = Table(flux)
        end
end

"""
    scale_flux(A, B, scale) -> (mod_A, mod_B)

Scale the ratio between two flux components while conserving their sum.

Given fluxes `A` and `B`, modifies their ratio by the factor `scale` while keeping
``A + B`` constant: ``A' / B' = (A / B) \\cdot \\text{scale}``.

# Arguments
- `A`: flux array for the first component.
- `B`: flux array for the second component.
- `scale`: multiplicative factor applied to the ``A/B`` ratio.

# Returns
A tuple `(mod_A, mod_B)` of rescaled flux arrays.
"""
function scale_flux(A, B, scale)
    # scale a ratio between A and B
    r = A ./ B
    total = A .+ B
    mod_B = total ./ (1 .+ r .* scale)
    mod_A = r .* scale .* mod_B
    return mod_A, mod_B  # Returns two separate vectors instead of tuples
end

"""
    uphorizontal(coszen, rel_error) -> Real

Compute the up/horizontal flux anisotropy correction factor.

Models the zenith-dependent flux distortion as the ratio of an ellipse to a circle,
where the ellipse semi-axes are `a = 1/rel_error` and `b = rel_error`.

# Arguments
- `coszen`: cosine of the zenith angle.
- `rel_error`: relative error parameter controlling the ellipticity.

# Returns
A multiplicative correction factor for the flux.
"""
function uphorizontal(coszen, rel_error)
    # ratio of an ellipse to a circle
    b = rel_error
    a = 1/rel_error
    1 / sqrt((b^2 - a^2) * coszen^2 + a^2)
end

"""
    updown(coszen, up_down_ratio) -> AbstractArray

Compute the up/down flux asymmetry correction factor.

Uses a smooth ``\\tanh(3\\,\\cos\\theta_z)`` transition to interpolate between
`1/up_down_ratio` (upgoing, ``\\cos\\theta_z = -1``) and `up_down_ratio` (downgoing,
``\\cos\\theta_z = +1``).

# Arguments
- `coszen`: cosine of the zenith angle (scalar or array).
- `up_down_ratio`: flux modification factor for downgoing neutrinos (its inverse applies to upgoing ones).

# Returns
A multiplicative correction factor array.
"""
function updown(coszen, up_down_ratio)
    # Smooth transition function: ranges from -1 (upgoing, coszen = -1) to +1 (downgoing, coszen = +1)
    transition = tanh.(3 * coszen)
    # Interpolate between 1/up_down_ratio and up_down_ratio
    scale = (1 ./ up_down_ratio).^(0.5 * (1 .- transition)) .* (up_down_ratio).^(0.5 * (1 .+ transition))
    return scale
end

fun_numunumubar(cz, u) = (u / 0.77896) .* (1 .- 0.5 .* exp.(-abs.(cz).^1.75 ./ 0.3))
fun_numunue(cz, u) = fun_numunumubar(cz, u)
# Zenith shape of the nue/nuebar uncertainty (Barr et al. 2006, Fig. 8): u * (1 - c g(cz)) / (1 - c I), with
# g = exp(-|cz|^1.75 / 0.5) and I = ∫₀¹ g = 0.566, so that the mean over cos θ_z is u. The depth of the horizontal dip,
# c = 17 u^1.7 / (1 + 9.62 u^1.7), grows towards 17/9.62 > 1 for large u (E ≳ 350 GeV), where the uncertainty would turn
# negative near the horizon; it is capped at 0.6, the horizontal/vertical ratio ≈ 0.44 of Barr's Fig. 8c (E > 30 GeV).
# Below the cap (E ≲ 100 GeV) this agrees with the previous closed form (1 + 9.62 u^1.7) u - 17 u^2.7 g to 1e-4 (17 I = 9.622).
const NUENUEBAR_ZENITH_I = 0.5659861219196888
const NUENUEBAR_ZENITH_CMAX = 0.6
function fun_nuenuebar(cz, u)
    c = min.(17 .* u.^1.7 ./ (1 .+ 9.62 .* u.^1.7), NUENUEBAR_ZENITH_CMAX)
    u .* (1 .- c .* exp.(-abs.(cz).^1.75 ./ 0.5)) ./ (1 .- c .* NUENUEBAR_ZENITH_I)
end

"""
    get_sys_flux(cfg::FluxSystematicsModel) -> Function

Construct the systematic flux modification closure for the given systematics model.

For [`Barr`](@ref), returns a function `sys_flux(flux, params) -> NamedTuple` that applies
the following energy- and zenith-dependent corrections to the nominal flux:

1. **Spectral tilt**: ``(E / E_\\text{pivot})^{\\Delta\\gamma}`` with
   ``E_\\text{pivot} \\approx 24.1`` GeV.
2. **``\\nu_e / \\bar\\nu_e`` ratio** scaling via [`scale_flux`](@ref).
3. **``\\nu_\\mu / \\bar\\nu_\\mu`` ratio** scaling via [`scale_flux`](@ref).
4. **``\\nu_e / \\nu_\\mu`` ratio** scaling via [`scale_flux`](@ref).
5. **Up/down asymmetry** via [`updown`](@ref).
6. **Up/horizontal anisotropy** via [`uphorizontal`](@ref) (separate polynomial
   uncertainty fits for ``\\nu_e`` and ``\\nu_\\mu``).

# Arguments
- `cfg::FluxSystematicsModel`: a [`Barr`](@ref) instance.

# Returns
A closure `sys_flux(flux, params) -> NamedTuple{(:nue, :numu, :nuebar, :numubar)}` of
modified flux arrays.
"""
function get_sys_flux(cfg::Barr)
    function sys_flux(flux, params)
        # One fused pass over the grid (see `_barr_point`) instead of ~40 full-size temporaries
        r = _barr_point.(flux.true_energy, flux.log10_true_energy, flux.true_coszen,
                         flux.nue, flux.numu, flux.nuebar, flux.numubar, Ref(params))
        return (nue=getindex.(r, 1), numu=getindex.(r, 2), nuebar=getindex.(r, 3), numubar=getindex.(r, 4))
    end
end

# scale_flux for a single grid point: modify the A/B ratio by `scale` keeping A + B fixed
@inline function _scale_flux1(A, B, scale)
    r = A / B
    total = A + B
    mod_B = total / (1 + r * scale)
    mod_A = r * scale * mod_B
    return mod_A, mod_B
end

# updown for a single grid point
@inline function _updown1(coszen, up_down_ratio)
    transition = tanh(3 * coszen)
    (1 / up_down_ratio)^(0.5 * (1 - transition)) * (up_down_ratio)^(0.5 * (1 + transition))
end

# Barr systematics at one (E, cosθ) grid point; same operations, in the same order, as the
# array formulation (spectral tilt, ν/ν̄ and νe/νμ ratios, up/down, up/horizontal).
@inline function _barr_point(e, log10e, cz, nue, numu, nuebar, numubar, params)
    # spectral
    f_spectral_shift = (e / 24.0900951261) ^ params.atm_flux_delta_spectral_index

    # all coefficients below come from fits to the Figs. 7 & 9 in Uncertainties in Atmospheric Neutrino Fluxes by Barr & Robbins

    # nue - nuebar
    uncert = ((0.73 * e)^(0.59) + 4.8) / 100.
    flux_nue1, flux_nuebar1 = _scale_flux1(nue, nuebar, 1. + (params.atm_flux_nuenuebar_sigma * uncert))

    # numu - numubar
    uncert = ((9.6 * e)^(0.41) - 0.8) / 100.
    flux_numu1, flux_numubar1 = _scale_flux1(numu, numubar, 1. + (params.atm_flux_numunumubar_sigma * uncert))

    # nue - numu
    uncert = ((0.051 * e)^(0.63) + 0.73) / 100.
    flux_nue2, flux_numu2 = _scale_flux1(flux_nue1, flux_numu1, 1. + (params.atm_flux_nuenumu_sigma * uncert))
    flux_nuebar2, flux_numubar2 = _scale_flux1(flux_nuebar1, flux_numubar1, 1. + (params.atm_flux_nuenumu_sigma * uncert))

    # up/down
    uncert = max(0., 7 / (1 + (e / 0.5)^2)) / 100.
    f_updown = _updown1(cz, 1 + uncert * params.atm_flux_updown_sigma)

    # up/horizontal
    # nue
    uncert = (-0.43*log10e^5 + 1.17*log10e^4 + 0.89*log10e^3 - 0.36*log10e^2 - 1.59*log10e + 1.96) / 100.
    f_uphorizontal = uphorizontal(cz, 1 + uncert * params.atm_flux_uphorizontal_sigma)
    flux_nue3 = flux_nue2 * f_spectral_shift * f_uphorizontal * f_updown
    flux_nuebar3 = flux_nuebar2 * f_spectral_shift * f_uphorizontal * f_updown

    # numu
    uncert = (-0.16*log10e^5 + 0.45*log10e^4 + 0.48*log10e^3 + 0.17*log10e^2 - 1.88*log10e + 1.88) / 100.
    f_uphorizontal = uphorizontal(cz, 1 + uncert * params.atm_flux_uphorizontal_sigma)
    flux_numu3 = flux_numu2 * f_spectral_shift * f_uphorizontal * f_updown
    flux_numubar3 = flux_numubar2 * f_spectral_shift * f_uphorizontal * f_updown

    return (flux_nue3, flux_numu3, flux_nuebar3, flux_numubar3)
end

"""
    get_sys_flux(cfg::BarrEnergyBands) -> Function

Construct the systematic flux modification closure for the [`BarrEnergyBands`](@ref)
model.

Returns a function `sys_flux(flux, params) -> NamedTuple` that applies the following
energy- and zenith-dependent corrections to the nominal flux:

1. **Spectral tilt**: ``(E / E_\\text{pivot})^{\\Delta\\gamma}`` with
   ``E_\\text{pivot} \\approx 24.1`` GeV.
2. **``\\nu_e / \\bar\\nu_e`` ratio** scaling via [`scale_flux`](@ref), with the sigma
   selected per energy range (sub-GeV/1–10 GeV/>10 GeV via `mask_lo`/`mask_mid`/`mask_hi`)
   and its coszen dependence shaped by `fun_nuenuebar`.
3. **``\\nu_\\mu / \\bar\\nu_\\mu`` ratio** scaling via [`scale_flux`](@ref), with the sigma
   selected per energy range and its coszen dependence shaped by `fun_numunumubar`.
4. **``\\nu_e / \\nu_\\mu`` ratio** scaling via [`scale_flux`](@ref), with the sigma
   selected per energy range and its coszen dependence shaped by `fun_numunue`.
5. **Up/down asymmetry** via [`updown`](@ref).
6. **Up/horizontal anisotropy** via [`uphorizontal`](@ref) (separate polynomial
   uncertainty fits for ``\\nu_e`` and ``\\nu_\\mu``).

# Returns
A closure `sys_flux(flux, params) -> NamedTuple{(:nue, :numu, :nuebar, :numubar)}` of
modified flux arrays.
"""
function get_sys_flux(cfg::BarrEnergyBands)
    function sys_flux(flux, params)

        e = flux.true_energy
        log10e = flux.log10_true_energy
        cz = flux.true_coszen

        # Energy range masks: sub-GeV (E < 1), 1-10 GeV, >10 GeV
        mask_lo = e .< 1
        mask_hi = e .>= 10
        mask_mid = .!mask_lo .& .!mask_hi

        # spectral
        f_spectral_shift = (e ./ 24.0900951261) .^ params.atm_flux_delta_spectral_index

        # all coefficients below come from fits to the Figs. 7 & 9 in Uncertainties in Atmospheric Neutrino Fluxes by Barr & Robbins

        # nue - nuebar (3 energy ranges, coszen-dependent)
        uncert = ((0.73 * e) .^(0.59) .+ 4.8) / 100.
        eff_sigma = ifelse.(mask_lo, params.atm_flux_nuenuebar_sigma_lo,
                    ifelse.(mask_mid, params.atm_flux_nuenuebar_sigma_mid,
                                      params.atm_flux_nuenuebar_sigma_hi))
        flux_nue1, flux_nuebar1 = scale_flux(flux.nue, flux.nuebar, 1. .+ eff_sigma .* fun_nuenuebar(cz, uncert))

        # numu - numubar (3 energy ranges, coszen-dependent)
        uncert = ((9.6 * e) .^(0.41) .-0.8) / 100.
        eff_sigma = ifelse.(mask_lo, params.atm_flux_numunumubar_sigma_lo,
                    ifelse.(mask_mid, params.atm_flux_numunumubar_sigma_mid,
                                      params.atm_flux_numunumubar_sigma_hi))
        flux_numu1, flux_numubar1 = scale_flux(flux.numu, flux.numubar, 1. .+ eff_sigma .* fun_numunumubar(cz, uncert))

        # nue - numu (3 energy ranges, coszen-dependent)
        uncert = ((0.051 * e) .^(0.63) .+ 0.73) / 100.
        eff_sigma = ifelse.(mask_lo, params.atm_flux_nuenumu_sigma_lo,
                    ifelse.(mask_mid, params.atm_flux_nuenumu_sigma_mid,
                                      params.atm_flux_nuenumu_sigma_hi))
        flux_nue2, flux_numu2 = scale_flux(flux_nue1, flux_numu1, 1. .+ eff_sigma .* fun_numunue(cz, uncert))
        flux_nuebar2, flux_numubar2 = scale_flux(flux_nuebar1, flux_numubar1, 1. .+ eff_sigma .* fun_numunue(cz, uncert))

        #up/down
        uncert = max.(0., 7 ./ (1 .+ (e./0.5) .^2)) / 100.
        f_updown = updown(cz, 1 .+ uncert * params.atm_flux_updown_sigma)

        # up/horizontal
        # nue
        uncert = (-0.43*log10e.^5 .+ 1.17*log10e.^4 .+ 0.89*log10e.^3 .- 0.36*log10e.^2 .- 1.59*log10e .+ 1.96) / 100.
        f_uphorizontal = uphorizontal.(cz, 1 .+ uncert * params.atm_flux_uphorizontal_sigma)
        flux_nue3 = flux_nue2 .* f_spectral_shift .* f_uphorizontal .* f_updown
        flux_nuebar3 = flux_nuebar2 .* f_spectral_shift .* f_uphorizontal .* f_updown

        #numu
        uncert = (-0.16*log10e.^5 .+ 0.45*log10e.^4 .+ 0.48*log10e.^3 .+ 0.17*log10e.^2 .- 1.88*log10e .+ 1.88) / 100.
        f_uphorizontal = uphorizontal.(cz, 1 .+ uncert * params.atm_flux_uphorizontal_sigma)
        flux_numu3 = flux_numu2 .* f_spectral_shift .* f_uphorizontal .* f_updown
        flux_numubar3 = flux_numubar2 .* f_spectral_shift .* f_uphorizontal .* f_updown

        return (nue=flux_nue3, numu=flux_numu3, nuebar=flux_nuebar3, numubar=flux_numubar3)

    end
end


# ------------------------------------------------------------------------------------------------------------------
# daemonflux (Yañez & Fedynitch, Phys. Rev. D 107, 123037 (2023)): atmospheric-muon-calibrated flux with a
# data-driven covariance. Tables of the calibrated flux and of its relative derivatives with respect to the 24
# daemonflux parameters (`daemonflux/daemonflux_generic.h5`, written by `daemonflux/make_daemonflux_tables.py`).
# ------------------------------------------------------------------------------------------------------------------

const DAEMON_FLAVOURS = (:numu, :numubar, :nue, :nuebar)

"""
    Daemonflux <: NominalFluxModel

The muon-calibrated atmospheric neutrino flux of daemonflux (J. P. Yañez, A. Fedynitch, Phys. Rev. D 107, 123037
(2023); MCEq with the GSF cosmic-ray model and the DDM hadronic model, both calibrated on atmospheric muon data) at
its "generic" location, tabulated for 0.112 GeV < E < 10 TeV.

The generic location has no geomagnetic effects, so the flux is the same for up- and down-going directions
(``\\cos\\theta_z \\to |\\cos\\theta_z|``); below a few GeV the site-specific [`HKKM`](@ref) tables are more
appropriate as nominal flux.

# Fields
- `fname::String = "daemonflux/daemonflux_generic.h5"`: table file (relative to the `physics/` data directory).
"""
@kwdef struct Daemonflux <: NominalFluxModel
    fname::String = "daemonflux/daemonflux_generic.h5"
end

"""
    Daemon <: FluxSystematicsModel

daemonflux uncertainties: the flux is varied linearly in the 24 daemonflux parameters (hadron-production knobs
for π±, K±, p and n in four projectile-energy ranges, and six GSF cosmic-ray-flux modes),

``\\Phi(E, \\cos\\theta_z; p) = \\Phi_0(E, \\cos\\theta_z)\\,\\bigl(1 + \\sum_k p_k R_k(E, |\\cos\\theta_z|)\\bigr)``,

where ``R_k`` is the relative change of the daemonflux flux for a one-standard-deviation shift of parameter `k`, per
flavour. The parameters form one vector `atm_flux_daemon` (in units of their calibrated standard deviations,
nominal 0) with the correlated prior `MvNormal(0, C)`, `C` the correlation matrix of the daemonflux calibration
(see [`daemon_parameter_names`](@ref)). The relative variations are applied to whichever nominal flux is configured
([`HKKM`](@ref) or [`Daemonflux`](@ref)); like daemonflux itself this is exactly linear in the parameters.

# Fields
- `fname::String = "daemonflux/daemonflux_generic.h5"`: table file (relative to the `physics/` data directory).
"""
@kwdef struct Daemon <: FluxSystematicsModel
    fname::String = "daemonflux/daemonflux_generic.h5"
end

# read the daemonflux table; arrays are indexed [log10 E, cos z] (and [.., parameter] for the derivatives)
function read_daemon_table(fname)
    h5open(joinpath(datadir, fname)) do f
        log10e = read(f["log10_energy"])
        cz = read(f["coszen"])
        names = String.(read(f["parameters"]))
        corr = permutedims(read(f["correlation"]))
        flux = NamedTuple{DAEMON_FLAVOURS}(Tuple(permutedims(read(f["$fl/flux"])) for fl in DAEMON_FLAVOURS))
        rel = NamedTuple{DAEMON_FLAVOURS}(Tuple(permutedims(read(f["$fl/relative_derivative"]), (2, 1, 3)) for fl in DAEMON_FLAVOURS))
        (; log10e, cz, names, corr, flux, rel)
    end
end

"""
    daemon_parameter_names(cfg::Daemon=Daemon()) -> Vector{String}

Names of the daemonflux parameters, in the order of the entries of `atm_flux_daemon`.
"""
daemon_parameter_names(cfg::Daemon=Daemon()) = read_daemon_table(cfg.fname).names

# bilinear interpolation on the (log10 E, cos z) grid, constant beyond the tabulated range
function _daemon_interp(grid_x, grid_y, x, y)
    clampx = clamp(x, grid_x[1], grid_x[end]); clampy = clamp(y, grid_y[1], grid_y[end])
    i = clamp(searchsortedlast(grid_x, clampx), 1, length(grid_x) - 1)
    j = clamp(searchsortedlast(grid_y, clampy), 1, length(grid_y) - 1)
    tx = (clampx - grid_x[i]) / (grid_x[i+1] - grid_x[i]); ty = (clampy - grid_y[j]) / (grid_y[j+1] - grid_y[j])
    (i, j, tx, ty)
end
_bilinear(A, (i, j, tx, ty)) = (1 - tx) * (1 - ty) * A[i, j] + tx * (1 - ty) * A[i+1, j] + (1 - tx) * ty * A[i, j+1] + tx * ty * A[i+1, j+1]

function get_nominal_flux(cfg::Daemonflux)
    t = read_daemon_table(cfg.fname)
    logflux = map(f -> log.(f), t.flux)   # interpolate the logarithm of the steeply falling flux
    function nominal_flux(energy, coszen)
        e_fine_meshgrid = vec(energy .* ones(length(coszen))')
        cz_fine_meshgrid = vec(ones(length(energy)) .* coszen')
        flux = FlexTable(true_energy=e_fine_meshgrid, log10_true_energy=log10.(e_fine_meshgrid), true_coszen=cz_fine_meshgrid)
        w = _daemon_interp.(Ref(t.log10e), Ref(t.cz), flux.log10_true_energy, abs.(flux.true_coszen))
        for key in DAEMON_FLAVOURS
            setproperty!(flux, key, exp.(_bilinear.(Ref(logflux[key]), w)))
        end
        Table(flux)
    end
end

get_params(cfg::Daemon) = (atm_flux_daemon = zeros(length(daemon_parameter_names(cfg))),)

# dense correlation matrix (see `solar_flux.ssm_prior` on cholesky of Symmetric and fit-cache hashes)
get_priors(cfg::Daemon) = (atm_flux_daemon = MvNormal(zeros(length(daemon_parameter_names(cfg))),
                                                      Matrix(Symmetric(read_daemon_table(cfg.fname).corr))),)

function get_sys_flux(cfg::Daemon)
    t = read_daemon_table(cfg.fname)
    n = length(t.names)
    # relative derivatives on the grid of a given nominal flux table, computed once per table (experiments that
    # rebuild their nominal table on every call, e.g. with an energy-scale parameter, recompute them each time)
    cache = IdDict{Any, NamedTuple}()
    lk = ReentrantLock()
    function derivatives(flux)
        lock(lk) do
            haskey(cache, flux.true_energy) || length(cache) < 8 || empty!(cache)
            get!(cache, flux.true_energy) do
                w = _daemon_interp.(Ref(t.log10e), Ref(t.cz), flux.log10_true_energy, abs.(flux.true_coszen))
                NamedTuple{DAEMON_FLAVOURS}(Tuple([_bilinear(view(t.rel[fl], :, :, k), wi) for wi in w, k in 1:n] for fl in DAEMON_FLAVOURS))
            end
        end
    end
    function sys_flux(flux, params)
        R = derivatives(flux)
        p = params.atm_flux_daemon
        (nue = flux.nue .* (1 .+ R.nue * p), numu = flux.numu .* (1 .+ R.numu * p),
         nuebar = flux.nuebar .* (1 .+ R.nuebar * p), numubar = flux.numubar .* (1 .+ R.numubar * p))
    end
end

end

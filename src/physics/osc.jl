module osc
using LinearAlgebra
using StaticArrays
using StatsBase
using ArraysOfArrays, StructArrays
using DataStructures
using Distributions
using Interpolations
using ForwardDiff
using ..Newtrinos

export ftype
export Layer
export Path
export Decoherent, Damping, Basic, Spray
export All, Cut
export Vacuum, SI, NSI
export ThreeFlavour, ThreeFlavourXYCP, Sterile, ADD
export OscillationConfig
export EigenMethod, DefaultEigen, decompose
export configure

"""
    ftype

Type alias for `Float64`, used as the default floating-point precision throughout the
oscillation module.
"""
const ftype = Float64

# struct for matter layers
"""
    Layer{T, U}

A spherical shell of matter with uniform proton and neutron number densities.

Used to represent concentric layers of the Earth in the PREM density model
(see [`Newtrinos.earth_layers.EarthLayers`](@ref) in `earth_layers.jl`). A neutrino trajectory through the
Earth is described by a sequence of [`Path`](@ref) segments, each referencing one layer.

# Fields
- `radius::T`: outer radius of the shell [km].
- `p_density::U`: proton number density [mol/cm``^3``].
- `n_density::U`: neutron number density [mol/cm``^3``].
"""
struct Layer{T, U}
    radius::T
    p_density::U
    n_density::U
end

# struct for matter paths
"""
    Path

A single segment of a neutrino propagation path through one matter [`Layer`](@ref).

A full baseline is represented as a `Vector{Path}`, one entry per layer traversed.
For vacuum oscillations the total baseline is simply `sum(segment.length for segment in path)`.

# Fields
- `length::Float64`: segment length [km].
- `layer_idx::Int`: index into the corresponding `StructVector{Layer}`.
"""
struct Path
    length::Float64
    layer_idx::Int
end 

# Physical constants
const N_A = 6.02214076e23 #[mol^-1] (exact, SI 2019)
const G_F = 8.961877245622253e-38 #[eV*cm^3]
const A = sqrt(2) * G_F * N_A
# conversion factor for km/GeV (1/(2*hbar*c))
const F_units = 2.5338653580781976
# um to eV
const umev = 5.067730716156395

# TYPE DEFINITIONS

"""
    PropagationModel

Abstract type governing how neutrino quantum states evolve along the baseline.

Subtypes select different physical approximations for the oscillation amplitude:
- [`Basic`](@ref): standard coherent quantum-mechanical propagation.
- [`Decoherent`](@ref): density-matrix evolution with off-diagonal damping.
- [`Damping`](@ref): amplitude-level low-pass filter with incoherent recovery.
- [`Spray`](@ref): analytic ray-to-spray averaging over nearby energy/angle trajectories.
"""
abstract type PropagationModel end
"""
    Basic <: PropagationModel

Standard coherent quantum-mechanical propagation (no decoherence effects).

The oscillation amplitude is computed as

```math
A_{\\alpha\\beta} = \\bigl(U \\, \\mathrm{diag}\\bigl(e^{-i\\,\\Delta m^2_j\\, L \\,/\\, 4E}\\bigr) \\, U^\\dagger\\bigr)_{\\alpha\\beta}
```

and the transition probability is ``P_{\\alpha\\beta} = |A_{\\alpha\\beta}|^2``.
"""
struct Basic <: PropagationModel end
"""
    Decoherent <: PropagationModel

Propagation with energy-dependent decoherence via density-matrix evolution.

Off-diagonal elements of the density matrix in the mass eigenbasis are damped by

```math
D_{ij} = \\exp\\!\\bigl(-2\\,|\\Delta\\phi_{ij}|\\,\\sigma_e^2\\bigr), \\qquad
\\Delta\\phi_{ij} = \\frac{\\Delta m^2_{ij}\\, L}{4E}
```

after coherent phase evolution at each layer crossing.

# Fields
- `σₑ::Float64 = 0.1`: decoherence strength parameter (dimensionless).
"""
@kwdef struct Decoherent <: PropagationModel 
    σₑ::Float64=0.1
end
"""
    Damping <: PropagationModel

Propagation with a low-pass filter that damps fast-oscillating amplitudes.

Each mass-eigenstate phase factor is multiplied by a decay
``d_j = \\exp(-2\\,|\\phi_j|\\,\\sigma_e^2)`` and the probability is corrected by an
incoherent recovery term ``|U|^2 \\, \\mathrm{diag}(1-d_j^2) \\, |U|^{2\\,\\prime}``.

# Fields
- `σₑ::Float64 = 0.1`: damping strength parameter (dimensionless).
"""
@kwdef struct Damping <: PropagationModel
    σₑ::Float64=0.1
end
"""
    Spray <: PropagationModel

Ray-to-spray oscillation averaging (Maltoni, [arXiv:2308.00037](https://arxiv.org/abs/2308.00037)).

Rather than evaluating the oscillation probability for a single ``(E, \\cos\\theta_z)`` ray,
each ray is treated as the center of a small "spray" of nearby trajectories, and the
probability is analytically averaged over that spray using the diagonalized energy
(and, optionally, zenith-angle) kernel matrices ``K_E``, ``K_\\Theta``. This smooths out
fast-oscillating features that would otherwise need to be resolved by a fine grid,
replacing costly numerical oversampling with a closed-form average. Averaging is
performed jointly across layer boundaries for multi-layer (matter) propagation.

# Fields
- `averaging::Symbol = :gaussian`: shape of the averaging kernel. `:gaussian` applies a
  Gaussian damping envelope in the diagonalized eigenbasis; `:uniform` applies a top-hat
  (unnormalized sinc) envelope.
- `σ_E::Float64 = 0.15`: fractional energy smearing scale, ``\\Delta E / E``, i.e. the
  width of the spray in energy.
- `σ_h::Float64 = 10.0`: production-height smearing scale [km], accounting for the
  spread in atmospheric neutrino production altitude.
"""
@kwdef struct Spray <: PropagationModel
    averaging::Symbol = :gaussian  # :gaussian or :uniform (sinc)
    σ_E::Float64 = 0.15           # fractional energy smearing (ΔE/E)
    σ_h::Float64 = 10.0           # production height uncertainty [km]
end

"""
    StateSelector

Abstract type controlling which mass eigenstates contribute to the coherent oscillation
calculation. Subtypes:
- [`All`](@ref): include every eigenstate (default).
- [`Cut`](@ref): exclude eigenstates above a mass-squared cutoff.
"""
abstract type StateSelector end
"""
    All <: StateSelector

Include all mass eigenstates in the oscillation calculation. This is the default.
"""
struct All <: StateSelector end
"""
    Cut <: StateSelector

Exclude mass eigenstates whose ``\\sqrt{|m^2_j|}`` exceeds a cutoff threshold.

States above the cutoff are averaged incoherently, which is useful for
[`ADD`](@ref) or dark-dimension models where heavy Kaluza-Klein states oscillate
too rapidly to be resolved experimentally.

# Fields
- `cutoff::Float64 = Inf`: mass eigenvalue cutoff [eV]. Default `Inf` keeps all states.
"""
@kwdef struct Cut <: StateSelector
    cutoff::Float64 = Inf
end

"""
    InteractionModel

Abstract type selecting the neutrino-matter interaction model used when propagating
through Earth layers. Subtypes:
- [`Vacuum`](@ref): no matter effects.
- [`SI`](@ref): Standard Interactions (MSW effect).
- [`NSI`](@ref): Non-Standard Interactions.
"""
abstract type InteractionModel end
"""
    Vacuum <: InteractionModel

Vacuum oscillations — no matter effects. Layer densities in [`Layer`](@ref) are ignored;
the baseline is the sum of [`Path`](@ref) segment lengths.
"""
struct Vacuum <: InteractionModel end
"""
    NSI <: InteractionModel

Non-Standard Interactions in matter. Extends the matter Hamiltonian beyond the Standard
Model Wolfenstein potential.
"""
struct NSI <: InteractionModel end
"""
    SI <: InteractionModel

Standard Interactions — coherent forward scattering in matter (the MSW effect).

Adds the Wolfenstein charged-current potential
``V_{CC} = \\sqrt{2}\\, G_F\\, N_e`` to the ``(\\nu_e, \\nu_e)`` element and a
neutral-current potential to all diagonal elements of the effective Hamiltonian.
The sign is flipped for antineutrinos.
"""
struct SI <: InteractionModel end

"""
    EigenMethod

Abstract type selecting the eigendecomposition algorithm for the effective matter
Hamiltonian. Subtypes:
- [`DefaultEigen`](@ref): Julia's built-in `LinearAlgebra.eigen`.
- [`BargerEigen`](@ref) (defined in `barger_eigen.jl`): fast analytic 3×3 decomposition.
"""
abstract type EigenMethod end
"""
    DefaultEigen <: EigenMethod

Use Julia's built-in `LinearAlgebra.eigen` for Hermitian matrix diagonalization.
"""
struct DefaultEigen <: EigenMethod end

"""
    decompose(H::Hermitian, method::EigenMethod) -> Eigen

Eigendecompose the Hermitian Hamiltonian `H` using the selected [`EigenMethod`](@ref).

This is the extension point for custom eigensolvers. To add a new method, define a
subtype of [`EigenMethod`](@ref) and a corresponding `decompose` dispatch.

# Arguments
- `H::Hermitian`: effective Hamiltonian matrix (mass-squared basis or matter-modified).
- `method::EigenMethod`: algorithm selector.

# Returns
An `Eigen` factorization with fields `vectors` and `values`.
"""
decompose(H::Hermitian, ::DefaultEigen) = eigen(H)
decompose(H::Hermitian{T, <:SMatrix{N,N,T}}, ::DefaultEigen) where {T, N} = concrete_eigen(eigen(H), T, Val(N))

# Rebuild a static `Eigen` with concrete field types. For `ForwardDiff.Dual` elements the
# static `eigen` (and 2×2 sub-solves in `fast_eigen`) are not inferable, which would make
# every downstream use in the per-(E, layer, path) loops dynamically dispatched.
# A no-op when the input is already concretely typed.
concrete_eigen(E::Eigen, ::Type{T}, ::Val{N}) where {T, N} =
    Eigen(SVector{N, real(T)}(E.values)::SVector{N, real(T)}, SMatrix{N, N, T}(E.vectors)::SMatrix{N, N, T, N*N})
export DefaultEigen

"""
    FlavourModel

Abstract type selecting the neutrino mass/flavour model.

Each subtype defines its own set of oscillation parameters (mixing angles, mass splittings,
and any BSM quantities) via `get_params` and `get_priors` dispatches, as well as a
`get_matrices` method that returns the mixing matrix ``U`` and mass-squared eigenvalues.

Standard and BSM subtypes:
- [`ThreeFlavour`](@ref): standard three-neutrino oscillations.
- [`ThreeFlavourXYCP`](@ref): three-flavour with shell parametrization of ``\\delta_{CP}``.
- [`Sterile`](@ref): 3+1 sterile neutrino model.
- [`ADD`](@ref): Arkani-Hamed–Dimopoulos–Dvali large extra dimensions.
- `Darkdim_Lambda`, `Darkdim_Masses`, `Darkdim_cas`: dark-dimension model variants.
- ['NND'](@ref): N-Naturalness with Dirac neutrinos. 
- ['NNM'](@ref): N-Naturalness with Majorana neutrinos.
"""
abstract type FlavourModel end
"""
    ThreeFlavour <: FlavourModel

Standard three-flavour neutrino oscillation model.

The PMNS mixing matrix is constructed as
``U_{PMNS} = R_{23}(\\theta_{23}) \\cdot R_{13}(\\theta_{13},\\, \\delta_{CP}) \\cdot R_{12}(\\theta_{12})``
and the oscillation parameters are:

| Parameter   | Description                          | Default           |
|:----------- |:------------------------------------ |:----------------- |
| `θ₁₂`      | Solar mixing angle                   | ``\\arcsin(\\sqrt{0.307})`` |
| `θ₁₃`      | Reactor mixing angle                 | ``\\arcsin(\\sqrt{0.021})`` |
| `θ₂₃`      | Atmospheric mixing angle             | ``\\arcsin(\\sqrt{0.57})``  |
| `δCP`       | Dirac CP-violation phase             | 1.0 rad           |
| `Δm²₂₁`    | Solar mass-squared splitting [eV²]   | ``7.53 \\times 10^{-5}`` |
| `Δm²₃₁`    | Atmospheric mass-squared splitting [eV²] | depends on ordering |

# Fields
- `ordering::Symbol = :NO`: neutrino mass ordering. `:NO` for normal ordering
  (``\\Delta m^2_{31} > 0``), `:IO` for inverted ordering (``\\Delta m^2_{31} < 0``).
"""
@kwdef struct ThreeFlavour <: FlavourModel 
    ordering::Symbol = :NO
end
"""
    ThreeFlavourXYCP <: FlavourModel

Three-flavour model with a shell (Cartesian) parametrization of ``\\delta_{CP}``.

Replaces the scalar `δCP` parameter with a 2-vector `δCPshell` to avoid discontinuities
at the circular boundary ``[0, 2\\pi)`` during gradient-based fitting.

# Fields
- `three_flavour::ThreeFlavour = ThreeFlavour()`: underlying three-flavour configuration.

See also [`ThreeFlavour`](@ref).
"""
@kwdef struct ThreeFlavourXYCP <: FlavourModel
    three_flavour::ThreeFlavour = ThreeFlavour()
end
"""
    Sterile <: FlavourModel

3+1 sterile neutrino model extending the standard three flavours.

Adds a fourth mass eigenstate with mass-squared splitting `Δm²₄₁` and three new mixing
angles `θ₁₄`, `θ₂₄`, `θ₃₄`. The PMNS matrix is extended to 4×4 via

```math
U_{4\\times4} = R_{34}\\, R_{24}\\, R_{14} \\cdot
\\begin{pmatrix} U_{PMNS} & 0 \\\\ 0 & 1 \\end{pmatrix}
```

# Fields
- `three_flavour::ThreeFlavour = ThreeFlavour()`: underlying three-flavour configuration.

See also [`ThreeFlavour`](@ref).
"""
@kwdef struct Sterile <: FlavourModel
    three_flavour::ThreeFlavour = ThreeFlavour()
end
"""
    ADD <: FlavourModel

Arkani-Hamed–Dimopoulos–Dvali (ADD) large extra dimensions model.

Introduces a tower of ``N_{KK}`` Kaluza-Klein excitations for each active neutrino,
yielding a ``3(N_{KK}+1) \\times 3(N_{KK}+1)`` mass matrix. The Dirac mass matrix
is constructed from the PMNS matrix and absolute neutrino masses, with off-diagonal
couplings controlled by the extra-dimension compactification radius.

Additional parameters beyond [`ThreeFlavour`](@ref):

| Parameter    | Description                                  | Default |
|:------------ |:-------------------------------------------- |:------- |
| `m₀`         | Lightest neutrino mass [eV]                 | 0.01    |
| `ADD_radius`  | Extra-dimension compactification radius [μm] | 0.01    |

# Fields
- `three_flavour::ThreeFlavour = ThreeFlavour()`: underlying three-flavour configuration.
- `N_KK::Int = 5`: number of Kaluza-Klein modes to include.

See also [`Cut`](@ref) for excluding heavy KK states from coherent oscillation.
"""
@kwdef struct ADD <: FlavourModel 
    three_flavour::ThreeFlavour = ThreeFlavour()
    N_KK::Int = 5
end

@kwdef struct Darkdim_Lambda <: FlavourModel
    three_flavour::ThreeFlavour = ThreeFlavour()
    N_KK::Int = 5
end

@kwdef struct Darkdim_Masses <: FlavourModel
    three_flavour::ThreeFlavour = ThreeFlavour()
    N_KK::Int = 5
end

@kwdef struct Darkdim_cas <: FlavourModel
    three_flavour::ThreeFlavour = ThreeFlavour()
    N_KK::Int = 5
end

"""
    NND <: FlavourModel
    NNM <: FlavourModel
N-Naturalness models (with N dark dimensions) for Dirac (NND) and Majorana (NNM) neutrinos

Introduce N sectors with increasing Higgs vev and therefore a tower of N neutrinos with increasing mass.
The Dirac mass matrix is constructed from the Yukawa matrix and the Higgs vev expression. 
The off-diagonal coupling respect the unitarity bound.
η is the ratio between intrasector Yukawa coupling/intersector Yukawa coupling, fixed at 1+1/N.
The Majorana mass matrix is the same as Dirac but squared.


Additional parameters beyond [`ThreeFlavour`](@ref):

| Parameter    | Description                                  | Default |
|:------------ |:-------------------------------------------- |:------- |
| `m₀`         | Lightest neutrino mass [eV]                  | 0.01    |
| `N `         |  Number of sectors                           | 50      |
| `r`          |  fine-tuning parameter*                      |1e-8     |

*for fine-tuned placement of the sectors (r=0 completely fine-tuned, r=1 non fined-tuned) 

# Fields
- `three_flavour::ThreeFlavour = ThreeFlavour()`: underlying three-flavour configuration.
"""
@kwdef struct NND <: FlavourModel      
    three_flavour::ThreeFlavour = ThreeFlavour()
end

@kwdef struct NNM <: FlavourModel
    three_flavour::ThreeFlavour = ThreeFlavour()
end

"""
    OscillationConfig{F, I, P, S, E}

Master configuration for the neutrino oscillation probability engine.

Each type parameter selects a different physical model via multiple dispatch.
Construct with keyword arguments and pass to [`configure`](@ref) to obtain a
ready-to-use [`Osc`](@ref) physics module.

# Fields
- `flavour::F = ThreeFlavour()`: neutrino mass/flavour model ([`FlavourModel`](@ref)).
- `interaction::I = Vacuum()`: matter interaction model ([`InteractionModel`](@ref)).
- `propagation::P = Basic()`: propagation mechanism ([`PropagationModel`](@ref)).
- `states::S = All()`: eigenstate selection strategy ([`StateSelector`](@ref)).
- `eigen_method::E = DefaultEigen()`: eigendecomposition algorithm ([`EigenMethod`](@ref)).

# Examples
```julia
# Standard 3-flavour vacuum oscillations (all defaults)
cfg = OscillationConfig()

# Inverted ordering with MSW matter effects
cfg = OscillationConfig(flavour=ThreeFlavour(ordering=:IO), interaction=SI())

# ADD model with decoherence and Barger eigensolver
cfg = OscillationConfig(
    flavour=ADD(N_KK=3),
    interaction=SI(),
    propagation=Decoherent(σₑ=0.05),
    eigen_method=BargerEigen()
)
```
"""
@kwdef struct OscillationConfig{F<:FlavourModel, I<:InteractionModel, P<:PropagationModel, S<:StateSelector, E<:EigenMethod}
    flavour::F = ThreeFlavour()
    interaction::I = Vacuum()
    propagation::P = Basic()
    states::S = All()
    eigen_method::E = DefaultEigen()
end

"""
    Osc <: Newtrinos.Physics

Configured oscillation physics module, returned by [`configure`](@ref).

This struct satisfies the `Newtrinos.Physics` interface and can be passed into any
experiment's `configure(physics=...)` method.

# Fields
- `cfg::OscillationConfig`: the full configuration used to build this module.
- `params::NamedTuple`: default oscillation parameter values (e.g. `θ₁₂`, `Δm²₃₁`, …).
- `priors::NamedTuple`: prior distributions for each parameter.
- `matrices::Function`: closure `matrices(params) -> (U, h)` returning mixing matrix and
  mass-squared eigenvalues.
- `osc_prob::Function`: closure computing oscillation probabilities. See
  [`get_osc_prob`](@ref) for the two call signatures.
"""
@kwdef struct Osc{Tcfg<:OscillationConfig, Tparams<:NamedTuple, Tpriors<:NamedTuple, Tmatrices<:Function, Tosc_prob<:Function, Tsolar_prob<:Function} <: Newtrinos.Physics
    # one type parameter per field that would otherwise be abstract (`Function`, `NamedTuple`, ...), so that calls
    # through the fields, and everything computed from their results, are inferred
    cfg::Tcfg
    params::Tparams
    priors::Tpriors
    matrices::Tmatrices
    osc_prob::Tosc_prob
    solar_prob::Tsolar_prob
end

"""
    configure(cfg::OscillationConfig=OscillationConfig()) -> Osc

Create a fully configured oscillation physics module from the given configuration.

Assembles default parameters, priors, mixing-matrix closure, and oscillation-probability
closure into an [`Osc`](@ref) struct ready for use in experiment forward models.

# Arguments
- `cfg::OscillationConfig`: oscillation configuration (defaults to standard 3-flavour vacuum).

# Returns
An [`Osc`](@ref) instance.

# Examples
```julia
using Newtrinos

# Default 3-flavour vacuum
physics = Newtrinos.osc.configure()

# With matter effects and inverted ordering
physics = Newtrinos.osc.configure(
    OscillationConfig(flavour=ThreeFlavour(ordering=:IO), interaction=SI())
)
```
"""
function configure(cfg::OscillationConfig=OscillationConfig())
    Osc(
        cfg=cfg,
        params = get_params(cfg),
        priors = get_priors(cfg),
        matrices = get_matrices(cfg.flavour, cfg.eigen_method),
        osc_prob = get_osc_prob(cfg),
        solar_prob = SolarProb(cfg)
    )
end


# PARAMS & PRIORS

# for now only the flavour model has any params...to be changed
"""
    get_params(cfg::OscillationConfig) -> NamedTuple
    get_params(cfg::FlavourModel) -> NamedTuple

Return the default oscillation parameter values for the given configuration or flavour model.

Delegates to the flavour-model-specific method. Each [`FlavourModel`](@ref) subtype defines
its own set of parameters (mixing angles, mass splittings, and any BSM quantities).

# Arguments
- `cfg`: an [`OscillationConfig`](@ref) or a [`FlavourModel`](@ref) subtype instance.

# Returns
A `NamedTuple` of `Symbol => Float64` (or `Vector` for shell parameters) with the nominal
parameter values.
"""
get_params(cfg::OscillationConfig) = get_params(cfg.flavour)
"""
    get_priors(cfg::OscillationConfig) -> NamedTuple
    get_priors(cfg::FlavourModel) -> NamedTuple

Return prior distributions for each oscillation parameter.

Delegates to the flavour-model-specific method. Priors are `Distributions.jl` objects
(typically `Uniform` or `LogUniform`) used for sampling and inference.

# Arguments
- `cfg`: an [`OscillationConfig`](@ref) or a [`FlavourModel`](@ref) subtype instance.

# Returns
A `NamedTuple` of `Symbol => Distribution` mapping each parameter to its prior.
"""
get_priors(cfg::OscillationConfig) = get_priors(cfg.flavour)

function get_params(cfg::ThreeFlavour)
    params = OrderedDict()
    params[:θ₁₂] = ftype(asin(sqrt(0.307)))
    params[:θ₁₃] = ftype(asin(sqrt(0.021)))
    params[:θ₂₃] = ftype(asin(sqrt(0.57)))
    params[:δCP] = ftype(1.)
    params[:Δm²₂₁] = ftype(7.53e-5)
    
    if cfg.ordering == :NO
        params[:Δm²₃₁] = ftype(2.4e-3 + params[:Δm²₂₁])
    elseif cfg.ordering == :IO
        params[:Δm²₃₁] = ftype(-2.4e-3)
    else
        throw("Unknown ordering `$(cfg.ordering)`. Must be either :NO or :IO.")
    end
    NamedTuple(params)
end

function get_priors(cfg::ThreeFlavour)
    priors = OrderedDict()
    priors[:θ₁₂] = Uniform(atan(sqrt(0.2)), atan(sqrt(1)))
    priors[:θ₁₃] = Uniform(ftype(0.05), ftype(0.3))
    priors[:θ₂₃] = Uniform(ftype(pi/4 *2/3), ftype(pi/4 *4/3))
    priors[:δCP] = Uniform(ftype(0), ftype(2*π))
    priors[:Δm²₂₁] = Uniform(ftype(6.5e-5), ftype(9e-5))
    if cfg.ordering == :NO
        priors[:Δm²₃₁] = Uniform(ftype(2e-3), ftype(3e-3))
    elseif cfg.ordering == :IO
        priors[:Δm²₃₁] = Uniform(ftype(-3e-3), ftype(-2e-3))
    else
        throw("Unknown ordering $ordering. Must be either :NO or :IO.")
    end
    NamedTuple(priors)
end

function get_params(cfg::ThreeFlavourXYCP)
    std = get_params(cfg.three_flavour)
    params = OrderedDict{Symbol, Any}(pairs(std))
    delete!(params, :δCP)
    params[:δCPshell] = [1., 0.]
    #params[:δCPy] = 0.
    NamedTuple(params)
end

function get_priors(cfg::ThreeFlavourXYCP)
    std = get_priors(cfg.three_flavour)
    priors = OrderedDict{Symbol, Distribution}(pairs(std))
    delete!(priors, :δCP)
    priors[:δCPshell] = MvNormal([1,1])
    #priors[:δCPy] = Normal(0., 1.)
    NamedTuple(priors)
end

function get_params(cfg::Sterile)
    std = get_params(cfg.three_flavour)
    params = OrderedDict(pairs(std))
    params[:Δm²₄₁] = 1
    params[:θ₁₄] = 0.1
    params[:θ₂₄] = 0.1
    params[:θ₃₄] = 0.1
    NamedTuple(params)
end

function get_priors(cfg::Sterile)
    std = get_priors(cfg.three_flavour)
    priors = OrderedDict{Symbol, Distribution}(pairs(std))
    priors[:Δm²₄₁] = Uniform(0.1, 10.)
    priors[:θ₁₄] = Uniform(0., 1.)
    priors[:θ₂₄] = Uniform(0., 1.)
    priors[:θ₃₄] = Uniform(0., 1.)
    NamedTuple(priors)
end
    
function get_params(cfg::ADD)
    std = get_params(cfg.three_flavour)
    params = OrderedDict(pairs(std))
    params[:m₀] = ftype(0.01)
    params[:ADD_radius] = ftype(1e-2)
    NamedTuple(params)
end

function get_priors(cfg::ADD)
    std = get_priors(cfg.three_flavour)
    priors = OrderedDict{Symbol, Distribution}(pairs(std))
    priors[:m₀] = LogUniform(ftype(1e-3),ftype(1))
    priors[:ADD_radius] = LogUniform(ftype(1e-3),ftype(1))
    NamedTuple(priors)
end

function get_params(cfg::Darkdim_Lambda)
    std = get_params(cfg.three_flavour)
    params = OrderedDict(pairs(std))
    pop!(params, :Δm²₂₁)
    pop!(params, :Δm²₃₁)
    params[:Darkdim_radius] = 0.1
    params[:ca1] = ftype(1e-5)
    params[:ca2] = ftype(1e-5)
    params[:ca3] = ftype(1e-5)
    params[:λ₁] = ftype(1.)
    params[:λ₂] = ftype(1.)
    params[:λ₃] = ftype(1.)
    NamedTuple(params)
end

function get_priors(cfg::Darkdim_Lambda)
    std = get_priors(cfg.three_flavour)
    priors = OrderedDict{Symbol, Distribution}(pairs(std))
    pop!(priors, :Δm²₂₁)
    pop!(priors, :Δm²₃₁)
    priors[:Darkdim_radius] = LogUniform(ftype(1e-1),ftype(10))
    priors[:ca1] = Uniform(ftype(1e-5), ftype(10))
    priors[:ca2] = Uniform(ftype(1e-5), ftype(10))
    priors[:ca3] = Uniform(-ftype(10), -ftype(1e-5))
    priors[:λ₁] = Uniform(ftype(0), ftype(10))
    priors[:λ₂] = Uniform(ftype(0), ftype(10))
    priors[:λ₃] = Uniform(ftype(0), ftype(10))
    priors = NamedTuple(priors)
    NamedTuple(priors)
end

function get_params(cfg::Darkdim_Masses)
    std = get_params(cfg.three_flavour)
    params = OrderedDict(pairs(std))
    params[:m₀] = ftype(0.01)
    params[:Darkdim_radius] = 0.1
    params[:λ₁] = ftype(1.)
    params[:λ₂] = ftype(1.)
    params[:λ₃] = ftype(1.)
    NamedTuple(params)
end

function get_priors(cfg::Darkdim_Masses)
    std = get_priors(cfg.three_flavour)
    priors = OrderedDict{Symbol, Distribution}(pairs(std))
    priors[:m₀] = LogUniform(ftype(1e-3),ftype(1))
    priors[:Darkdim_radius] = LogUniform(ftype(1e-1),ftype(10))
    priors[:λ₁] = Uniform(ftype(0), ftype(1))
    priors[:λ₂] = Uniform(ftype(0), ftype(1))
    priors[:λ₃] = Uniform(ftype(0), ftype(1))
    priors = NamedTuple(priors)
    NamedTuple(priors)
end

function get_params(cfg::Darkdim_cas)
    std = get_params(cfg.three_flavour)
    params = OrderedDict(pairs(std))
    params[:m₀] = ftype(0.01)
    params[:Darkdim_radius] = 0.1
    params[:ca1] = ftype(1e-5)
    params[:ca2] = ftype(1e-5)
    params[:ca3] = ftype(1e-5)
    NamedTuple(params)
end

function get_priors(cfg::Darkdim_cas)
    std = get_priors(cfg.three_flavour)
    priors = OrderedDict{Symbol, Distribution}(pairs(std))
    priors[:m₀] = LogUniform(ftype(1e-3),ftype(1))
    priors[:Darkdim_radius] = LogUniform(ftype(1e-1),ftype(10))
    priors[:ca1] = Uniform(ftype(1e-5), ftype(10))
    priors[:ca2] = Uniform(ftype(1e-5), ftype(10))
    priors[:ca3] = Uniform(-ftype(10), -ftype(1e-5))
    priors = NamedTuple(priors)
    NamedTuple(priors)
end



function get_params(cfg::NND)  #N-Naturalness Dirac
    std = get_params(cfg.three_flavour)
    params = OrderedDict(pairs(std))
    params[:m₀] = ftype(0.01)
    params[:N] = ftype(50)
    params[:r] = ftype(1e-8)
    

    NamedTuple(params)
end

function get_priors(cfg::NND)    #N-Naturalness Dirac
    std = get_priors(cfg.three_flavour)
    priors = OrderedDict{Symbol, Distribution}(pairs(std))
    priors[:m₀] = LogUniform(ftype(1e-6),ftype(1e-1))
    priors[:N] = DiscreteUniform(ftype(2),ftype(5000))
    priors[:r] = LogUniform(ftype(1e-6),ftype(1))
  
    NamedTuple(priors)
end

   
function get_params(cfg::NNM)  #N-Naturalness Majorana
    std = get_params(cfg.three_flavour)
    params = OrderedDict(pairs(std))
   
    params[:m₀] = ftype(0.01)
    params[:N] = ftype(50)
    params[:r] = ftype(1e-8)
  
    
    NamedTuple(params)
end

function get_priors(cfg::NNM)    #N-Naturalness Majorana
    std = get_priors(cfg.three_flavour)
    priors = OrderedDict(pairs(std))
    priors = OrderedDict{Symbol, Distribution}(pairs(std))
    priors[:m₀] = LogUniform(ftype(1e-6),ftype(1e-1))
    priors[:N] = DiscreteUniform(ftype(2),ftype(5000))
    priors[:r] = LogUniform(ftype(1e-6),ftype(1))
   

    NamedTuple(priors)
end

"""
    get_PMNS(params) -> SMatrix{3,3}

Construct the ``3 \\times 3`` PMNS leptonic mixing matrix from oscillation parameters.

The matrix is built as

```math
U_{PMNS} = R_{23}(\\theta_{23}) \\;\\cdot\\; R_{13}(\\theta_{13},\\, \\delta_{CP}) \\;\\cdot\\; R_{12}(\\theta_{12})
```

where each rotation matrix uses `zero(T)` / `one(T)` to preserve `ForwardDiff.Dual`
number types for automatic differentiation.

# Arguments
- `params::NamedTuple`: must contain `θ₂₃`, `θ₁₃`, `θ₁₂`, and `δCP`.

# Returns
`SMatrix{3,3,Complex{T}}` — the PMNS mixing matrix, where `T` is inferred from the
parameter types.
"""
function get_PMNS(params)
    T = typeof(params.θ₂₃)
    U1 = SMatrix{3,3}(one(T), zero(T), zero(T), zero(T), cos(params.θ₂₃), -sin(params.θ₂₃), zero(T), sin(params.θ₂₃), cos(params.θ₂₃))
    T = typeof(params.θ₁₃)
    U2 = SMatrix{3,3}(cos(params.θ₁₃), zero(T), -sin(params.θ₁₃)*cis(params.δCP), zero(T), one(T), zero(T), sin(params.θ₁₃)*cis(-params.δCP), zero(T), cos(params.θ₁₃))
    T = typeof(params.θ₁₂)
    U3 = SMatrix{3,3}(cos(params.θ₁₂), -sin(params.θ₁₂), zero(T), sin(params.θ₁₂), cos(params.θ₁₂), zero(T), zero(T), zero(T), one(T))
    U = U1 * U2 * U3
end

"""
    get_abs_masses(params) -> (m1, m2, m3)

Compute the absolute neutrino masses from the lightest mass and mass-squared splittings.

For normal ordering (``\\Delta m^2_{31} > 0``): ``m_1 = m_0``,
``m_2 = \\sqrt{\\Delta m^2_{21} + m_0^2}``, ``m_3 = \\sqrt{\\Delta m^2_{31} + m_0^2}``.

For inverted ordering (``\\Delta m^2_{31} < 0``): ``m_3 = m_0``,
``m_1 = \\sqrt{-\\Delta m^2_{31} + m_0^2}``,
``m_2 = \\sqrt{\\Delta m^2_{21} - \\Delta m^2_{31} + m_0^2}``.

# Arguments
- `params::NamedTuple`: must contain `m₀`, `Δm²₂₁`, and `Δm²₃₁`.

# Returns
A tuple `(m1, m2, m3)` of absolute neutrino masses [eV].
"""
function get_abs_masses(params)
    if params.Δm²₃₁ > 0
        m1 = params.m₀
        m2 = sqrt(params.Δm²₂₁ + params.m₀^2)
        m3 = sqrt(params.Δm²₃₁ + params.m₀^2)
    elseif params.Δm²₃₁ < 0
        m1 = sqrt(- params.Δm²₃₁ + params.m₀^2)
        m2 = sqrt(params.Δm²₂₁ - params.Δm²₃₁ + params.m₀^2)
        m3 = params.m₀
    else
        error("Error: Please enter only either 1 for normal or -1 for inverted hierarchy.")
    end
    return m1, m2, m3
end


# Oscillation Kernel Simple
"""
    osc_kernel(U, H, e, l) -> AbstractMatrix

Compute the coherent oscillation amplitude matrix for a single energy and baseline.

Evaluates ``A = U \\, \\mathrm{diag}\\!\\bigl(e^{-i\\, \\phi_j}\\bigr) \\, U^\\dagger``
where ``\\phi_j = \\frac{\\Delta m^2_j \\, L}{4E}`` (in natural units via `F_units`).

# Arguments
- `U::AbstractMatrix{<:Number}`: mixing matrix (unitary, ``n \\times n``).
- `H::AbstractVector{<:Number}`: mass-squared eigenvalues [eV²].
- `e::Real`: neutrino energy [GeV].
- `l::Real`: baseline length [km].

# Returns
An ``n \\times n`` complex amplitude matrix ``A_{\\beta\\alpha}``.
"""
function osc_kernel(U::AbstractMatrix{<:Number}, H::AbstractVector{<:Number}, e::Real, l::Real)
    phase_factors = -F_units * 1im * (l / e) .* H
    U * Diagonal(exp.(phase_factors)) * U'
end

# Oscillation Kernel with Low pass filter
"""
    osc_kernel(U, H, e, l, σₑ) -> (A, decay)

Compute the oscillation amplitude matrix with low-pass damping.

Same as the coherent [`osc_kernel`](@ref) but each phase factor is additionally
multiplied by a decay ``d_j = \\exp(-2\\,|\\phi_j|\\,\\sigma_e^2)``.

# Arguments
- `U::AbstractMatrix{<:Number}`: mixing matrix.
- `H::AbstractVector{<:Number}`: mass-squared eigenvalues [eV²].
- `e::Real`: neutrino energy [GeV].
- `l::Real`: baseline length [km].
- `σₑ::Real`: damping strength parameter.

# Returns
A tuple `(A, decay)` where `A` is the damped amplitude matrix and `decay` is the
per-eigenstate decay vector.
"""
function osc_kernel(U::AbstractMatrix{<:Number}, H::AbstractVector{<:Number}, e::Real, l::Real, σₑ::Real)
    phase_factors = -F_units * (l / e) .* H
    decay = exp.(-2 * abs.(phase_factors) * σₑ^2) #exp.(-abs.(σₑ / e * phase_factors)/2)
    U * Diagonal(exp.(1im * phase_factors) .* decay) * U', decay
end

"""
    compute_matter_matrices(H_eff, e, layer, anti, interaction::SI, eigen_method=DefaultEigen()) -> (U, h)

Add the MSW matter potential to the effective Hamiltonian and diagonalize.

Modifies `H_eff` by adding the Wolfenstein charged-current and neutral-current potentials
for the given [`Layer`](@ref) density, then eigendecomposes the result via
[`decompose`](@ref). Two methods are provided: one for generic `AbstractMatrix` and an
optimized one for `SMatrix{3,3}`.

# Arguments
- `H_eff`: effective Hamiltonian in the flavour basis (``U\\,\\mathrm{diag}(h)\\,U^\\dagger``).
- `e::Real`: neutrino energy [GeV].
- `layer::Layer`: matter layer with proton and neutron densities.
- `anti::Bool`: `true` for antineutrinos (flips potential sign).
- `interaction::SI`: matter interaction selector.
- `eigen_method::EigenMethod`: eigendecomposition algorithm.

# Returns
A tuple `(U_m, h_m)` of matter-modified eigenvectors and eigenvalues.
"""
function compute_matter_matrices(H_eff::AbstractMatrix{<:Number}, e, layer, anti, interaction::SI, eigen_method::EigenMethod=DefaultEigen())
    H = copy(H_eff)
    if anti
        H[1,1] -= A * layer.p_density * 2 * e * 1e9
        for i in 1:3
            H[i,i] += A * layer.n_density * e * 1e9
        end
    else
        H[1,1] += A * layer.p_density * 2 * e * 1e9
        for i in 1:3
            H[i,i] -= A * layer.n_density * e * 1e9
        end
    end
    H = Hermitian(H)
    tmp = decompose(H, eigen_method)
    tmp.vectors, tmp.values
end

function compute_matter_matrices(H_eff::SMatrix{3,3}, e, layer, anti, interaction::SI, eigen_method::EigenMethod=DefaultEigen())
    ve = A * e * 1e9
    if anti
        d1 = ve * (-2 * layer.p_density + layer.n_density)
        dn = ve * layer.n_density
    else
        d1 = ve * (2 * layer.p_density - layer.n_density)
        dn = ve * (-layer.n_density)
    end
    z = zero(d1)
    H_mat = SMatrix{3,3,typeof(d1),9}(d1, z, z, z, dn, z, z, z, dn)  # typed: no eltype promotion (GPU-safe for Duals)
    H = Hermitian(H_eff + H_mat)
    tmp = decompose(H, eigen_method)
    tmp.vectors, tmp.values
end

# --- Spray (ray-to-spray) averaging helpers ---

# Normalized sinc: sinc(x) = sin(πx)/(πx), but here we use unnormalized: sin(x)/x
function _sinc_unnorm(x)
    abs(x) < 1e-8 ? one(x) - x^2/6 : sin(x) / x
end

# (exp(ix) - 1) / (ix) with Taylor expansion for small x (AD-safe)
function _safe_C(x)
    if abs(x) < 1e-6
        # Taylor: 1 + ix/2 - x²/6 - ix³/24 + ...
        return complex(one(real(x))) + 1im * x / 2 - x^2 / 6 - 1im * x^3 / 24
    else
        return (exp(1im * x) - 1) / (1im * x)
    end
end

# dV/dE for standard matter interactions (SI) — same structure as V but without the E factor
function compute_dVdE(layer, anti, interaction::SI, ::Val{3})
    ve = A * 1e9
    if anti
        d1 = ve * (-2 * layer.p_density + layer.n_density)
        dn = ve * layer.n_density
    else
        d1 = ve * (2 * layer.p_density - layer.n_density)
        dn = ve * (-layer.n_density)
    end
    z = zero(d1)
    @SMatrix [d1 z z; z dn z; z z dn]
end

# Generic fallback for non-SMatrix sizes
function compute_dVdE(layer, anti, interaction::SI, ::Val{N}) where N
    ve = A * 1e9
    dVdE = zeros(typeof(ve), N, N)
    if anti
        dVdE[1,1] = ve * (-2 * layer.p_density + layer.n_density)
        for i in 2:min(N, 3)   # NC potential on active flavours only (no sterile/KK states)
            dVdE[i,i] = ve * layer.n_density
        end
    else
        dVdE[1,1] = ve * (2 * layer.p_density - layer.n_density)
        for i in 2:min(N, 3)   # NC potential on active flavours only (no sterile/KK states)
            dVdE[i,i] = ve * (-layer.n_density)
        end
    end
    dVdE
end

# Compute (S̄, K_E, K_Θ) for a single constant-density layer
# K_E encodes energy perturbation; K_Θ encodes path-length (zenith) perturbation
function compute_spray_layer(U_layer, h_layer, dVdE, e, l, dldcz)
    n = length(h_layer)

    # Effective frequencies: ω_n = F_units · h_n / E
    omega = F_units .* h_layer ./ e

    # Evolution matrix S̄
    S = U_layer * Diagonal(exp.(-1im .* omega .* l)) * U_layer'

    # --- K_E (energy perturbation) ---
    # H'_E in eigenbasis: dω/dE = F_units/E · dV/dE_eig - diag(ω)/E
    dVdE_eig = U_layer' * dVdE * U_layer
    H_prime = F_units / e .* dVdE_eig - Diagonal(omega ./ e)

    # C matrix (Eq. 2.5): C_ij = (exp(i·Δω·L)-1)/(i·Δω·L)
    K_E_eig = SMatrix{n,n}(
        ntuple(n*n) do idx
            i, j = (idx - 1) % n + 1, (idx - 1) ÷ n + 1
            x = (omega[i] - omega[j]) * l
            l * H_prime[i, j] * _safe_C(x)
        end
    )
    K_E = U_layer * K_E_eig * U_layer'

    # --- K_Θ (zenith/path-length perturbation) ---
    # Only L changes with cosθ, not the Hamiltonian. K_Θ is diagonal in eigenbasis:
    # K̃_Θ = diag(ω_i · dL/dcosθ)
    K_Theta = U_layer * Diagonal(omega .* dldcz) * U_layer'

    return S, K_E, K_Theta
end

# Multi-layer composition for Spray (Eq. 2.9): S_total = S_N · ... · S_1 (physical order)
# Both K_E and K_Θ follow the same composition rule: K_combined = S_acc†·K_new·S_acc + K_acc
osc_reduce(matter_matrices, spray_data, path, e, propagation::Spray, dldcz_path) =
    _spray_reduce(matter_matrices, spray_data, path, e, dldcz_path)

# Body of the Spray `osc_reduce`, without the (non-isbits) `Spray` argument so kernels can call it
function _spray_reduce(matter_matrices, spray_data, path, e, dldcz_path)
    sec = first(path)
    U1, h1 = matter_matrices[sec.layer_idx]
    init = compute_spray_layer(U1, h1, spray_data[sec.layer_idx], e, sec.length, dldcz_path[1])

    # A fold rather than a loop reassigning static accumulators: Mooncake (v0.5.74) differentiates such loops
    # wrongly (see `path_amplitude`). Same operations in the same order.
    # (`sec_i`, not `sec`: assigning `sec` in the closure would rebind the outer variable and box it, `Core.Box`)
    foldl(2:length(path); init) do (S_acc, KE_acc, KT_acc), i
        sec_i = path[i]
        U_n, h_n = matter_matrices[sec_i.layer_idx]
        S_n, KE_n, KT_n = compute_spray_layer(U_n, h_n, spray_data[sec_i.layer_idx], e, sec_i.length, dldcz_path[i])
        (S_n * S_acc, S_acc' * KE_n * S_acc + KE_acc, S_acc' * KT_n * S_acc + KT_acc)
    end
end

# Compute damping factor for given x and averaging type
_spray_damping(x, ::Val{:gaussian}) = exp(-x^2 / 2)
_spray_damping(x, ::Val) = _sinc_unnorm(x / 2)

# Diagonalize K_E (and optionally K_Θ) and compute bin-averaged oscillation probabilities.
# When Delta_CZ > 0: joint E+Θ averaging via density-matrix formalism (handles non-commuting K).
# `averaging` is a Symbol in `Spray`; branch on it here so the core below is fully typed (and
# kernel-callable with a `Val`). Any value other than :gaussian selects the uniform (sinc) kernel.
spray_average(S, K_E, K_Theta, Delta_E, Delta_CZ, averaging::Symbol, eigen_method::EigenMethod=DefaultEigen()) =
    averaging === :gaussian ? spray_average(S, K_E, K_Theta, Delta_E, Delta_CZ, Val(:gaussian), eigen_method) :
                              spray_average(S, K_E, K_Theta, Delta_E, Delta_CZ, Val(:uniform), eigen_method)

function spray_average(S, K_E, K_Theta, Delta_E, Delta_CZ, averaging::Val, eigen_method::EigenMethod=DefaultEigen())
    n = size(S, 1)

    # Diagonalize K_E
    K_E_herm = Hermitian((K_E + K_E') / 2)
    decomp_E = decompose(K_E_herm, eigen_method)
    V_E = SMatrix{n,n}(decomp_E.vectors)
    λ_E = SVector{n}(real.(decomp_E.values))
    SV = S * V_E

    # Energy damping matrix
    G_E = SMatrix{n,n}(
        ntuple(n*n) do idx
            i, j = (idx - 1) % n + 1, (idx - 1) ÷ n + 1
            _spray_damping((λ_E[i] - λ_E[j]) * Delta_E, averaging)
        end
    )

    if iszero(Delta_CZ)
        # E-only averaging (fast path): P[β,α] = [(SV) ρ_E (SV)†]_ββ
        return hcat(ntuple(α -> _spray_column(SV, _spray_rho_E(V_E, G_E, α)), n)...)
    end

    # Joint E+Θ averaging: transform K_Θ into K_E eigenbasis, diagonalize there
    K_Theta_VE = V_E' * Hermitian((K_Theta + K_Theta') / 2) * V_E
    decomp_Θ = decompose(Hermitian((K_Theta_VE + K_Theta_VE') / 2), eigen_method)
    W = SMatrix{n,n}(decomp_Θ.vectors)
    λ_Θ = SVector{n}(real.(decomp_Θ.values))

    # Zenith damping matrix (in W basis within V_E basis)
    G_Θ = SMatrix{n,n}(
        ntuple(n*n) do idx
            i, j = (idx - 1) % n + 1, (idx - 1) ÷ n + 1
            _spray_damping((λ_Θ[i] - λ_Θ[j]) * Delta_CZ, averaging)
        end
    )

    # Density-matrix formalism: for each input flavour α,
    # apply E damping in V_E basis, then Θ damping in W basis.
    # Written as n×n static matrix products (O(n³)) rather than explicit index sums (O(n⁴)).
    Wd = W'
    return hcat(ntuple(n) do α
        A = Wd * _spray_rho_E(V_E, G_E, α) * W      # A = W† ρ_E W
        ρ = W * (G_Θ .* A) * Wd                     # ρ_EΘ = W (G_Θ ⊙ A) W†  (back to V_E basis)
        _spray_column(SV, ρ)
    end...)
end

# ρ_E[p,q] = G_E[p,q] · conj(V_E[α,p]) · V_E[α,q]: energy-damped density matrix of flavour α in the V_E basis
function _spray_rho_E(V_E, G_E, α)
    v = conj(V_E[α, :])
    G_E .* (v * v')
end

# P[β,α] = [(SV) ρ (SV)†]_ββ for all β
function _spray_column(SV, ρ)
    M = SV * ρ
    SVector(ntuple(β -> real(dot(SV[β, :], M[β, :])), size(SV, 1)))
end

# Flavour count as a compile-time Val (a runtime `Val(size(H, 1))` defeats inference)
_val_nflav(::StaticMatrix{N,N}) where N = Val(N)
_val_nflav(H::AbstractMatrix) = Val(size(H, 1))

function matter_osc_per_e(H_eff, e, layers, paths, anti, propagation::Spray, interaction::SI,
                           eigen_method::EigenMethod=DefaultEigen();
                           Delta_E=zero(e), Delta_h=zero(e), dldh_all=nothing)
    matter_matrices = [compute_matter_matrices(H_eff, e, layer, anti, interaction, eigen_method) for layer in layers]
    spray_data = [compute_dVdE(layer, anti, interaction, _val_nflav(H_eff)) for layer in layers]

    n_paths = length(paths)
    p = stack(map(1:n_paths) do idx
        path = paths[idx]
        dldh_path = dldh_all !== nothing ? dldh_all[idx] : zeros(length(path))
        S, K_E, K_Theta = osc_reduce(matter_matrices, spray_data, path, e, propagation, dldh_path)
        spray_average(S, K_E, K_Theta, Delta_E, Delta_h, propagation.averaging, eigen_method)
    end)
end

"""
    osc_reduce(matter_matrices, path, e, propagation) -> Matrix

Combine per-layer oscillation amplitudes along a multi-layer path into a single
transition probability matrix for one energy.

Dispatches on [`PropagationModel`](@ref):
- [`Basic`](@ref): multiplies amplitude matrices across layers, then takes ``|\\cdot|^2``.
- [`Damping`](@ref): multiplies damped amplitudes and adds an incoherent recovery term
  using a path-length-weighted average of ``|U|^2``.

# Arguments
- `matter_matrices`: vector of `(U_m, h_m)` tuples, one per layer (from
  [`compute_matter_matrices`](@ref)).
- `path::Vector{Path}`: sequence of path segments for this baseline.
- `e::Real`: neutrino energy [GeV].
- `propagation::PropagationModel`: propagation model instance.

# Returns
An ``n \\times n`` real matrix of transition probabilities ``P_{\\beta\\alpha}``.
"""
function osc_reduce(matter_matrices, path, e, propagation::Damping)
    res = map(section -> osc_kernel(matter_matrices[section.layer_idx]..., e, section.length, propagation.σₑ), path)
    decay = abs2.(reduce(.*, last.(res)))
    # taking an average mixing matrix along the path to compute the decoherent sum, which is a bold approximation
    w = weights([section.length for section in path])
    P_ave  = mean([abs2.(matter_matrices[section.layer_idx][1]) for section in path], w)
    # Physical order: S_N · ... · S_1 (later layers multiply from the left)
    S_matrices = first.(res)
    S_total = S_matrices[1]
    for i in 2:length(S_matrices)
        S_total = S_matrices[i] * S_total
    end
    p = abs2.(S_total) .+ P_ave * Diagonal(1 .- decay) * P_ave'
end

osc_reduce(matter_matrices, path, e, propagation::Basic) = abs2.(path_amplitude(matter_matrices, path, e))

"""
    path_amplitude(matter_matrices, path, e) -> Matrix

Coherent flavour-basis evolution operator ``S = S_N \\cdots S_1`` along a multi-layer path
at energy `e` [GeV], where ``S_k`` is the [`osc_kernel`](@ref) of the k-th path segment.
"""
function path_amplitude(matter_matrices, path, e)
    # Physical order: S_total = S_N · ... · S_1 (later layers multiply from the left)
    # Path is entry→exit, so each new section's S multiplies from the left.
    # Written as a fold, not as a loop reassigning S: Mooncake (reverse mode, v0.5.74) returns wrong gradients for
    # the loop with an immutable (static) complex accumulator whose kernel is computed in the loop body. Same
    # operations in the same order (bit-identical results), no allocations.
    sec = first(path)
    foldl((S, sec) -> osc_kernel(matter_matrices[sec.layer_idx]..., e, sec.length) * S, Iterators.drop(path, 1);
          init = osc_kernel(matter_matrices[sec.layer_idx]..., e, sec.length))
end
    

"""
    matter_osc_per_e(H_eff, e, layers, paths, anti, propagation, interaction, eigen_method=DefaultEigen()) -> Array

Compute matter-affected oscillation probabilities at a single energy across all paths.

For each [`Layer`](@ref), computes the matter-modified eigensystem via
[`compute_matter_matrices`](@ref), then reduces along each path via
[`osc_reduce`](@ref) (for [`Basic`](@ref)/[`Damping`](@ref)) or via explicit
density-matrix evolution (for [`Decoherent`](@ref)).

# Arguments
- `H_eff`: effective Hamiltonian in the flavour basis.
- `e::Real`: neutrino energy [GeV].
- `layers::StructVector{Layer}`: Earth density layers.
- `paths`: per-baseline layer traversals (`VectorOfVectors{Path}`).
- `anti::Bool`: `true` for antineutrinos.
- `propagation::PropagationModel`: propagation model.
- `interaction::InteractionModel`: matter interaction model.
- `eigen_method::EigenMethod`: eigendecomposition algorithm.

# Returns
An `Array` of shape `(n_flav, n_flav, n_paths)` with ``P_{\\beta\\alpha}`` for each path.
"""
function matter_osc_per_e(H_eff, e, layers, paths, anti, propagation::Union{Basic, Damping}, interaction, eigen_method::EigenMethod=DefaultEigen())
    matter_matrices = [compute_matter_matrices(H_eff, e, layer, anti, interaction, eigen_method) for layer in layers]
    p = stack(map(path -> osc_reduce(matter_matrices, path, e, propagation), paths))
end


function matter_osc_per_e(H_eff, e, layers, paths, anti, propagation::Decoherent, interaction, eigen_method::EigenMethod=DefaultEigen())
    matter_matrices = [compute_matter_matrices(H_eff, e, layer, anti, interaction, eigen_method) for layer in layers]
    n = size(H_eff, 1)
    RT = real(eltype(H_eff))
    CT = eltype(H_eff)
    ps = Matrix{RT}[]
    for path in paths
        P = zeros(RT, n, n)  # P[β, α]

        for α in 1:n
            # Initial flavor state density matrix |να⟩⟨να| = sparse, only (α,α) = 1
            # Start with identity-like ρ: zero everywhere except ρ[α,α] = 1
            ρ = zeros(CT, n, n)
            ρ[α, α] = one(CT)

            # Propagate through each layer
            for section in path
                l = section.length

                # Diagonalize Hamiltonian
                U, h = matter_matrices[section.layer_idx]

                # Step 1: Transform to eigenbasis
                ρ_eig = U' * ρ * U

                # Step 2: Coherent evolution
                phases = exp.(-F_units * 1im * (l / e) .* h)
                U_phase = Diagonal(phases)
                ρ_eig = U_phase * ρ_eig * U_phase'

                # Step 3: Decoherence damping
                Δφ = abs.(h .- h') * (l / e) * F_units
                D = exp.(-2 .* Δφ .* propagation.σₑ^2)
                ρ_eig = ρ_eig .* D

                # Step 4: Transform back to flavor basis
                ρ = U * ρ_eig * U'
            end

            # P[β, α] = real(ρ[β, β]) since eβ is a standard basis vector
            for β in 1:n
                P[β, α] = real(ρ[β, β])
            end
        end
        push!(ps, P)
    end
    p = stack(ps)
end

"""
    select(U, h, cfg::StateSelector) -> (U_sel, h_sel, rest)

Partition mass eigenstates into coherent and incoherent subsets based on the
[`StateSelector`](@ref) strategy.

- [`All`](@ref): returns all states unchanged with `rest = 0.0`.
- [`Cut`](@ref): states with ``\\sqrt{|m^2_j|}`` below the cutoff are kept for coherent
  oscillation; states above it are averaged incoherently and their contribution is returned
  as the `rest` matrix.

# Arguments
- `U`: mixing matrix (``n_{flav} \\times n_{states}``).
- `h`: mass-squared eigenvalues vector.
- `cfg::StateSelector`: selection strategy.

# Returns
A tuple `(U_sel, h_sel, rest)` where:
- `U_sel`: mixing matrix columns for coherent states.
- `h_sel`: eigenvalues for coherent states.
- `rest`: incoherent probability correction matrix (scalar `0.0` or ``n \\times n`` matrix).
"""
function select(U, h, cfg::All)
    return U, h, 0.
end

function select(U, h, cfg::Cut)
    mask = sqrt.(abs.(h)) .< cfg.cutoff
    notmask = .!mask
    if any(notmask)
        h = h[mask]
        U_rest = U[:, notmask]
        U = U[:, mask]
    else
        U_rest = U[:, Int[]]
    end

    return U, h, abs2.(U_rest) * abs2.(U_rest)'
end


"""
    propagate(U, h, E, L, propagation) -> Array{T,4}
    propagate(U, h, E, paths, layers, propagation, interaction, anti, ...) -> Array{T,4}

Compute oscillation probabilities over grids of energy and baseline/path.

**Vacuum methods** (dispatched by baseline vector `L`):
Loops over all `(E, L)` pairs, evaluating [`osc_kernel`](@ref) and squaring amplitudes.
Dispatches on [`PropagationModel`](@ref) for [`Basic`](@ref), [`Damping`](@ref), and
[`Decoherent`](@ref) propagation.

**Matter methods** (dispatched by `paths::VectorOfVectors{Path}`):
- [`Vacuum`](@ref) interaction: collapses paths to total lengths and delegates to the
  vacuum method.
- [`SI`](@ref)/[`NSI`](@ref): reconstructs the flavour-basis Hamiltonian and calls
  [`matter_osc_per_e`](@ref) for each energy.

# Arguments
- `U`: mixing matrix.
- `h`: mass-squared eigenvalues [eV²].
- `E`: neutrino energies [GeV].
- `L`: baselines [km] (vacuum) or `paths`/`layers` (matter).
- `propagation::PropagationModel`: propagation model.
- `interaction::InteractionModel`: matter interaction model (matter methods only).
- `anti::Bool`: `true` for antineutrinos (matter methods only).

# Returns
`Array{T,4}` of shape `(n_flav, n_flav, n_E, n_L)` with ``P_{\\beta\\alpha}``
(note: the caller [`get_osc_prob`](@ref) transposes this to `(n_E, n_L, n_flav, n_flav)`).
"""
function propagate(U, h, E, L, propagation::Basic)
    n = size(U, 1)
    RT = real(promote_type(eltype(U), eltype(h), eltype(E), eltype(L)))
    # Write directly in (n_flav, n_flav, n_E, n_L) layout — avoids permutedims
    p = Array{RT}(undef, n, n, length(E), length(L))
    for (j, l) in enumerate(L), (i, e) in enumerate(E)
        result = abs2.(osc_kernel(U, h, e, l))
        for b in 1:n, a in 1:n
            p[a, b, i, j] = result[a, b]
        end
    end
    p
end

function propagate(U, h, E, L, propagation::Damping)
    n = size(U, 1)
    RT = real(promote_type(eltype(U), eltype(h), eltype(E), eltype(L)))
    U2 = abs2.(U)
    p = Array{RT}(undef, n, n, length(E), length(L))
    for (j, l) in enumerate(L), (i, e) in enumerate(E)
        amp, decay = osc_kernel(U, h, e, l, propagation.σₑ)
        result = abs2.(amp) + U2 * Diagonal(1 .- abs2.(decay)) * U2'
        for b in 1:n, a in 1:n
            p[a, b, i, j] = result[a, b]
        end
    end
    p
end

function propagate(U, h, E, L, propagation::Decoherent)
    n = size(U, 1)
    RT = real(promote_type(eltype(U), eltype(h), eltype(E), eltype(L)))

    p = Array{RT}(undef, n, n, length(E), length(L))

    for (j, l) in enumerate(L), (i, e) in enumerate(E)
        # Precompute phase and damping (same for all α)
        phases = exp.(-F_units * 1im * (l / e) .* h)
        U_phase = Diagonal(phases)
        Δφ = abs.(h .- h') * (l / e) * F_units
        D = exp.(-2 .* Δφ .* propagation.σₑ^2)

        for α in 1:n
            # ρ_eig = U' * |α⟩⟨α| * U, so ρ_eig[i,j] = conj(U[α,i]) * U[α,j]
            ρ_eig = U[α:α, :]' * U[α:α, :]

            # Coherent evolution
            ρ_eig = U_phase * ρ_eig * U_phase'

            # Decoherence damping
            ρ_eig = ρ_eig .* D

            # Transform back to flavor basis
            ρ = U * ρ_eig * U'

            # P[β, α] = real(ρ[β, β]) since eβ is a standard basis vector
            for β in 1:n
                p[β, α, i, j] = real(ρ[β, β])
            end
        end
    end
    p
end

function propagate(U, h, E, paths::VectorOfVectors{Path}, layers::StructVector{Layer}, propagation::PropagationModel, interaction::Vacuum, anti::Bool, eigen_method::EigenMethod=DefaultEigen())
    L = [sum(segment.length for segment in path) for path in paths]
    propagate(U, h, E, L, propagation)
end

# Basic / Damping: write every (E, path) probability matrix straight into p_raw[out, in, E, path]
# (one allocation), instead of stacking per energy, stacking over energies and permuting.
function propagate(U, h, E, paths::VectorOfVectors{Path}, layers::StructVector{Layer}, propagation::Union{Basic, Damping}, interaction::Union{SI, NSI}, anti::Bool, eigen_method::EigenMethod=DefaultEigen())
    H_eff = U * Diagonal(h) * adjoint(U)
    mm1 = [compute_matter_matrices(H_eff, first(E), layer, anti, interaction, eigen_method) for layer in layers]
    P1 = osc_reduce(mm1, first(paths), first(E), propagation)
    p = Array{eltype(P1)}(undef, size(P1)..., length(E), length(paths))
    _fill_matter!(p, H_eff, E, layers, paths, anti, propagation, interaction, eigen_method)
end

function _fill_matter!(p, H_eff, E, layers, paths, anti, propagation, interaction, eigen_method)
    # one buffer for the per-layer matrices, refilled per energy (a new vector per energy, of dual numbers in a
    # gradient, was most of the allocations)
    matter_matrices = [compute_matter_matrices(H_eff, first(E), layer, anti, interaction, eigen_method) for layer in layers]
    for (ie, e) in enumerate(E)
        ie > 1 && map!(layer -> compute_matter_matrices(H_eff, e, layer, anti, interaction, eigen_method), matter_matrices, layers)
        for (ip, path) in enumerate(paths)
            @views p[:, :, ie, ip] .= osc_reduce(matter_matrices, path, e, propagation)
        end
    end
    p
end

function propagate(U, h, E, paths::VectorOfVectors{Path}, layers::StructVector{Layer}, propagation::PropagationModel, interaction::Union{SI, NSI}, anti::Bool, eigen_method::EigenMethod=DefaultEigen())
    # U is already conj(U_PMNS) for antineutrinos, so this gives:
    #   neutrino:     U_PMNS  × diag(h) × U_PMNS†
    #   antineutrino: U_PMNS* × diag(h) × U_PMNS^T
    H_eff = U * Diagonal(h) * adjoint(U)
    p = stack(map(e -> matter_osc_per_e(H_eff, e, layers, paths, anti, propagation, interaction, eigen_method), E))
    permutedims(p, (1, 2, 4, 3))
end

# Per-section dL/dh for Spray: only the first (atmosphere) section of each path depends on the
# production height; see the comment in the Spray `propagate`.
function _spray_dldh(paths, layers)
    # without an atmosphere layer (e.g. one constant-density layer for an accelerator or reactor baseline) the
    # source position is fixed: no production-height spread
    length(layers.radius) < 2 && return map(p -> zeros(length(p)), paths)
    R_atm = layers.radius[1]  # atmosphere outer radius
    R_det = layers.radius[2]  # next layer below atmosphere
    map(paths) do p
        L_atm = p[1].length
        if L_atm > 1e-3
            cos_alpha = (R_atm^2 + L_atm^2 - R_det^2) / (2 * R_atm * L_atm)
            dldh_val = 1.0 / max(cos_alpha, 1e-3)
        else
            dldh_val = 1.0
        end
        vcat([dldh_val], zeros(length(p) - 1))
    end
end

function propagate(U, h, E, paths::VectorOfVectors{Path}, layers::StructVector{Layer}, propagation::Spray, interaction::Union{SI, NSI}, anti::Bool, eigen_method::EigenMethod=DefaultEigen())
    H_eff = U * Diagonal(h) * adjoint(U)
    # Production height: only first (atmosphere) section varies.
    # dL/dh = 1/cos(α) where α is the angle between the path and the radial
    # direction at the production point. From the cosine rule (triangle with
    # sides R_atm, R_det, L_atm):
    #   cos(α) = (R_atm² + L_atm² - R_det²) / (2·R_atm·L_atm)
    dldh = _spray_dldh(paths, layers)
    p = stack(map((e, de) -> matter_osc_per_e(H_eff, e, layers, paths, anti, propagation, interaction, eigen_method; Delta_E=de, Delta_h=propagation.σ_h, dldh_all=dldh), E, propagation.σ_E .* E))
    permutedims(p, (1, 2, 4, 3))
end

# Fuse rest addition + permutedims + flavour transpose into one pass.
# p_raw layout: [out, in, n_E, n_L] (from propagate, where out=detected, in=source)
# result layout: [n_E, n_L, in, out] so that P[i, j, α, β] = P(να → νβ)
function _add_rest_and_permute(p_raw, rest)
    n1, n2, n3, n4 = size(p_raw)
    result = similar(p_raw, n3, n4, n1, n2)
    @inbounds for b in 1:n2, a in 1:n1, j in 1:n4, i in 1:n3
        result[i, j, b, a] = p_raw[a, b, i, j] + (rest isa AbstractArray ? rest[a, b] : rest)
    end
    result
end

# Callable struct rather than a local closure: a closure with two methods gets captured in a
# `Core.Box`, which makes every `osc_prob` call dynamically dispatched and return `Any`.
# `K` are the oscillation parameter names; only these are read from `params`.
struct OscProb{C<:OscillationConfig, K} <: Function
    cfg::C
end
OscProb(cfg::C) where {C<:OscillationConfig} = OscProb{C, keys(get_params(cfg))}(cfg)

"""
    get_osc_prob(cfg::OscillationConfig) -> Function

Construct the oscillation probability closure for the given configuration.

The returned function `osc_prob` has two methods:

**Vacuum-style** (baselines as distances):
```julia
osc_prob(E::AbstractVector, L::AbstractVector, params::NamedTuple; anti=false)
```

**Matter-style** (baselines as Earth layer paths):
```julia
osc_prob(E::AbstractVector, paths::VectorOfVectors{Path}, layers::StructVector{Layer},
         params::NamedTuple; anti=false)
```

# Arguments
- `E`: neutrino energies [GeV].
- `L`: baselines [km] (vacuum method).
- `paths`: per-baseline layer traversals (matter method), from [`Newtrinos.earth_layers.EarthLayers`](@ref).
- `layers`: Earth density layers (matter method).
- `params::NamedTuple`: oscillation parameters (mixing angles, mass splittings, etc.).
- `anti::Bool = false`: set `true` for antineutrinos (conjugates the PMNS matrix).

# Returns
`Array{T,4}` of shape `(n_E, n_L, n_flav, n_flav)` where entry
`result[i, j, α, β]` gives the transition probability
``P(\\nu_\\alpha \\to \\nu_\\beta)`` at energy `E[i]` and baseline/path index `j`
(3rd index = input/source flavour, 4th index = output/detected flavour).
"""
get_osc_prob(cfg::OscillationConfig) = OscProb(cfg)

# Returns P[i, j, α, β] = P(να → νβ), i.e.:
#   3rd index = input (source) flavour
#   4th index = output (detected) flavour
#   Flavour indices: 1=νe, 2=νμ, 3=ντ
#
# Example: P[:, :, 2, 1] = P(νμ → νe) — probability of detecting νe given initial νμ
# Probability conservation: sum(P[i, j, α, :]) ≈ 1 for any input flavour α.

function (f::OscProb{C,K})(E::AbstractVector{<:Real}, L::AbstractVector{<:Real}, params::NamedTuple; anti=false) where {C,K}
    p = NamedTuple{K}(params)
    T = _osc_numtype(E, L, p)
    if T <: ForwardDiff.Dual && _no_partials(E, L, p)
        return T.(_osc_prob(f.cfg, _strip.(E), _strip.(L), map(_strip, p), anti))
    end
    _osc_prob(f.cfg, E, L, p, anti)
end

function (f::OscProb{C,K})(E::AbstractVector{<:Real}, paths::VectorOfVectors{Path}, layers::StructVector{Layer}, params::NamedTuple; anti=false) where {C,K}
    p = NamedTuple{K}(params)
    T = _osc_numtype(E, layers.p_density, layers.n_density, p)
    if T <: ForwardDiff.Dual && _no_partials(E, layers.p_density, layers.n_density, p)
        layers64 = StructArray{Layer}((layers.radius, _strip.(layers.p_density), _strip.(layers.n_density)))
        return T.(_osc_prob(f.cfg, _strip.(E), paths, layers64, map(_strip, p), anti))
    end
    _osc_prob(f.cfg, E, paths, layers, p, anti)
end

# Zero-partials shortcut: within a ForwardDiff gradient, chunks that seed none of the
# oscillation inputs (parameters, energies, baselines, densities) would otherwise redo the full
# Dual-number oscillation calculation only to produce all-zero partials. In that case compute
# in the value type and lift the result back to the Dual type with zero partials.
_strip(x::ForwardDiff.Dual) = ForwardDiff.value(x)
_strip(x) = x
_has_partials(x::ForwardDiff.Dual) = !iszero(ForwardDiff.partials(x))
_has_partials(x::AbstractArray) = any(_has_partials, x)
_has_partials(x::NamedTuple) = any(_has_partials, values(x))
_has_partials(x) = false
_no_partials(xs...) = !any(_has_partials, xs)
_numtype(x::AbstractArray) = _numtype(eltype(x))
_numtype(x::NamedTuple) = promote_type(map(_numtype, values(x))...)
_numtype(x::Real) = typeof(x)
_numtype(::Type{T}) where {T<:Real} = T
_numtype(x) = Bool   # non-numeric entries don't affect the result type
_osc_numtype(xs...) = promote_type(map(_numtype, xs)...)

function _osc_prob(cfg, E::AbstractVector{<:Real}, L::AbstractVector{<:Real}, params::NamedTuple, anti)
    U, h_raw = get_matrices(cfg.flavour, cfg.eigen_method)(params)
    h = h_raw .- minimum(h_raw)
    Uc = anti ? conj.(U) : U

    U, h, rest = select(Uc, h, cfg.states)

    # propagate returns p_raw[out, in, n_E, n_L]
    p_raw = propagate(U, h, E, L, cfg.propagation)

    # fuse rest addition + permutedims into P[n_E, n_L, in, out]
    return _add_rest_and_permute(p_raw, rest)
end

function _osc_prob(cfg, E::AbstractVector{<:Real}, paths::VectorOfVectors{Path}, layers::StructVector{Layer}, params::NamedTuple, anti)
    U, h_raw = get_matrices(cfg.flavour, cfg.eigen_method)(params)
    h = h_raw .- minimum(h_raw)
    Uc = anti ? conj.(U) : U

    U, h, rest = select(Uc, h, cfg.states)

    # propagate returns p_raw[out, in, n_E, n_cz]
    p_raw = propagate(U, h, E, paths, layers, cfg.propagation, cfg.interaction, anti, cfg.eigen_method)

    # fuse rest addition + permutedims into P[n_E, n_cz, in, out]
    return _add_rest_and_permute(p_raw, rest)
end


# SOLAR NEUTRINOS
#
# Solar neutrinos are produced as νe in the solar core and leave the Sun adiabatically as mass
# eigenstates. Over the Sun–Earth distance all phases between mass eigenstates average out, so
# they arrive as an incoherent mixture with weights P(νe → νᵢ) = Σ_r w(r) |U^m_{e i}(r)|², where
# U^m(r) is the matter mixing matrix at the production radius r. At the detector,
# P(νᵢ → ν_β) = |(S_earth U)_{β i}|², with S_earth the evolution operator along the path
# through the Earth (no Earth crossing in daytime gives |U_{β i}|²).
#
# Evolution in the Sun: if the production region provides the solar density profile
# (`production.profile`, as from `Newtrinos.solar_flux`), the level crossing of the solar pair
# (the two mass states with the largest νe admixture, ν1 and ν2 in the standard case) is
# estimated with Parke's formula (`solar_crossing_probability`, both octants). Where it is not
# negligible (P_c > 1e-5; Δm²/E ≲ 10⁻⁷ eV²/MeV), the evolution from well above the
# resonance to the solar surface is computed numerically through thin constant-density shells
# (`solar_transition_matrix`), exact for any number of states. Otherwise the conversion is
# adiabatic (all of LMA). Neutrinos only, all states
# coherent (`cfg.states` is ignored); the Sun–Earth propagation is averaged (no coherent vacuum
# oscillations between Sun and Earth, i.e. not valid for Δm² ≲ 10⁻⁹ eV²).

"""
    solar_mass_fractions(U, h, E, production, interaction, eigen_method=DefaultEigen()) -> Matrix

Probability ``P(\\nu_e \\to \\nu_i)`` that a νe produced in the Sun leaves it as mass eigenstate
`i`, averaged over the production region.

The matter eigenstates are labelled by continuity: the eigenvalues of the matter Hamiltonian
never cross along the adiabatic path to vacuum, so the k-th smallest matter eigenvalue connects
to the k-th smallest vacuum eigenvalue (`sortperm(h)`), for any ordering and number of states.

# Arguments
- `U`, `h`: vacuum mixing matrix and mass-squared eigenvalues [eV²].
- `E`: neutrino energies [GeV].
- `production`: object with fields `ne`, `nn` (electron and neutron densities [mol/cm³] at the
  production sample points) and `w` (production weights, need not be normalised).
- `interaction`: [`SI`](@ref) for MSW conversion, [`Vacuum`](@ref) for none.

# Returns
`Matrix` of shape `(n_E, n_mass)`.
"""
function solar_mass_fractions(U, h, E, production, interaction::SI, eigen_method::EigenMethod=DefaultEigen())
    H_eff = U * Diagonal(h) * adjoint(U)
    n = length(h)
    perm = sortperm(h)
    w = production.w ./ sum(production.w)
    T = real(promote_type(eltype(H_eff), eltype(E), eltype(production.ne), eltype(w)))
    F = zeros(T, length(E), n)
    # solar pair: the two mass states with the largest νe admixture; adjacent in the eigenvalue order
    nonad = hasproperty(production, :profile) && n >= 2
    a, b = nonad ? sort(sortperm([abs2(U[1, i]) for i in 1:n], rev=true)[1:2], by=i -> h[i]) : (1, 1)
    ja, jb = nonad ? (findfirst(==(a), perm), findfirst(==(b), perm)) : (1, 1)
    nonad && abs(ja - jb) != 1 && (nonad = false)
    f = zeros(T, n)
    ne_max = maximum(production.ne)
    for (ie, e) in enumerate(E)
        # non-adiabatic: transition matrix from the matter eigenstates at r₁ (well above the
        # resonance, adiabatic up to there) to the vacuum mass states
        Tm = nothing
        if nonad
            Pc = solar_crossing_probability(h[b] - h[a], abs2(U[1, a]), abs2(U[1, b]), e, ne_max, production.profile)
            if Pc > 1e-5
                # density at which the potential equals the vacuum splitting (the resonance is at n_* cos2θ)
                n_star = (h[b] - h[a]) / (2 * e * 1e9 * A * (abs2(U[1, a]) + abs2(U[1, b])))
                # start where the matter eigenstates are still (nearly) flavour states: at 1000 n_* the matter
                # mixing angle is within ~0.03° of 90° for any vacuum angle (also near and beyond maximal mixing,
                # where the resonance density → 0), or at the production region if that is outer
                Tm = solar_transition_matrix(H_eff, U, e, min(1000 * _strip(n_star), minimum(production.ne)), production.profile,
                                             interaction, eigen_method)
            end
        end
        for k in eachindex(w)
            layer = Layer(zero(T), production.ne[k], production.nn[k])
            Um, _ = compute_matter_matrices(H_eff, e, layer, false, interaction, eigen_method)
            for j in 1:n
                f[j] = abs2(Um[1, j])
            end
            if Tm === nothing
                for j in 1:n
                    F[ie, perm[j]] += w[k] * f[j]
                end
            else
                for i in 1:n, j in 1:n
                    F[ie, i] += w[k] * Tm[i, j] * f[j]
                end
            end
        end
    end
    F
end

"""
    solar_transition_matrix(H_eff, U, E, ne_start, profile, interaction, eigen_method; dlog=0.005) -> Matrix

``|⟨ν_i| S |ν^m_j(r_1)⟩|^2``: probability that the j-th matter eigenstate (ascending eigenvalue)
at the radius r₁ where the electron density equals `ne_start` [mol/cm³] leaves the Sun as vacuum
mass eigenstate i, for energy `E` [GeV]. The evolution operator S from r₁ to the surface is the
product of constant-density shells with a relative density step `dlog` (log-interpolated
`profile = (r, ne, nn)`, r in R☉, densities in mol/cm³). The general Hermitian eigensolver is
used regardless of `eigen_method`: the analytic 3×3 solutions lose precision when Δm²₂₁ is many
orders of magnitude below the other scales (Δm² ≲ 10⁻⁹ eV²).
"""
function solar_transition_matrix(H_eff, U, E, ne_start, profile, interaction, eigen_method; dlog=0.005)
    r, ne, nn = profile.r, profile.ne, profile.nn
    i1 = something(findfirst(x -> x <= ne_start, ne), length(ne))
    i1 = max(i1, 2)
    # shell boundaries: r₁ (interpolated) and subdivisions of the tabulated intervals beyond it
    t1 = log(ne[i1-1] / ne_start) / log(ne[i1-1] / ne[i1])
    rb = [r[i1-1] + clamp(t1, 0.0, 1.0) * (r[i1] - r[i1-1])]
    lnb = [log(ne_start)]
    lnn = [log(nn[i1-1]) + clamp(t1, 0.0, 1.0) * (log(nn[i1]) - log(nn[i1-1]))]
    for i in i1:length(r)
        m = max(1, ceil(Int, abs(log(ne[i-1] / ne[i])) / dlog))
        for s in 1:m
            t = s / m
            r_s = r[i-1] + t * (r[i] - r[i-1])
            r_s <= rb[end] && continue
            push!(rb, r_s)
            push!(lnb, log(ne[i-1]) + t * (log(ne[i]) - log(ne[i-1])))
            push!(lnn, log(nn[i-1]) + t * (log(nn[i]) - log(nn[i-1])))
        end
    end
    R_SUN_KM = R_SUN_M / 1000
    l1 = Layer(0.0, exp(lnb[1]), exp(lnn[1]))
    H = Matrix(H_eff)
    Um1, _ = compute_matter_matrices(H, E, l1, false, interaction, DefaultEigen())
    S = one(Matrix{complex(eltype(Um1))}(undef, size(Um1)...))
    for s in 2:length(rb)
        layer = Layer(0.0, exp((lnb[s-1] + lnb[s]) / 2), exp((lnn[s-1] + lnn[s]) / 2))
        Uk, hk = compute_matter_matrices(H, E, layer, false, interaction, DefaultEigen())
        S = osc_kernel(Uk, hk, E, (rb[s] - rb[s-1]) * R_SUN_KM) * S
    end
    abs2.(adjoint(U) * S * Um1)
end

const HBARC_EV_M = 1.973269804e-7   # ħc [eV m]
const R_SUN_M = 6.957e8             # solar radius [m]

"""
    solar_crossing_probability(dm2, Ua2, Ub2, E, ne_prod, profile) -> P_c

Level-crossing probability of the solar pair of mass states (a, b) with Δm² = `dm2` [eV²] and
νe admixtures `Ua2` = |U_ea|², `Ub2` = |U_eb|², for a neutrino of energy `E` [GeV] produced at
electron density `ne_prod` [mol/cm³].

Parke's formula for an exponential density profile (Phys. Rev. Lett. 57, 1275 (1986); Petcov,
Phys. Lett. B 200, 373 (1988)),
``P_c = (e^{-γ \\sin^2θ} - e^{-γ}) / (1 - e^{-γ})``, ``γ = π Δm² r_0 / E``,
in the effective two-state system (``\\sin^2θ = U_{eb}^2 / (U_{ea}^2 + U_{eb}^2)``, potential
scaled by ``U_{ea}^2 + U_{eb}^2 = c_{13}^2``), with the local density scale height
``r_0 = |n_e / (dn_e/dr)|`` taken from `profile = (r, ne)` (r in R☉, nₑ in mol/cm³, ascending r)
at the density ``|\\cos 2θ|\\, n_*`` (``n_* = Δm²/(2E A c_{13}^2)``, the density at which the potential
equals the vacuum splitting), i.e. at the resonance for cos 2θ > 0. The formula also holds without
a resonance (cos 2θ ≤ 0, θ > 45°; Petcov 1988, Friedland, Phys. Rev. Lett. 85, 936 (2000)), where
the conversion is least adiabatic where the potential falls below the vacuum splitting (near
maximal mixing, ``|\\cos 2θ|`` is replaced by 10⁻²; beyond the outermost tabulated density, the scale
height of the outermost interval is used). P_c = 0 if the resonance is not crossed (cos 2θ > 0 and
produced below the resonance density).
"""
function solar_crossing_probability(dm2, Ua2, Ub2, E, ne_prod, profile)
    c2 = Ua2 + Ub2
    s2 = Ub2 / c2
    cos2θ = 1 - 2 * s2
    T = promote_type(typeof(dm2), typeof(s2), typeof(E))
    dm2 <= 0 && return zero(T)
    # 2E V c² = Δm² at n_*, with V = A nₑ (A·nₑ in eV for nₑ in mol/cm³, E in eV); resonance at n_* cos2θ
    n_star = dm2 / (2 * E * 1e9 * A * c2)
    cos2θ > 0 && ne_prod <= n_star * cos2θ && return zero(T)
    n_res = n_star * max(abs(cos2θ), oftype(cos2θ, 1e-2))
    r, ne = profile.r, profile.ne
    # first tabulated point beyond n_res (the resonance for cos2θ > 0), else the outermost interval
    i = something(findfirst(x -> x < n_res, ne), length(ne))
    i = max(i, 2)
    # exponential interpolation between the bracketing points: local scale height
    r0 = (r[i] - r[i-1]) / log(ne[i-1] / ne[i]) * R_SUN_M
    γ = π * dm2 * r0 / (E * 1e9 * HBARC_EV_M)
    # (e^{-γ s²} - e^{-γ}) / (1 - e^{-γ}) = e^{-γ s²} (1 - e^{-γ c²}) / (1 - e^{-γ}), stable for any γ > 0
    exp(-γ * s2) * expm1(-γ * (1 - s2)) / expm1(-γ)
end

function solar_mass_fractions(U, h, E, production, interaction::Vacuum, eigen_method::EigenMethod=DefaultEigen())
    [abs2(U[1, i]) for _ in E, i in eachindex(h)]
end

"""
    earth_mass_to_flavour(U, h, E, paths, layers, interaction, eigen_method=DefaultEigen()) -> Array{T,4}

Probability ``P(\\nu_i \\to \\nu_\\beta)`` that mass eigenstate `i` arriving at the Earth is
detected as flavour `β` after traversing `paths` through `layers`.

An empty path (no matter crossed) gives ``|U_{\\beta i}|^2``. Vacuum segments leave the
result unchanged, as mass eigenstates do not oscillate in vacuum.

# Returns
`Array` of shape `(n_E, n_paths, n_mass, n_flav)`.
"""
function earth_mass_to_flavour(U, h, E, paths, layers, interaction::SI, eigen_method::EigenMethod=DefaultEigen())
    H_eff = U * Diagonal(h) * adjoint(U)
    n = length(h)
    T = real(promote_type(eltype(H_eff), eltype(E), eltype(layers.p_density), eltype(layers.n_density)))
    R = Array{T}(undef, length(E), length(paths), n, n)
    isempty(E) && return R
    # one buffer for the per-layer matrices, refilled per energy (see `_fill_matter!`)
    matter_matrices = [compute_matter_matrices(H_eff, first(E), layer, false, interaction, eigen_method) for layer in layers]
    for (ie, e) in enumerate(E)
        ie > 1 && map!(layer -> compute_matter_matrices(H_eff, e, layer, false, interaction, eigen_method), matter_matrices, layers)
        for (ip, path) in enumerate(paths)
            amp = isempty(path) ? U : path_amplitude(matter_matrices, path, e) * U
            for i in 1:n, β in 1:n
                R[ie, ip, i, β] = abs2(amp[β, i])
            end
        end
    end
    R
end

function earth_mass_to_flavour(U, h, E, paths, layers, interaction::Vacuum, eigen_method::EigenMethod=DefaultEigen())
    P = abs2.(U)  # P[β, i]
    T = real(promote_type(eltype(P), eltype(E)))
    R = Array{T}(undef, length(E), length(paths), length(h), length(h))
    for i in axes(P, 2), β in axes(P, 1)
        R[:, :, i, β] .= P[β, i]
    end
    R
end

# Callable struct (see `OscProb`): `K` are the oscillation parameter names.
struct SolarProb{C<:OscillationConfig, K} <: Function
    cfg::C
end
SolarProb(cfg::C) where {C<:OscillationConfig} = SolarProb{C, keys(get_params(cfg))}(cfg)

"""
    solar_prob(E, production, params) -> Matrix
    solar_prob(E, production, paths, layers, params) -> Array{T,3}

Oscillation probability ``P(\\nu_e \\to \\nu_\\beta)`` for solar neutrinos, available as the
`solar_prob` field of a configured [`Osc`](@ref).

The first method gives the probability without Earth matter effects (daytime), of shape
`(n_E, n_flav)`. The second includes Earth regeneration along `paths` through `layers` (as
from `Newtrinos.earth_layers`), of shape `(n_E, n_paths, n_flav)`.

The configured interaction applies to both the Sun and the Earth: [`SI`](@ref) for MSW effects,
[`Vacuum`](@ref) for averaged vacuum oscillations.

# Arguments
- `E`: neutrino energies [GeV].
- `production`: production region, see [`solar_mass_fractions`](@ref) (e.g. from `Newtrinos.solar_flux`).
- `params::NamedTuple`: oscillation parameters.
"""
# Memoisation of solar probabilities without derivatives (per task): during a fit at fixed oscillation parameters
# (profile scans), every likelihood evaluation of every solar experiment would otherwise recompute the same day and
# night probabilities. Keyed on the parameter values, the energies and the identities of production region, paths
# and layers; at most `SOLAR_CACHE_SIZE` entries per task.
const SOLAR_CACHE_SIZE = 64
# Off for reverse-mode AD (e.g. Mooncake), which runs the model on plain numbers: a cache hit would return values with
# no derivative attached.
const SOLAR_CACHE = Ref(true)
function _solar_cached(compute, key)
    SOLAR_CACHE[] || return compute()
    cache = get!(() -> Dict{UInt, Any}(), task_local_storage(), :newtrinos_solar_prob_cache)::Dict{UInt, Any}
    haskey(cache, key) && return cache[key]
    length(cache) >= SOLAR_CACHE_SIZE && empty!(cache)
    cache[key] = compute()
end

function (f::SolarProb{C,K})(E::AbstractVector{<:Real}, production, params::NamedTuple) where {C,K}
    p = NamedTuple{K}(params)
    T = _osc_numtype(E, p)
    if T <: ForwardDiff.Dual && _no_partials(E, p)  # zero-partials shortcut, see `OscProb`
        return T.(f(_strip.(E), production, map(_strip, p)))
    end
    T <: AbstractFloat || return _solar_prob(f.cfg, E, production, p)
    key = hash((:day, objectid(f), objectid(production), E, values(p)))
    _solar_cached(() -> _solar_prob(f.cfg, E, production, p), key)
end

function (f::SolarProb{C,K})(E::AbstractVector{<:Real}, production, paths::VectorOfVectors{Path}, layers::StructVector{Layer}, params::NamedTuple) where {C,K}
    p = NamedTuple{K}(params)
    T = _osc_numtype(E, layers.p_density, layers.n_density, p)
    if T <: ForwardDiff.Dual && _no_partials(E, layers.p_density, layers.n_density, p)
        layers64 = StructArray{Layer}((layers.radius, _strip.(layers.p_density), _strip.(layers.n_density)))
        return T.(f(_strip.(E), production, paths, layers64, map(_strip, p)))
    end
    T <: AbstractFloat || return _solar_prob(f.cfg, E, production, paths, layers, p)
    key = hash((:night, objectid(f), objectid(production), objectid(paths), E, values(p), layers.p_density, layers.n_density))
    _solar_cached(() -> _solar_prob(f.cfg, E, production, paths, layers, p), key)
end

function _solar_prob(cfg, E, production, params)
    U, h = _solar_matrices(cfg, params)
    F = solar_mass_fractions(U, h, E, production, cfg.interaction, cfg.eigen_method)
    F * transpose(abs2.(U))
end

function _solar_prob(cfg, E, production, paths, layers, params)
    U, h = _solar_matrices(cfg, params)
    F = solar_mass_fractions(U, h, E, production, cfg.interaction, cfg.eigen_method)
    R = earth_mass_to_flavour(U, h, E, paths, layers, cfg.interaction, cfg.eigen_method)
    T = promote_type(eltype(F), eltype(R))
    P = zeros(T, length(E), length(paths), size(R, 4))
    for β in axes(R, 4), i in axes(R, 3), ip in axes(R, 2), ie in axes(R, 1)
        P[ie, ip, β] += F[ie, i] * R[ie, ip, i, β]
    end
    P
end

function _solar_matrices(cfg, params)
    U, h_raw = get_matrices(cfg.flavour, cfg.eigen_method)(params)
    U, h_raw .- minimum(h_raw)
end


"""
    get_matrices(cfg::FlavourModel, eigen_method::EigenMethod=DefaultEigen()) -> Function

Construct a closure that computes the mixing matrix and mass-squared eigenvalues from
oscillation parameters.

The returned function has signature `matrices(params::NamedTuple) -> (U, h)` where:
- `U` is the mixing matrix (unitary).
- `h` is a vector of mass-squared eigenvalues [eV²].

For [`ThreeFlavour`](@ref), returns `SMatrix{3,3}` and `SVector{3}` (zero-allocation).
For [`Sterile`](@ref), returns 4×4 dense matrices.
For [`ADD`](@ref) and dark-dimension models, returns ``3(N_{KK}+1) \\times 3(N_{KK}+1)``
dense matrices obtained by diagonalizing the full KK mass matrix via
[`decompose`](@ref).
For [NND](@ref) and [NNM](@ref) returns the eigenvectors matrix 3Nx3N, a 3N vector of mass squared differences (from m1^2),
a 3N vector of mass eigenvalues, 3 NxN eigenvector matrices (one per-flavour) V_e, V_m, V_t.

The closure is ForwardDiff-compatible: all intermediate computations preserve dual-number
types through `zero(T)` / `one(T)` patterns and type promotion.

# Arguments
- `cfg::FlavourModel`: flavour model instance (dispatches to the appropriate method).
- `eigen_method::EigenMethod`: eigendecomposition algorithm (only used by models that
  diagonalize a mass matrix, e.g. [`ADD`](@ref)).

See also [`get_PMNS`](@ref), [`configure`](@ref).
"""
function get_matrices(cfg::ThreeFlavour, eigen_method::EigenMethod=DefaultEigen())
    function matrices(params::NamedTuple)
        U = get_PMNS(params)
        T = promote_type(typeof(params.Δm²₂₁), typeof(params.Δm²₃₁))
        h = @SVector [zero(T), params.Δm²₂₁, params.Δm²₃₁]
        #h = SVector{3, typeof(params.Δm²₃₁)}([0.,params.Δm²₂₁,params.Δm²₃₁])
        return U, h
    end
end

function get_matrices(cfg::ThreeFlavourXYCP, eigen_method::EigenMethod=DefaultEigen())
    function matrices(params::NamedTuple)

        # norm = sqrt(params.δCPy^2 + params.δCPx^2)
        # if norm == 0.
        #     δCP = 0.
        #     #@show params.δCPy, params.δCPx
        # else
        #     δCP = atan(params.δCPy/norm, params.δCPx/norm)
        # end
        δCP = params.δCPshell[1]
        #δCP = angle(params.δCPx + 1im * params.δCPy)
        #@show δCP
        U = get_PMNS(merge(params, (;δCP,)))
        h = SVector{3, typeof(params.Δm²₃₁)}([0.,params.Δm²₂₁,params.Δm²₃₁])
        return U, h
    end
end

function get_matrices(cfg::Sterile, eigen_method::EigenMethod=DefaultEigen())
    function matrices(params::NamedTuple)
        h = [0. ,params.Δm²₂₁, params.Δm²₃₁, params.Δm²₄₁]
     
        R14 = [cos(params.θ₁₄) 0 0 sin(params.θ₁₄); 0 1 0 0; 0 0 1 0; -sin(params.θ₁₄) 0 0 cos(params.θ₁₄)]
        R24 = [1 0 0 0; 0 cos(params.θ₂₄) 0 sin(params.θ₂₄); 0 0 1 0; 0 -sin(params.θ₂₄) 0 cos(params.θ₂₄)]
        R34 = [1 0 0 0; 0 1 0 0; 0 0 cos(params.θ₃₄) sin(params.θ₃₄); 0 0 -sin(params.θ₃₄) cos(params.θ₃₄)]
        
        U = get_PMNS(params)
        
        U_sterile = R34 * R24 * R14 * hcat(vcat(U, [0 0 0]), [0 0 0 1]')
        
        return U_sterile, h
    end
end

function get_matrices(cfg::ADD, eigen_method::EigenMethod=DefaultEigen())
    function matrices(params::NamedTuple)
        
        PMNS = get_PMNS(params)
    
        m1, m2, m3 = get_abs_masses(params)
    
        # MD is the Dirac mass matrix that appears in the Lagrangian.
        MD = PMNS * Diagonal([m1, m2, m3]) * adjoint(PMNS)
    
        aM1 = similar(PMNS, 3*(cfg.N_KK+1), 3*(cfg.N_KK+1))
        aM2 = similar(PMNS, 3*(cfg.N_KK+1), 3*(cfg.N_KK+1))

        fill!(aM1, zero(eltype(aM1)))
        fill!(aM2, zero(eltype(aM2)))

        for i in 1:3
            for j in 1:3
                aM1[i, j] = params.ADD_radius * MD[i, j] * umev
            end
        end

        for n in 1:cfg.N_KK
            for i in 1:3
                for j in 1:3
                    aM1[3*n + i, j] = sqrt(2) * params.ADD_radius * MD[i, j] * umev
                end
            end
        end

        for i in 1:cfg.N_KK
            aM2[3*i + 1, 3*i + 1] = i
            aM2[3*i + 2, 3*i + 2] = i
            aM2[3*i + 3, 3*i + 3] = i
        end

        aM = aM1 + aM2
        aaMM = Hermitian(conj(transpose(aM)) * aM)
    
        h, U = decompose(aaMM, eigen_method)
        h = h / (params.ADD_radius^2 * umev^2.)
        return U, h
    end
end



# module Darkdim
#     using Distributions
#     using DataStructures
#     using ..osc
#     using LinearAlgebra

#     function get_matrices(params)
#         N_KK = 5
        
#         # um to eV
#         umev = 5.067730716156395
#         PMNS = get_PMNS(params)
    
#         m1, m2, m3 = get_abs_masses(params)
    
#         m1_MD = m1 * sqrt((exp(2 * π * params.ca1) - 1) / (2 * π * params.ca1))
#         m2_MD = m2 * sqrt((exp(2 * π * params.ca2) - 1) / (2 * π * params.ca2))
#         m3_MD = m3 * sqrt((exp(2 * π * params.ca3) - 1) / (2 * π * params.ca3))
        
#         #MD is the Dirac mass matrix that appears in the Lagrangian. Note the difference with ADD through the multiplication by c.
        
#         # Compute MDc00
#         MDc00 = PMNS * Diagonal([m1, m2, m3]) * adjoint(PMNS)
    
#         # Initialize aM1 matrix
#         aM1 = similar(PMNS, 3*(N_KK+1), 3*(N_KK+1))
#         aM2 = similar(PMNS, 3*(N_KK+1), 3*(N_KK+1))
#         # init buffers
#         for i in 1:3*(N_KK+1)
#             for j in 1:3*(N_KK+1)
#                 aM1[i,j] = 0.
#                 aM2[i,j] = 0.
#             end
#         end
        
#         # Fill in the aM1 matrix for the first term
#         for i in 1:3
#             for j in 1:3
#                 aM1[i, j] = params.Darkdim_radius * MDc00[i, j] * umev
#             end
#         end
    
#         # Update aM1 matrix for the second term
#         for n in 1:N_KK
#             MDcoff = PMNS * Diagonal([
#                 m1_MD * sqrt(n^2 / (n^2 + params.ca1^2)),
#                 m2_MD * sqrt(n^2 / (n^2 + params.ca2^2)),
#                 m3_MD * sqrt(n^2 / (n^2 + params.ca3^2))
#             ]) * adjoint(PMNS)
#             for i in 1:3
#                 for j in 1:3
#                     aM1[3 * n + i, j] = sqrt(2) * params.Darkdim_radius * MDcoff[i, j] * umev
#                 end
#             end
#         end
    
#         # Fill in the aM2 matrix
#         for n in 1:N_KK
#             aMD2 = PMNS * Diagonal([
#                 sqrt(n^2 + params.ca1^2),
#                 sqrt(n^2 + params.ca2^2),
#                 sqrt(n^2 + params.ca3^2)
#             ]) * adjoint(PMNS)
#             for i in 1:3
#                 for j in 1:3
#                     aM2[3 * n + i, 3 * n + j] = aMD2[i, j]
#                 end
#             end
#         end
    
#         aM = copy(aM1) + copy(aM2)
#         aaMM = Hermitian(conj(transpose(aM)) * aM)
    
#         h, U = decompose(aaMM, eigen_method)
#         h = h / (params.Darkdim_radius^2 * umev^2)
    
#         return U, h
#     end


#     osc_prob = make_osc_prob_function(get_matrices)

#     params = OrderedDict(pairs(standard.params))
#     params[:m₀] = ftype(0.01)
#     params[:ca1] = ftype(1e-4)
#     params[:ca2] = ftype(1e-4)
#     params[:ca3] = ftype(1e-4)
#     params[:Darkdim_radius] = ftype(1e-2)
#     params = NamedTuple(params)
   
#     priors = OrderedDict{Symbol, Distribution}(pairs(standard.priors))
#     priors[:m₀] = LogUniform(ftype(1e-3),ftype(1))
#     priors[:ca1] = LogUniform(ftype(1e-5), ftype(10))
#     priors[:ca2] = LogUniform(ftype(1e-5), ftype(10))
#     priors[:ca3] = LogUniform(ftype(1e-5), ftype(10))
#     priors[:Darkdim_radius] = LogUniform(ftype(1e-3),ftype(1))
#     priors = NamedTuple(priors)

# end

function get_matrices(cfg::Darkdim_Lambda, eigen_method::EigenMethod=DefaultEigen())
    function matrices(params::NamedTuple)
        MP = 2.435e18 # GeV
        #M5 = 1e6 # GeV
        M5 = 1.055e9 * (1/(2π * params.Darkdim_radius))^(1/3) # GeV
        vev = 174e9 # eV
        lambda_list = [params.λ₁, params.λ₂, params.λ₃]
        m1_MD, m2_MD, m3_MD = (vev * M5 / MP) .* lambda_list
  
  
        m1 = m1_MD * (sqrt(2 * π * params.ca1 / (exp(2 * π * params.ca1) - 1)))
        m2 = m2_MD * (sqrt(2 * π * params.ca2 / (exp(2 * π * params.ca2) - 1)))
        m3 = m3_MD * (sqrt(2 * π * params.ca3 / (exp(2 * π * params.ca3) - 1)))
      
        PMNS = get_PMNS(params)    
      
        #MD is the Dirac mass matrix that appears in the Lagrangian. Note the difference with ADD through the multiplication by c.
      
        # Compute MDc00
        MDc00 = PMNS * Diagonal([m1, m2, m3]) * adjoint(PMNS)
  
        # Initialize aM1 matrix
        aM1 = similar(PMNS, 3*(cfg.N_KK+1), 3*(cfg.N_KK+1))
        aM2 = similar(PMNS, 3*(cfg.N_KK+1), 3*(cfg.N_KK+1))
        fill!(aM1, zero(eltype(aM1)))
        fill!(aM2, zero(eltype(aM2)))

        # Fill in the aM1 matrix for the first term
        for i in 1:3
            for j in 1:3
                aM1[i, j] = params.Darkdim_radius * MDc00[i, j] * umev
            end
        end

        # Update aM1 matrix for the second term
        for n in 1:cfg.N_KK
            MDcoff = PMNS * Diagonal([
                m1_MD * sqrt(n^2 / (n^2 + params.ca1^2)),
                m2_MD * sqrt(n^2 / (n^2 + params.ca2^2)),
                m3_MD * sqrt(n^2 / (n^2 + params.ca3^2))
            ]) * adjoint(PMNS)
            for i in 1:3
                for j in 1:3
                    aM1[3 * n + i, j] = sqrt(2) * params.Darkdim_radius * MDcoff[i, j] * umev
                end
            end
        end

        # Fill in the aM2 matrix
        for n in 1:cfg.N_KK
            aMD2 = PMNS * Diagonal([
                sqrt(n^2 + params.ca1^2),
                sqrt(n^2 + params.ca2^2),
                sqrt(n^2 + params.ca3^2)
            ]) * adjoint(PMNS)
            for i in 1:3
                for j in 1:3
                    aM2[3 * n + i, 3 * n + j] = aMD2[i, j]
                end
            end
        end

        aM = aM1 + aM2
        aaMM = Hermitian(conj(transpose(aM)) * aM)

        h, U = decompose(aaMM, eigen_method)
        h = h / (params.Darkdim_radius^2 * umev^2)
        return U, h
    end
end

function get_matrices(cfg::Darkdim_Masses, eigen_method::EigenMethod=DefaultEigen())

    function get_mass(ca)
        x = 2 * π * ca
        b = x == 0. ? 1. : sqrt(x / (expm1(x)))
    end

    cas = LinRange(10, -10, 300)
    masses = get_mass.(cas)
    get_ca = LinearInterpolation(masses, cas; extrapolation_bc=Line())

    function matrices(params::NamedTuple)
        MP = 2.435e18 # GeV
        M5 = 1.055e9 * (1/(2π * params.Darkdim_radius))^(1/3) # GeV
        vev = 174e9 # eV
        lambda_list = [params.λ₁, params.λ₂, params.λ₃]
        m1_MD, m2_MD, m3_MD = (vev * M5 / MP) .* lambda_list

        m1, m2, m3 = get_abs_masses(params)

        ca1 = get_ca(m1 / m1_MD)
        ca2 = get_ca(m2 / m2_MD)
        ca3 = get_ca(m3 / m3_MD)

        PMNS = get_PMNS(params)

        #MD is the Dirac mass matrix that appears in the Lagrangian. Note the difference with ADD through the multiplication by c.

        # Compute MDc00
        MDc00 = PMNS * Diagonal([m1, m2, m3]) * adjoint(PMNS)

        # Initialize aM1 matrix
        aM1 = similar(PMNS, 3*(cfg.N_KK+1), 3*(cfg.N_KK+1))
        aM2 = similar(PMNS, 3*(cfg.N_KK+1), 3*(cfg.N_KK+1))
        fill!(aM1, zero(eltype(aM1)))
        fill!(aM2, zero(eltype(aM2)))

        # Fill in the aM1 matrix for the first term
        for i in 1:3
            for j in 1:3
                aM1[i, j] = params.Darkdim_radius * MDc00[i, j] * umev
            end
        end

        # Update aM1 matrix for the second term
        for n in 1:cfg.N_KK
            MDcoff = PMNS * Diagonal([
                m1_MD * sqrt(n^2 / (n^2 + ca1^2)),
                m2_MD * sqrt(n^2 / (n^2 + ca2^2)),
                m3_MD * sqrt(n^2 / (n^2 + ca3^2))
            ]) * adjoint(PMNS)
            for i in 1:3
                for j in 1:3
                    aM1[3 * n + i, j] = sqrt(2) * params.Darkdim_radius * MDcoff[i, j] * umev
                end
            end
        end

        # Fill in the aM2 matrix
        for n in 1:cfg.N_KK
            aMD2 = PMNS * Diagonal([
                sqrt(n^2 + ca1^2),
                sqrt(n^2 + ca2^2),
                sqrt(n^2 + ca3^2)
            ]) * adjoint(PMNS)
            for i in 1:3
                for j in 1:3
                    aM2[3 * n + i, 3 * n + j] = aMD2[i, j]
                end
            end
        end

        aM = aM1 + aM2
        aaMM = Hermitian(conj(transpose(aM)) * aM)

        h, U = decompose(aaMM, eigen_method)
        h = h / (params.Darkdim_radius^2 * umev^2)
        return U, h
    end
end

function get_matrices(cfg::Darkdim_cas, eigen_method::EigenMethod=DefaultEigen())

    function get_lambda(ca, m)
        MP = 2.435e18 # GeV
        M5 = 1e6 # GeV
        vev = 174e9 # eV
        MD = (vev * M5 / MP)
        x = 2 * π * ca
        b = iszero(x) ? one(x) : sqrt(x / (expm1(x)))
        m / (MD * b)
    end

    function matrices(params::NamedTuple)
        MP = 2.435e18 # GeV
        M5 = 1e6 # GeV
        vev = 174e9 # eV

        m1, m2, m3 = get_abs_masses(params)

        ca1 = params.ca1
        ca2 = params.ca2
        ca3 = params.ca3

        λ₁ = get_lambda(ca1, m1)
        λ₂ = get_lambda(ca2, m2)
        λ₃ = get_lambda(ca3, m3)

        lambda_list = [λ₁, λ₂, λ₃]

        m1_MD, m2_MD, m3_MD = (vev * M5 / MP) .* lambda_list

        PMNS = get_PMNS(params)

        #MD is the Dirac mass matrix that appears in the Lagrangian. Note the difference with ADD through the multiplication by c.

        # Compute MDc00
        MDc00 = PMNS * Diagonal([m1, m2, m3]) * adjoint(PMNS)

        # Initialize aM1 matrix
        aM1 = similar(PMNS, 3*(cfg.N_KK+1), 3*(cfg.N_KK+1))
        aM2 = similar(PMNS, 3*(cfg.N_KK+1), 3*(cfg.N_KK+1))
        fill!(aM1, zero(eltype(aM1)))
        fill!(aM2, zero(eltype(aM2)))

        # Fill in the aM1 matrix for the first term
        for i in 1:3
            for j in 1:3
                aM1[i, j] = params.Darkdim_radius * MDc00[i, j] * umev
            end
        end

        # Update aM1 matrix for the second term
        for n in 1:cfg.N_KK
            MDcoff = PMNS * Diagonal([
                m1_MD * sqrt(n^2 / (n^2 + ca1^2)),
                m2_MD * sqrt(n^2 / (n^2 + ca2^2)),
                m3_MD * sqrt(n^2 / (n^2 + ca3^2))
            ]) * adjoint(PMNS)
            for i in 1:3
                for j in 1:3
                    aM1[3 * n + i, j] = sqrt(2) * params.Darkdim_radius * MDcoff[i, j] * umev
                end
            end
        end

        # Fill in the aM2 matrix
        for n in 1:cfg.N_KK
            aMD2 = PMNS * Diagonal([
                sqrt(n^2 + ca1^2),
                sqrt(n^2 + ca2^2),
                sqrt(n^2 + ca3^2)
            ]) * adjoint(PMNS)
            for i in 1:3
                for j in 1:3
                    aM2[3 * n + i, 3 * n + j] = aMD2[i, j]
                end
            end
        end

        aM = aM1 + aM2
        aaMM = Hermitian(conj(transpose(aM)) * aM)

        h, U = decompose(aaMM, eigen_method)
        h = h / (params.Darkdim_radius^2 * umev^2)
        return U, h
    end
end



function get_matrices(cfg::NND, eigen_method::EigenMethod=DefaultEigen())

   function get_Nnaturalness(params::NamedTuple)
        
        N_int = round(Int, ForwardDiff.value(params[:N])) 
        N_dual = params[:N]   
        r=params[:r]  
        
        η=1+ 1/N_dual #params[:η]
        
        T = promote_type(
            typeof(params[:N]), 
            typeof(params[:m₀]),
            typeof(params[:r]), 
            typeof(params[:Δm²₂₁]), 
            typeof(params[:Δm²₃₁]),
            typeof(params[:δCP]),
            typeof(params[:θ₁₂]),
            typeof(params[:θ₁₃]),
            typeof(params[:θ₂₃])
        ) 

        m1, m2, m3 = get_abs_masses(params)

        
        m1_T = T(m1)
        m2_T = T(m2) 
        m3_T = T(m3)
        
        factor=(η-1) * 2^(1/(N_dual-1)) 
        factorN=factor #0.5*(η-1)*(1+(N_dual/(η-1)))

        if r>=0.0
            scale_1= (m1_T ^2)/(r*factor)
            scale_2= (m2_T ^2)/(r*factor)
            scale_3= (m3_T ^2)/(r*factor)
        end

      

        matrix_e=zeros(T, N_int,N_int)
        matrix_m=zeros(T, N_int,N_int)
        matrix_t=zeros(T, N_int,N_int)

      
    
        for i in 1:N_int
            
            sqrt_i = sqrt(T(2*(i-1)) + T(params[:r]))
           
            
            for j in 1:N_int
                
                sqrt_j =sqrt(T(2*(j-1)) + T(params[:r]))

                
                if i == j

                    matrix_e[i, j] =sqrt_i * sqrt_j *η
                    matrix_m[i, j] =sqrt_i * sqrt_j *η
                    matrix_t[i, j] =sqrt_i * sqrt_j *η
                else
                    matrix_e[i, j] =sqrt_i * sqrt_j 
                    matrix_m[i, j] =sqrt_i * sqrt_j 
                    matrix_t[i, j] =sqrt_i * sqrt_j 
                end

            

            end


        end    
    
        # PMNS matrix 

        U = get_PMNS(params)

        eigenvalues_e, V_e = eigen(Hermitian(matrix_e))
        eigenvalues_m, V_m = eigen(Hermitian(matrix_m))
        eigenvalues_t, V_t = eigen(Hermitian(matrix_t))
        
     
        eigenvalues= Vector{T}(undef, 3*N_int)
        
        for i in 1:N_int
            eigenvalues[3*i-2] =(eigenvalues_e[i])*scale_1
            eigenvalues[3*i-1] =(eigenvalues_m[i])*scale_2
            eigenvalues[3*i] = (eigenvalues_t[i])*scale_3
        end

        
        eigenvalues[end-2] = eigenvalues[end-2]*(factor)/(factorN)
        eigenvalues[end-1] =eigenvalues[end-1]*(factor)/(factorN)
        eigenvalues[end] =  eigenvalues[end]*(factor)/(factorN)

        Vmatrix = zeros(T, 3*N_int, 3*N_int)

        col = 1
        for i in 1:N_int 

            Vmatrix[1:3:3*N_int, col] = V_e[:, i]
            col += 1
            
          
            Vmatrix[2:3:3*N_int, col] = V_m[:, i]
            col += 1
            
           
            Vmatrix[3:3:3*N_int, col] = V_t[:, i]
            col += 1
        end
      

        bigU = kron(Matrix{T}(I, N_int, N_int), U)

        FinalUmatrix = bigU * Vmatrix 

        delta_mass = Vector{T}(undef, 3*N_int)

        if r==0.0

            delta_mass[1] = zero(T)
            delta_mass[2] = T(params.Δm²₂₁)
            delta_mass[3] = T(params.Δm²₃₁)
            
           
        else

            delta_mass[1] =(eigenvalues_e[1])*scale_1-  (eigenvalues_e[1])*scale_1
            delta_mass[2] =(eigenvalues_m[1])*scale_2- (eigenvalues_e[1])*scale_1
            delta_mass[3] =(eigenvalues_t[1])*scale_3- (eigenvalues_e[1])*scale_1
        
            for i in 2:N_int
                delta_mass[3*i-2] =(eigenvalues_e[i])*scale_1-  (eigenvalues_e[1])*scale_1
                delta_mass[3*i-1] =(eigenvalues_m[i])*scale_2- (eigenvalues_e[1])*scale_1
                delta_mass[3*i] = (eigenvalues_t[i])*scale_3- (eigenvalues_e[1])*scale_1

                if i==N_int
                    delta_mass[3*i-2] =((eigenvalues_e[i])*scale_1*(factor)/(factorN))- ((eigenvalues_e[1])*scale_1)
                    delta_mass[3*i-1] =((eigenvalues_m[i])*scale_2*(factor)/(factorN))- ((eigenvalues_e[1])*scale_1)
                    delta_mass[3*i] = ((eigenvalues_t[i])*scale_3*(factor)/(factorN))- ((eigenvalues_e[1])*scale_1)
                end    
            end

            

        end
        
        h = delta_mass
        
         
        return FinalUmatrix, h , eigenvalues, V_e, V_m, V_t
    end

end


function get_matrices(cfg::NNM, eigen_method::EigenMethod=DefaultEigen())
   function get_Nnaturalness(params::NamedTuple)

       
        N_int = round(Int, ForwardDiff.value(params[:N])) 
        N_dual = params[:N]   
    
        r=params[:r]   

        η=1 + 1/N_dual 
        
        T = promote_type(
            typeof(params[:N]), 
            typeof(params[:m₀]),
            typeof(params[:r]), 
            typeof(params[:Δm²₂₁]), 
            typeof(params[:Δm²₃₁]),
            typeof(params[:δCP]),
            typeof(params[:θ₁₂]),
            typeof(params[:θ₁₃]),
            typeof(params[:θ₂₃])
        ) 

        m1, m2, m3 = get_abs_masses(params)

        
        m1_T = T(m1)
        m2_T = T(m2) 
        m3_T = T(m3)
        
        
        factor=(η-1) * 2^(1/(N_dual-1)) #first method
        factorN= factor#(1+(η-1)/N_dual)*(η-1)

        if r>=0.0
            scale_1= (m1_T)/(r*factor)
            scale_2= (m2_T)/(r*factor)
            scale_3= (m3_T)/(r*factor)
        end

       
        matrix_e=zeros(T, N_int,N_int)
        matrix_m=zeros(T, N_int,N_int)
        matrix_t=zeros(T, N_int,N_int)

      
    
        for i in 1:N_int
            
            sqrt_i = sqrt(T(2*(i-1)) + T(params[:r]))
           
            
            for j in 1:N_int
                
                sqrt_j =sqrt(T(2*(j-1)) + T(params[:r]))

                
                if i == j

                    matrix_e[i, j] =sqrt_i * sqrt_j *η
                    matrix_m[i, j] =sqrt_i * sqrt_j *η
                    matrix_t[i, j] =sqrt_i * sqrt_j *η
                else
                    matrix_e[i, j] =sqrt_i * sqrt_j 
                    matrix_m[i, j] =sqrt_i * sqrt_j 
                    matrix_t[i, j] =sqrt_i * sqrt_j 
                end


            end


        end

        
    
        # PMNS matrix 

        U = get_PMNS(params)

       eigenvalues_e, V_e = eigen(Hermitian(matrix_e))
       eigenvalues_m, V_m = eigen(Hermitian(matrix_m))
       eigenvalues_t, V_t = eigen(Hermitian(matrix_t))
      
     
       eigenvalues= Vector{T}(undef, 3*N_int)
     
        for i in 1:N_int
            eigenvalues[3*i-2] =((eigenvalues_e[i])*scale_1)^2
            eigenvalues[3*i-1] =((eigenvalues_m[i])*scale_2)^2
            eigenvalues[3*i] = ((eigenvalues_t[i])*scale_3)^2
        end

        eigenvalues[end-2] = eigenvalues[end-2]*(factor^2)/(factorN^2)
        eigenvalues[end-1] = eigenvalues[end-1]*(factor^2)/(factorN^2)
        eigenvalues[end] =  eigenvalues[end]*(factor^2)/(factorN^2)
       
        Vmatrix = zeros(T, 3*N_int, 3*N_int)

        col = 1
        for i in 1:N_int 
            Vmatrix[1:3:3*N_int, col] = V_e[:, i]
            col += 1
            
            Vmatrix[2:3:3*N_int, col] = V_m[:, i]
            col += 1
            
           
            Vmatrix[3:3:3*N_int, col] = V_t[:, i]
            col += 1
        end
        
    

        bigU = kron(Matrix{T}(I, N_int, N_int), U)

        FinalUmatrix = bigU * Vmatrix 

      

        delta_mass = Vector{T}(undef, 3*N_int)
       
        if r==0.0

            delta_mass[1] = zero(T)
            delta_mass[2] = T(params.Δm²₂₁)
            delta_mass[3] = T(params.Δm²₃₁)
            
        
        else

            delta_mass[1] =((eigenvalues_e[1])*scale_1)^2-((eigenvalues_e[1])*scale_1)^2
            delta_mass[2] =((eigenvalues_m[1])*scale_2)^2- ((eigenvalues_e[1])*scale_1)^2
            delta_mass[3] =((eigenvalues_t[1])*scale_3)^2- ((eigenvalues_e[1])*scale_1)^2 
        
            for i in 2:N_int
                delta_mass[3*i-2] =((eigenvalues_e[i])*scale_1)^2- ((eigenvalues_e[1])*scale_1)^2 
                delta_mass[3*i-1] =((eigenvalues_m[i])*scale_2)^2- ((eigenvalues_e[1])*scale_1)^2 
                delta_mass[3*i] = ((eigenvalues_t[i])*scale_3)^2- ((eigenvalues_e[1])*scale_1)^2 

                if i==N_int
                    delta_mass[3*i-2] =((eigenvalues_e[i])*scale_1*(factor)/(factorN))^2- ((eigenvalues_e[1])*scale_1)^2 
                    delta_mass[3*i-1] =((eigenvalues_m[i])*scale_2*(factor)/(factorN))^2- ((eigenvalues_e[1])*scale_1)^2 
                    delta_mass[3*i] = ((eigenvalues_t[i])*scale_3*(factor)/(factorN))^2- ((eigenvalues_e[1])*scale_1)^2 
                end    
            end

        end
       
        h = delta_mass
        
        return FinalUmatrix, h , eigenvalues, V_e, V_m, V_t
    end

end

end

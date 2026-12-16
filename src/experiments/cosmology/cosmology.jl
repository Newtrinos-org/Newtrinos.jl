module cosmology

import ..Newtrinos
using Distributions

"""
Published cosmological profile likelihoods of the neutrino mass sum Σmν, as parabolas in the effective mass sum
(defined also for negative values): χ²(Σmν) = ((Σmν − μ₀)/σ)². From DESI DR2 (Elbers et al., arXiv:2503.14744,
Table 3: parabolic fits to the frequentist profiles of DR2 BAO + CMB).
"""
const DATASETS = (
    desi_dr2_lcdm = (μ₀ = -0.036, σ = 0.043, label = "DESI DR2 BAO + CMB, ΛCDM"),
    desi_dr2_w0wa = (μ₀ = 0.024, σ = 0.078, label = "DESI DR2 BAO + CMB, w₀wₐCDM"),
    desi_dr2_w0wa_desy5 = (μ₀ = -0.007, σ = 0.068, label = "DESI DR2 BAO + CMB + DESY5, w₀wₐCDM"),
)

@kwdef struct Cosmology <: Newtrinos.Experiment
    physics::NamedTuple
    params::NamedTuple
    priors::NamedTuple
    assets::NamedTuple
    forward_model::Function
end

default_physics() = (; osc = Newtrinos.osc.configure())

"Σmν from the lightest mass `m₀` and the splittings (the ordering from the sign of Δm²₃₁)."
sum_masses(params) = sum(Newtrinos.osc.get_abs_masses(params))

"""
    configure(physics = default_physics(); dataset = :desi_dr2_lcdm)

χ² in Σmν of one of `DATASETS`. The lightest mass `m₀` is the flavour model's parameter where it has one; otherwise
(standard three flavours) this experiment adds it, with a uniform prior from 0 to 1 eV (0 allowed, the boundary of a
profile in the lightest mass).
"""
function configure(physics = default_physics(); dataset::Symbol = :desi_dr2_lcdm)
    physics = (; physics.osc)
    d = DATASETS[dataset]
    own = haskey(Newtrinos.get_params(physics.osc), :m₀)
    Cosmology(physics = physics,
              params = own ? (;) : (m₀ = 0.0,),
              priors = own ? (;) : (m₀ = Uniform(0.0, 1.0),),
              assets = (observed = d.μ₀, dataset = dataset, d...),
              forward_model = params -> Normal(sum_masses(params), d.σ))
end

"χ² of the dataset at `params` (0 at Σmν = μ₀)."
chi2(e::Cosmology, params) = ((sum_masses(params) - e.assets.μ₀) / e.assets.σ)^2

end

# Global three-flavour fit, v1: the experiments, their common physics, the physics priors and the joint likelihood.
#
#   include("fits/global_fit_v1/global_fit_v1.jl")
#   g = GlobalFitV1.setup()                              # all experiments, normal ordering
#   g = GlobalFitV1.setup(ordering = :IO)
#   g = GlobalFitV1.setup(experiments = (:t2k, :nova))   # any subset, same physics and priors
#   llh, logp, bf = Newtrinos.find_mle(g.likelihood, distprod(; g.priors...), g.params)
#
# `setup` returns (; experiments, params, priors, likelihood). Start values: experiment parameters from each experiment's
# bestfit.toml, physics parameters as below. The keystone cross-section model is not in git: its path is
# ENV["KEYSTONE_FILE"], or src/physics/xsec_data/global_model_light_13_gen.h5.
#
# Common physics. Every physics model is configured once and shared, or, where its configuration holds experiment-specific
# settings (oscillation solver, flux site, reactor-core averaging), is the same model with the same parameters:
# - cross sections (accelerator and atmospheric): one KeystoneXsec, each experiment reweighted from its own generator;
# - atmospheric flux: HKKM at each site with the same systematics, BarrEnergyBands (Barr ratios in three energy bands,
#   spectral index, up/horizontal, up/down), for Super-K, DeepCore and ORCA (their defaults differ: DeepCore and ORCA
#   use unbanded Barr, which would give them separate ratio parameters);
# - Earth: PREM with one electron-density scale, electron_density_scale (VariableDensity), for atmospheric and solar
#   neutrinos; 4 zones for atmospheric, 14 (density discontinuities, chord-averaged) for solar day/night;
# - reactor flux and IBD: the Daya Bay flux model (Huber-Mueller with free spectrum pulls) and Vogel-Beacom IBD,
#   shared parameters reactor_spectrum_pulls and reactor_energy_per_fission (JUNO and TAO keep separate Taishan fission
#   fractions: TAO's 31 days and JUNO's 207 days see different fuel compositions);
# - solar: one standard solar model (B23, correlated flux norms), one ES/capture cross-section model;
# - oscillations: three flavours, each experiment's own propagation (vacuum, matter, averaging) with the same parameters.
module GlobalFitV1

using Newtrinos, Distributions
const N = Newtrinos

const LBL = (:t2k, :nova, :minos)
const ATM = (:super_k, :deepcore_8y, :orca)
const REACTOR = (:juno, :tao, :dayabay, :kamland)
# Super-K solar: SK-I-IV day/night spectra. Borexino: the three spectral analyses (the rate-only ph1/ph2 modules are
# the same data). Radiochemical: Homestake, GALLEX/GNO, SAGE.
const SOLAR = (:sk_solar, :sno, :borexino_ph1_spectrum, :borexino_ph2_spectrum, :borexino_ph3, :chlorine, :gallex_gno, :sage)
const ALL = (LBL..., ATM..., REACTOR..., SOLAR...)
# Alternatives, not in ALL: published χ² maps replacing a sample (DeepCore 9.3-yr CNN maps instead of deepcore_8y,
# ORCA6-18 profiles instead of orca); differentiated by ForwardDiff in reverse-mode fits (common.jl).
const MAPS = (:deepcore_cnn_9yr, :orca6_18_profiles)

default_keystone_file() = get(ENV, "KEYSTONE_FILE", joinpath(pkgdir(N), "src/physics/xsec_data/global_model_light_13_gen.h5"))

"Physics priors of the global fit; Δm²₃₁ < 0 is the inverted ordering."
function osc_priors(ordering)
    (θ₁₂ = Uniform(asin(sqrt(0.2)), asin(sqrt(0.45))),
     θ₁₃ = Uniform(asin(sqrt(0.01)), asin(sqrt(0.04))),
     θ₂₃ = Uniform(asin(sqrt(0.3)), asin(sqrt(0.7))),
     δCP = Uniform(0, 2π),
     Δm²₂₁ = Uniform(4e-5, 1.1e-4),
     Δm²₃₁ = ordering === :NO ? Uniform(2.2e-3, 2.8e-3) : Uniform(-2.8e-3, -2.2e-3))
end

"Start values of the oscillation parameters (near the NuFIT 6.0 best fits; start values only)."
function osc_start(ordering)
    (θ₁₂ = asin(sqrt(0.307)), θ₁₃ = asin(sqrt(0.0220)), θ₂₃ = asin(sqrt(ordering === :NO ? 0.47 : 0.56)),
     δCP = ordering === :NO ? 3.4 : 4.9, Δm²₂₁ = 7.49e-5, Δm²₃₁ = ordering === :NO ? 2.51e-3 : -2.42e-3)
end

"The shared physics objects."
function shared_physics(; keystone_file = default_keystone_file())
    solar = N.sno.default_physics()
    (; xsec = N.xsec.configure(N.xsec.KeystoneXsec(keystone_file)),
       earth_atm = N.earth_layers.configure(N.earth_layers.VariableDensity()),
       solar_flux = solar.solar_flux, solar_xsec = solar.solar_xsec, earth_solar = solar.earth_layers)
end

"Physics of one experiment: its defaults with the shared models put in."
function physics(name, shared)
    ph = getproperty(N, name).default_physics()
    if name in LBL || name in ATM
        ph = (; ph..., xsec = shared.xsec)
    end
    if name in ATM
        flux = N.atm_flux.configure(N.atm_flux.AtmFluxConfig(nominal_model = ph.atm_flux.cfg.nominal_model,
                                                             systematics_model = N.atm_flux.BarrEnergyBands()))
        ph = (; ph..., atm_flux = flux, earth_layers = shared.earth_atm)
    end
    if name in SOLAR
        ph = (; ph..., solar_flux = shared.solar_flux, solar_xsec = shared.solar_xsec, earth_layers = shared.earth_solar)
    end
    ph
end

"""
    setup(; experiments = ALL, ordering = :NO, keystone_file, separate_xsec = ()) -> (; experiments, params, priors, likelihood)

`separate_xsec`: experiments whose cross-section parameters are their own copy, prefixed `sep_` (e.g. the accelerator
experiments, to test what the cross sections shared with the atmospheric experiments contribute); same model and priors.
"""
function setup(; experiments = ALL, ordering::Symbol = :NO, keystone_file = default_keystone_file(), separate_xsec = ())
    ordering in (:NO, :IO) || throw(ArgumentError("ordering must be :NO or :IO"))
    unknown = setdiff(experiments, ALL, MAPS)
    isempty(unknown) || throw(ArgumentError("not in the global fit: $unknown"))
    shared = shared_physics(; keystone_file)
    exps = NamedTuple{Tuple(experiments)}(map(n -> getproperty(N, n).configure(physics(n, shared)), Tuple(experiments)))
    if !isempty(separate_xsec)
        alias = Dict(k => Symbol("sep_", k) for k in keys(N.get_params(shared.xsec)))
        exps = NamedTuple{keys(exps)}(map((n, x) -> n in separate_xsec ? N.Wrapper(x, alias) : x, keys(exps), values(exps)))
    end
    pr = N.get_priors(exps)
    p = N.get_params(exps; start = :best_fit)
    osc_keys = filter(in(keys(pr)), keys(osc_priors(ordering)))
    pr = merge(pr, NamedTuple{osc_keys}(osc_priors(ordering)))
    p = merge(p, NamedTuple{osc_keys}(osc_start(ordering)))
    (; experiments = exps, params = p, priors = pr, likelihood = N.generate_likelihood(exps))
end

end

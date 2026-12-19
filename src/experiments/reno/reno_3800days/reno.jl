module reno

using DataFrames
using CSV
using Distributions
using Statistics
using BAT
using CairoMakie
using Logging
using Interpolations
using LinearAlgebra
import ValueShapes
using DelimitedFiles
using OrderedCollections
using StructArrays
using ArraysOfArrays
import YAML
import ..Newtrinos

const RHO = 2.5          # g/cm³
const YE = 0.5

@kwdef struct RENO <: Newtrinos.Experiment
    physics::NamedTuple
    params::NamedTuple
    priors::NamedTuple
    assets::NamedTuple
    forward_model::Function
    plot::Function
end

function default_physics()
    osc = Newtrinos.osc.configure(Newtrinos.osc.OscillationConfig(interaction = Newtrinos.osc.SI(), eigen_method = Newtrinos.BargerEigen()))
    xsec = Newtrinos.ibd_xsec.configure(Newtrinos.ibd_xsec.VogelBeacomO1())
    flux = Newtrinos.dayabay_flux.configure(Newtrinos.dayabay_flux.ReactorFluxConfig(average=true, overwrite_fission_fractions=[0.573, 0.073, 0.299, 0.055])) # PhysRevLett.122.232501
    (; osc, xsec, flux)
end


"""
    configure(physics=default_physics(); detectors=:all, datadir = @__DIR__, calibrate_lsnl = false)

Configure RENO. Use `detectors` to restrict the analysis to use only the near detector (:ND) or the far detector (:FD).
Defaults to all detectors (:all). `calibrate_lsnl` overwrites this option and uses the far detector's prediction
without oscillations to get a proxy for the lsnl conversion from number of photo electrons to prompt energy in MeV.
"""
function configure(physics=default_physics(); detectors=:all, datadir = @__DIR__, calibrate_lsnl = false, use_background = false)
    @info "Configuring RENO $(detectors)"
    physics = (;physics.osc, physics.xsec, physics.flux)
    assets = get_assets(datadir; calibrate_lsnl=calibrate_lsnl, detectors=detectors, use_background=use_background)
    if calibrate_lsnl
        detectors = :FD
    end
    return RENO(
        physics = physics,
        params = get_params(),
        priors = get_priors(),
        assets = assets,
        forward_model = get_forward_model(physics, assets; detectors=detectors, calibrate_lsnl=calibrate_lsnl, use_background=use_background),
        plot = get_plot(physics, assets; detectors=detectors, calibrate_lsnl=calibrate_lsnl, use_background=use_background),
    )
end

function get_params()

    # background parameters

    # detector efficiencies
    reno_efficiency = 0.7555  # pm 0.0011 (stat) pm 0.0013 (sys), quadrature and use uncorrelated between detectors_6AD
    reno_signal_loss = Float64[0.40592, 0.34873]
    
    # non-equilibrium correction
    file = YAML.load_file(joinpath(Newtrinos.dayabay_flux.datadir, "dayabay_data/parameters/reactor_nonequilibrium_correction.yaml"))
    mu = file["parameters"]["nonequilibrium_scale"][1] .* ones(4)
    reno_hanbit_1_neq_scale = mu
    reno_hanbit_2_neq_scale = mu
    reno_hanbit_3_neq_scale = mu
    reno_hanbit_4_neq_scale = mu
    reno_hanbit_5_neq_scale = mu
    reno_hanbit_6_neq_scale = mu

    # fission fractions
    data = YAML.load_file(joinpath(Newtrinos.dayabay_flux.datadir, "dayabay_data/parameters/reactor_fission_fractions_scale.yaml"), dicttype=OrderedDict{String,Any})
    fraction_scale = data["parameters"]["fission_fractions_scale"]
    isotopes = ["U235", "U238", "Pu239", "Pu241"]
    mu = collect([Float64(fraction_scale[name][1]) for name in isotopes])
    reno_hanbit_1_fission_fractions = mu
    reno_hanbit_2_fission_fractions = mu
    reno_hanbit_3_fission_fractions = mu
    reno_hanbit_4_fission_fractions = mu
    reno_hanbit_5_fission_fractions = mu
    reno_hanbit_6_fission_fractions = mu

    #spent nuclear fuel
    reno_snf_scale = ones(6)
    # thermal power scale
    reno_thermal_power_scale = ones(6)

    reno_energy_scale = ones(2)
    reno_lsnl_scale = 260.0
  
    #reno_lsnl_pulls_ND = Float64[270.1, 1.701e-2, 1.161e-4, 1.794e-4]
    #reno_lsnl_pulls_FD = Float64[275.9, 1.698e-2, 1.228e-4, 1.735e-4]
    reno_lsnl_pulls_ND = [269.4700794, 142.5325375, 1.5044154]
    reno_lsnl_pulls_FD = [275.5659137, 136.3142234, 1.3938190]

    # bg rates [per day]
    reno_acc_rate = Float64[2.30, 0.36]
    reno_fast_n_rate = Float64[1.74, 0.34]
    reno_cf_rate = Float64[0.07, 0.34]
    reno_lihe_rate = Float64[4.97, 1.02]

    reno_eres_scale = 1.0

    params = (;
        reno_lsnl_pulls_ND,
        reno_lsnl_pulls_FD,
        reno_energy_scale,
        reno_efficiency,
        reno_signal_loss,
        reno_thermal_power_scale,
        reno_snf_scale,
        reno_eres_scale,
        reno_lsnl_scale,
        reno_hanbit_1_neq_scale,
        reno_hanbit_2_neq_scale,
        reno_hanbit_3_neq_scale,
        reno_hanbit_4_neq_scale,
        reno_hanbit_5_neq_scale,
        reno_hanbit_6_neq_scale,
        reno_acc_rate,
        reno_fast_n_rate,
        reno_cf_rate,
        reno_lihe_rate,
        reno_hanbit_1_fission_fractions,
        reno_hanbit_2_fission_fractions,
        reno_hanbit_3_fission_fractions,
        reno_hanbit_4_fission_fractions,
        reno_hanbit_5_fission_fractions,
        reno_hanbit_6_fission_fractions,
    )

end

function get_priors()

    ## fission fraction scale
    # PRD states 5% uncertainty on fractions per reactor, i.e. uncorrelated
    # take fractions from 500-day paper, is overriden in `configure`
    data = YAML.load_file(joinpath(Newtrinos.dayabay_flux.datadir, "dayabay_data/parameters/reactor_fission_fractions_scale.yaml"), dicttype=OrderedDict{String,Any})
    fraction_scale = data["parameters"]["fission_fractions_scale"]

    isotopes = ["U235", "U238", "Pu239", "Pu241"]
    scale = zeros((4, 4))
    for i in 1:4
        for j in 1:4
            scale[i, j] = fraction_scale[isotopes[i]][1] * fraction_scale[isotopes[i]][2] * fraction_scale[isotopes[j]][1] * fraction_scale[isotopes[j]][2] * 0.01 * 0.01   # percent
        end
    end

    mu = collect([Float64(fraction_scale[name][1]) for name in isotopes])
    #corr_mat = hcat(data["correlations"]["fission_fractions_scale"]["matrix"]...)
    corr_mat = [
        [1.0 -0.29  -0.62  -0.48]
        [-0.29  1.0  0.38  0.39]
        [-0.62  0.38  1.0  0.84]
        [-0.48  0.39  0.84  1.0]
    ]

    cov_mat = corr_mat .* scale
    reno_hanbit_1_fission_fractions = MvNormal(mu, cov_mat)
    reno_hanbit_2_fission_fractions = MvNormal(mu, cov_mat)
    reno_hanbit_3_fission_fractions = MvNormal(mu, cov_mat)
    reno_hanbit_4_fission_fractions = MvNormal(mu, cov_mat)
    reno_hanbit_5_fission_fractions = MvNormal(mu, cov_mat)
    reno_hanbit_6_fission_fractions = MvNormal(mu, cov_mat)

    # spent nuclear fuel, assumes correlation within plant, uncorrelated between plants
    # snf correction
    file = YAML.load_file(joinpath(Newtrinos.dayabay_flux.datadir, "dayabay_data/parameters/reactor_snf.yaml"))
    snf_mu = Float64(file["parameters"]["snf_scale"][1])
    snf_sigma = snf_mu * Float64(file["parameters"]["snf_scale"][2]) * 0.01   # percent
    reno_snf_scale = MvNormal(ones(6) .* snf_mu, Diagonal(ones(6) .* snf_sigma.^2))

    #neq, assumes correlation within plant, uncorrelated between plants
    ## non-equilibrium correction
    file = YAML.load_file(joinpath(Newtrinos.dayabay_flux.datadir, "dayabay_data/parameters/reactor_nonequilibrium_correction.yaml"))
    mu = file["parameters"]["nonequilibrium_scale"][1] .* ones(4)
    sigma = mu .* file["parameters"]["nonequilibrium_scale"][2] .* 0.01 # percent

    reno_hanbit_1_neq_scale = MvNormal(mu, Diagonal(sigma.^2))
    reno_hanbit_2_neq_scale = MvNormal(mu, Diagonal(sigma.^2))
    reno_hanbit_3_neq_scale = MvNormal(mu, Diagonal(sigma.^2))
    reno_hanbit_4_neq_scale = MvNormal(mu, Diagonal(sigma.^2))
    reno_hanbit_5_neq_scale = MvNormal(mu, Diagonal(sigma.^2))
    reno_hanbit_6_neq_scale = MvNormal(mu, Diagonal(sigma.^2))
    
    #global_rate = Normal(36.02, 0.81)

    reno_energy_scale = MvNormal(ones(2), Diagonal([0.0015, 0.0015].^2))

    eff = 0.7555
    # add all errors in quadrature, largest is uncorrelated, hence take all as uncorrelated
    #err = sqrt(0.0011^2 + 0.0013^2 + 0.0146^2)
    err = eff * 0.002
    reno_efficiency = Normal(eff, err)

    ibd_loss = [0.40592, 0.34873]
    reno_signal_loss = MvNormal(ibd_loss, Diagonal([0.00013, 0.00066].^2))

    lsnl_pulls_ND_mu = Float64[270.1, 1.701e-2, 1.161e-4, 1.794e-4]
    variance = Diagonal([1.3, 0.247e-2, 0.117e-4, 0.299e-4].^2)
    reno_lsnl_pulls_ND = MvNormal(lsnl_pulls_ND_mu, variance)
    
    lsnl_pulls_FD_mu = Float64[275.9, 1.698e-2, 1.228e-4, 1.735e-4]
    variance = Diagonal([1.0, 0.151e-2, 0.123e-4, 0.176e-4].^2)
    #reno_lsnl_pulls_FD = MvNormal(lsnl_pulls_FD_mu, variance)
    cov_ND = [
        7.80421255e+00  5.83982007e+01  6.52921018e-01;
        5.83982007e+01  4.84205535e+02  5.70024122e+00;
        6.52921018e-01  5.70024122e+00  6.96705364e-02
    ]
    cov_FD = [
        1.81416101e+00  1.47395352e+01  1.80143316e-01;
        1.47395352e+01  1.35810740e+02  1.77830488e+00;
        1.80143316e-01  1.77830488e+00  2.47880242e-02
    ]
    mu_ND = [269.4700798008335, 142.5325406540759, 1.5044154304916701]
    mu_FD = [275.9620956833391, 139.48001440119128, 1.4293719495540724]
    reno_lsnl_pulls_ND = MvNormal(mu_ND, cov_ND)
    reno_lsnl_pulls_FD = MvNormal(mu_FD, cov_FD)

    reno_lsnl_scale = Truncated(Normal(250, 40), 150, 350)

    # TODO: make wider to accomodate lack of knowledge about load factors
    reno_thermal_power_scale = MvNormal(ones(6), Diagonal(ones(6) .* 0.02^2))
    # bg rates [per day]
    reno_acc_rate = MvNormal([2.30, 0.36], Diagonal([0.02, 0.01].^2))
    reno_fast_n_rate = MvNormal([1.74, 0.34], Diagonal([0.08, 0.02].^2))
    reno_cf_rate = MvNormal([0.07, 0.34], Diagonal([0.01, 0.04].^2))
    reno_lihe_rate = MvNormal([4.97, 1.02], Diagonal([0.17, 0.12].^2))

    reno_eres_scale = Normal(1.0, 0.05)

    priors = (;
        reno_lsnl_pulls_ND,
        reno_lsnl_pulls_FD,
        reno_energy_scale,
        reno_efficiency,
        reno_signal_loss,
        reno_thermal_power_scale,
        reno_eres_scale,
        reno_snf_scale,
        reno_lsnl_scale,
        reno_acc_rate,
        reno_fast_n_rate,
        reno_cf_rate,
        reno_lihe_rate,
        reno_hanbit_1_neq_scale,
        reno_hanbit_2_neq_scale,
        reno_hanbit_3_neq_scale,
        reno_hanbit_4_neq_scale,
        reno_hanbit_5_neq_scale,
        reno_hanbit_6_neq_scale,
        reno_hanbit_1_fission_fractions,
        reno_hanbit_2_fission_fractions,
        reno_hanbit_3_fission_fractions,
        reno_hanbit_4_fission_fractions,
        reno_hanbit_5_fission_fractions,
        reno_hanbit_6_fission_fractions,
    )
end


function get_assets(datadir = @__DIR__; detectors=:all, calibrate_lsnl = false, use_background = false)
    @info "Loading RENO data"


    livetime_ND_days = 3307.25
    livetime_FD_days = 3737.85

    livetime_days = [livetime_ND_days, livetime_FD_days]

    livetime_ND = livetime_ND_days * 60 * 60 * 24
    livetime_FD = livetime_FD_days * 60 * 60 * 24
    

    n_p_ND = 11.8885e29 # https://doi.org/10.1016/j.nima.2012.12.121
    n_p_FD = 11.8858e29

    fine_binning_Edep = collect(LinRange(0, 12, 241))

    # create the exposure for each year, to be multiplied by the yearly load factor-multiplied reactor flux
    function exp_online_fraction(year)
        if year == 2011
            return 5 / 12
        elseif year == 2023
            return 3 / 12
        elseif year >= 2012 && year <=2022
            return 1.
        else 
            return 0.
        end
    end


    weights = [exp_online_fraction(y) for y=2011:2023]
    total_weights = sum(weights)

    all_load_factors = []
    for i=1:6
        path = joinpath(datadir, "data/hanbit_$(i).csv")
        data = CSV.read(path, DataFrame)
        load_factors = Float64[]
        for year=2011:2023
            idx = findall(data[!, 1] .== year)[1]
            push!(load_factors, data[!, 7][idx] * 1e-2)   # percent -> factor
        end
        push!(all_load_factors, load_factors)
    end
 
    reactors = DataFrame(
        Reactor = ["Hanbit-1", "Hanbit-2", "Hanbit-3", "Hanbit-4", "Hanbit-5", "Hanbit-6"],
        Core = [1, 2, 3, 4, 5, 6],
        Power_GW_th = [2.787, 2.787, 2.825, 2.825, 2.825, 2.825],   # PRIS data
        Baseline_ND = [667.9, 451.8, 304.8, 336.1, 513.9, 739.1],   # from technical design report, arxiv:1003.1391
        Baseline_FD = [1556.5, 1456.2, 1395.9, 1381.3, 1413.8, 1490.1],
        # Load factors from PRIS, already account for offline time
        load_factor = all_load_factors
    )

    # distribute the detector online time over the observation campaign
    annual_livetime_ND = livetime_ND .* weights / total_weights
    annual_livetime_FD = livetime_FD .* weights / total_weights

    # Read in data, bins are the same for ND and FD
    file = joinpath(datadir, "data/Fig7_ND.csv")
    df=DataFrame(CSV.File(file, delim=","))
    Ebins = unique(vcat(df[!, 1], df[!, 2]))
    Ec = (Ebins[1:end-1] + Ebins[2:end]) / 2
    bin_width = diff(Ebins)

    hist_to_count = bin_width / 0.2

    bg_ND = OrderedDict()
    bg_ND["fast_n"] = df[!, 4] .* hist_to_count
    bg_ND["acc"] = df[!, 5] .* hist_to_count
    bg_ND["lihe"] = df[!, 6] .* hist_to_count
    bg_ND["cf"] = df[!, 7] .* hist_to_count

    IBD_observed_ND = Int.(round.(df[!, 3] .* hist_to_count))

    file = joinpath(datadir, "data/Fig7_FD.csv")
    df = DataFrame(CSV.File(file, delim=","))
    IBD_observed_FD = Int.(round.(df[!, 3] .* hist_to_count))
    bg_FD = OrderedDict()
    bg_FD["fast_n"] = df[!, 4] .* hist_to_count
    bg_FD["acc"] = df[!, 5] .* hist_to_count
    bg_FD["lihe"] = df[!, 6] .* hist_to_count
    bg_FD["cf"] = df[!, 7] .* hist_to_count

    if use_background
        for k in keys(bg_ND)
            @. IBD_observed_ND += Int(round(bg_ND[k]))
            @. IBD_observed_FD += Int(round(bg_FD[k]))
        end
    end

    #normalise counts to a shape
    for k in keys(bg_FD)
        bg_FD[k] ./= sum(bg_FD[k])
        bg_ND[k] ./= sum(bg_ND[k])
    end

    if !calibrate_lsnl && detectors == :all
        observed = vcat(IBD_observed_ND, IBD_observed_FD)
    elseif calibrate_lsnl
        # use far detector no-osc prediction as observed
        df = df=DataFrame(CSV.File(joinpath(datadir, "data/Fig8_far.csv"), delim=","))
        observed = convert(Vector{Int64}, round.(df[!, 4] .* hist_to_count))
    elseif detectors == :ND
        observed = IBD_observed_ND
    elseif detectors == :FD
        observed = IBD_observed_FD
    end




    def_params = get_params()
    lsnl_scale_ND = alt_lsnl(3.5, def_params.reno_lsnl_pulls_ND)
    lsnl_scale_FD = alt_lsnl(3.5, def_params.reno_lsnl_pulls_FD)

    lsnl_scale = [lsnl_scale_ND, lsnl_scale_FD]

    assets = (;
        reactors,
        Ebins,
        Ec,
        livetime_FD,
        livetime_ND,
        livetime_days,
        annual_livetime_ND,
        annual_livetime_FD,
        hist_to_count,
        bg_ND,
        bg_FD,
        n_p_ND,
        n_p_FD,
        lsnl_scale,
        fine_binning_Edep,
        observed,
    )
end

"""
    nue_survival(E, L, params)

Vacuum three-flavour survival probability P(ν̄e → ν̄e) = 1 - 4 Σᵢ<ⱼ |Uₑᵢ|²|Uₑⱼ|² sin²(Δm²ⱼᵢ L / 4E) for energies `E` [GeV]
(rows) and baselines `L` [km] (columns), with the phase convention of `Newtrinos.osc` (`F_units`).
"""
function nue_survival(E, L, params)
    s12², s13² = sin(params.θ₁₂)^2, sin(params.θ₁₃)^2
    ue1, ue2, ue3 = (1 - s12²) * (1 - s13²), s12² * (1 - s13²), s13²
    dm21, dm31 = params.Δm²₂₁, params.Δm²₃₁
    dm32 = dm31 - dm21
    k = Newtrinos.osc.F_units / 2
    @. 1 - 4 * (ue1 * ue2 * sin(k * dm21 * L' / E)^2 + ue1 * ue3 * sin(k * dm31 * L' / E)^2 + ue2 * ue3 * sin(k * dm32 * L' / E)^2)
end


"""
    lsnl(Ep, params)

Returns Q / Etrue as function of energy. Eq. (3) of PhysRevD.98.012002
"""
function lsnl(Ep, params)
    return @. (params[1] - params[2]  / (1.0 - exp(-params[3] * Ep - params[4])))
end

function alt_lsnl(E, params)
    return @. (params[1] - params[2] / (E + params[3]))
end

"""
    eres(E)
Return relative energy resolution as function of energy, Fig. 11 of PhysRevD.98.012002 and Equation to the left of the figure.
"""
function eres(E)
    return 0.079 / sqrt(E + 0.3) * E
end

const lsnl_min_energy = 0.7

function get_forward_model(physics, assets; detectors=:all, calibrate_lsnl = false, use_background = false)

    layers = StructArray{Newtrinos.Layer}((radius = [6371.0], p_density = [RHO * YE], n_density = [RHO * (1 - YE)]))


    E_ana = assets.Ebins
    E_fine = collect(E_ana[1]:0.02:E_ana[end])
    # E_fine_c = (E_fine[1:end-1] + E_fine[2:end]) / 2

    fine_binning_Edep = assets.fine_binning_Edep

    fine_binning_Edep_c = (fine_binning_Edep[1:end-1] + fine_binning_Edep[2:end]) ./ 2
    
    mesh = Newtrinos.Helpers.ibd_integral_mesh(physics.xsec, fine_binning_Edep)
    E_nu_mesh = mesh.E_nu_mesh
    #E_nu_mesh_c = (E_nu_mesh[1:end-1] + E_nu_mesh[2:end]) ./ 2
    integral_weights = mesh.integral_weights
    NQ = mesh.NQ
    NFc = mesh.NFc
    NF = length(E_nu_mesh)
    E_nu_GeV = E_nu_mesh ./ 1e3
    lsnl_mask = fine_binning_Edep[1:end-1] .>= lsnl_min_energy - 1e-9
    mesh_flux = physics.flux.flux_on_mesh(E_nu_mesh)
    
    final_rebin_idx = Newtrinos.Helpers.rebin_index(fine_binning_Edep, E_ana)
    # check which are actually independent and which are correlated between reactors
    ffs_symbols = [
        :reno_hanbit_1_fission_fractions,
        :reno_hanbit_2_fission_fractions,
        :reno_hanbit_3_fission_fractions,
        :reno_hanbit_4_fission_fractions,
        :reno_hanbit_5_fission_fractions,
        :reno_hanbit_6_fission_fractions,
    ]
    neq_symbols = [
        :reno_hanbit_1_neq_scale,
        :reno_hanbit_2_neq_scale,
        :reno_hanbit_3_neq_scale,
        :reno_hanbit_4_neq_scale,
        :reno_hanbit_5_neq_scale,
        :reno_hanbit_6_neq_scale,
    ]
    annual_livetime_symbols = [
        :annual_livetime_ND,
        :annual_livetime_FD,
    ]
    n_p_symbols = [
        :n_p_ND,
        :n_p_FD,
    ]
    lsnl_pulls_symb = [
        :reno_lsnl_pulls_ND,
        :reno_lsnl_pulls_FD,
    ]

    function reactor_fluxes(params)
        flux_r(r; kw...) = mesh_flux(params.reno_thermal_power_scale[r], params.reactor_energy_per_fission,
            params[ffs_symbols[r]], params.reactor_spectrum_pulls, params[neq_symbols[r]], params.reno_snf_scale[r], r; kw...)
        # the free spectrum correction is common to all reactors: computed once
        main1, neq1, snf1, correction = flux_r(1)
        vcat([(main1 .* correction .+ neq1, snf1)],
             [(main .* correction .+ neq, snf) for (main, neq, snf, _) in (flux_r(r; correction) for r in 2:6)])
        #vcat([(main1 .* correction, snf1)],
        #     [(main .* correction, snf) for (main, neq, snf, _) in (flux_r(r; correction) for r in 2:6)])
    end

    # for standard three-flavour vacuum oscillations the closed form of P(ν̄e → ν̄e) is used (identical to osc_prob,
    # but much cheaper with dual numbers); any other oscillation model goes through osc_prob
    osc = physics.osc
    oc = osc.cfg
    standard_osc = oc.flavour isa Newtrinos.osc.ThreeFlavour && oc.interaction isa Newtrinos.osc.Vacuum &&
                   oc.propagation isa Newtrinos.osc.Basic && oc.states isa Newtrinos.osc.All
    matter_osc =  oc.flavour isa Newtrinos.osc.ThreeFlavour && oc.interaction isa Newtrinos.osc.SI &&
                   oc.propagation isa Newtrinos.osc.Basic && oc.states isa Newtrinos.osc.All

    load_factors = assets.reactors[!, :load_factor]
    nominal_thermal_power = assets.reactors[!, :Power_GW_th]

    function get_counts(det)
        #i = 0
        if det == :ND
            i = 1
        elseif det == :FD
            i = 2
        else
            @error "This is not allowed"
        end
        #background dictionary
        if det == :ND
            bg_dict = assets.bg_ND
        else
            bg_dict = assets.bg_FD
        end
        # get baselines to detector
        L = assets.reactors[!, "Baseline_$(String(det))"]
        baselines_km = L ./ 1e3
        paths = [VectorOfVectors{Newtrinos.Path}([[Newtrinos.Path(_L, 1) ]]) for _L in baselines_km]
        function survival_probabilities(params)
            #matter_osc && return [osc.osc_prob(E_nu_GeV, path, layers, params, anti=true)[:, 1, 1, 1] for path in paths]
            standard_osc || return [osc.osc_prob(E_nu_GeV, [L], params, anti=true)[:, 1, 1, 1] for L in baselines_km]
            [nue_survival(E_nu_GeV, L, params) for L in baselines_km]
        end
        L2 = 4 * pi .* L.^2;
        invL2 = inv.(L2);

        annual_lifetime = assets[annual_livetime_symbols[i]]

        P_th_seconds = zeros(6)
        
        for reactor=1:6
            P_th_seconds[reactor] = sum(annual_lifetime .* load_factors[reactor] .* nominal_thermal_power[reactor])
        end

        flux_norm = 1e-45 * assets[n_p_symbols[i]] .* P_th_seconds .* invL2
        spec_prefac_snf = 1e-45 * assets[n_p_symbols[i]]* sum(annual_lifetime) .* invL2 .* nominal_thermal_power 

        function neutrino_counts(params, fluxes, P)
            T = promote_type(
                eltype(params.reno_lsnl_pulls_ND),
                eltype(params.reno_lsnl_pulls_FD),
                eltype(params.reno_energy_scale),
                eltype(params.reno_efficiency),
                eltype(params.reno_thermal_power_scale),
                eltype(params.reno_snf_scale),
                eltype(params.reno_eres_scale),
                eltype(params.reno_hanbit_1_neq_scale),
                eltype(params.reno_hanbit_2_neq_scale),
                eltype(params.reno_hanbit_3_neq_scale),
                eltype(params.reno_hanbit_4_neq_scale),
                eltype(params.reno_hanbit_5_neq_scale),
                eltype(params.reno_hanbit_6_neq_scale),
                eltype(params.reno_hanbit_1_fission_fractions),
                eltype(params.reno_hanbit_2_fission_fractions),
                eltype(params.reno_hanbit_3_fission_fractions),
                eltype(params.reno_hanbit_4_fission_fractions),
                eltype(params.reno_hanbit_5_fission_fractions),
                eltype(params.reno_hanbit_6_fission_fractions),
                eltype(params.reactor_spectrum_pulls),
                eltype(params.reactor_energy_per_fission),
                eltype(params.θ₁₃),
                eltype(params.θ₁₂),
                eltype(params.θ₂₃),
                eltype(params.Δm²₂₁),
                eltype(params.Δm²₃₁),
                eltype(params.δCP),
            )

            interm_spec = zeros(T, NF)
            @inbounds for r in 1:6
                flux_r, snf_r = fluxes[r]
                @views @. interm_spec += (params.reno_thermal_power_scale[r] * flux_norm[r] * flux_r + spec_prefac_snf[r] * snf_r) * P[r]
                # @views @. interm_spec += (params.reno_thermal_power_scale[r] * flux_norm[r] * flux_r) * P[r]
            end
            interm_spec .*= integral_weights
            spec = vec(sum(reshape(interm_spec, NQ, NFc), dims = 1))
            #E_vis_edges = alt_lsnl(
            #    fine_binning_Edep,
            #    params[lsnl_pulls_symb[i]]
            #) ./ params.reno_lsnl_scale .* fine_binning_Edep .* params.reno_energy_scale[i]
            E_vis_edges = fine_binning_Edep .* params.reno_energy_scale[i]
            # visible spectrum at E_fine
            evis_spectrum = Newtrinos.Helpers.project_to_bins(E_vis_edges, spec .* lsnl_mask, fine_binning_Edep)
            sigma_E = eres.(fine_binning_Edep_c) .* params.reno_eres_scale
            erec_spectrum = Newtrinos.Helpers.smear_bin_centres(evis_spectrum, sigma_E, fine_binning_Edep)
            ana_counts = Newtrinos.Helpers.rebin(erec_spectrum, final_rebin_idx, length(assets.Ebins) - 1) .* params.reno_efficiency .* (1.0 - params.reno_signal_loss[i])
            return ana_counts
        end

        function background_counts(params)
            _acc = bg_dict["acc"]
            _fast_n = bg_dict["fast_n"]
            _lihe = bg_dict["lihe"]
            _cf = bg_dict["cf"]
            return @. (_acc * params.reno_acc_rate[i] + _fast_n * params.reno_fast_n_rate[i] + _lihe * params.reno_lihe_rate[i] + _cf * params.reno_cf_rate[i]) * assets.livetime_days[i]
        end
        
        neutrino_counts(params) = neutrino_counts(params, reactor_fluxes(params), survival_probabilities(params))
        if calibrate_lsnl || !use_background
            return neutrino_counts
        end
        neutrino_counts, background_counts
    end

    dets = []
    if calibrate_lsnl
        push!(dets, :FD)
    elseif detectors == :all
        push!(dets, :ND)
        push!(dets, :FD)
    else
        push!(dets, detectors)
    end

    funcs = [get_counts(det) for det in dets]

    function forward_model(params)
        output = []
        for f in funcs
            if use_background
                push!(output, f[1](params) .+ f[2](params))
            else
                push!(output, f(params))
            end
        end
        expected = vcat(output...)
        λ = max.(expected, floatmin(Float64))
        distprod(Poisson.(λ))
    end

    forward_model
end

function get_plot(physics, assets; detectors=:all, calibrate_lsnl = false, use_background = false)
    function plot(params)
        fwd = get_forward_model(physics, assets; detectors=detectors, calibrate_lsnl=calibrate_lsnl, use_background = use_background)
        f = Figure()
        axes = []
        axes_rel = []

        det = []

        push!(axes, Axis(f[1, 1],  ylabel="Counts / 0.2MeV"))
        push!(axes_rel, Axis(f[2, 1], ylabel="Observed/predicted", xlabel="Prompt energy [MeV]"))
        if !calibrate_lsnl && detectors == :all
            push!(axes, Axis(f[1, 2], ylabel="Counts / 0.2MeV",))
            push!(axes_rel, Axis(f[2, 2], ylabel="Observed/predicted", xlabel="Prompt energy [MeV]"))
            push!(det, :ND)
            push!(det, :FD)
        elseif calibrate_lsnl
            push!(det, :FD)
        else
            push!(det, detectors)
        end
        Ec = assets.Ec

        sig = fwd(params)
        m = mean(sig)
        s = sqrt.(var(sig))

        Ec = assets.Ec
        Ebins = assets.Ebins
        bin_width = diff(Ebins)
        
        for (c, (det, ax, ax_rel)) in enumerate(zip(det, axes, axes_rel))
            if c == 1
                _start = 1
                _end = 26
            else
                _start = 27
                _end = 52
            end
            # plot total model prediction and ratio observed/expected
            scatter!(ax, Ec, assets.observed[_start:_end] ./ assets.hist_to_count, color=:black, label="Observed")
            stephist!(ax, Ec, weights=m[_start:_end] ./ assets.hist_to_count, bins=assets.Ebins, label="Newtrinos.jl, signal")
            barplot!(ax, Ec, (m.+s)[_start:_end] ./ assets.hist_to_count, width=bin_width, gap=0, fillto=(m .- s)[_start:_end] ./ assets.hist_to_count, alpha=0.5, label="standard deviation")
            scatter!(ax_rel, Ec, (assets.observed ./ m)[_start:_end], color="black")
            barplot!(ax_rel, Ec, 1.0 .+ (s ./ m)[_start:_end], width=bin_width, gap=0, fillto=1.0 .- (s./m)[_start:_end], alpha=0.5, label="Standard deviation")
            hlines!(ax_rel, 1, label="Expected")
            #plot background contribution
            i = 0
            if det == :ND
                bg_dict = assets.bg_ND
                livetime = assets.livetime_days[1]
                i = 1
            elseif det == :FD
                bg_dict = assets.bg_FD
                livetime = assets.livetime_days[2]
                i = 2
            end
            scale = assets.hist_to_count
            fillto = zeros(length(Ec))
            if use_background
                for bg in keys(bg_dict)
                    par_key = Symbol("reno_$(bg)_rate")
                    counts = params[par_key][i] .* bg_dict[bg] ./ scale .* livetime
                    barplot!(ax, Ec, counts .+ fillto, width=bin_width, gap=0, fillto=fillto, label=bg)
                    @. fillto += counts / scale
                end
            end


            xlims!(ax, assets.Ebins[1], assets.Ebins[end])
            xlims!(ax_rel, assets.Ebins[1], assets.Ebins[end])
            if det == :ND
                ylims!(ax_rel, 0.98, 1.02)
            else
                ylims!(ax_rel, 0.95, 1.05)
            end
        end
        #stephist!(ax, Ec, weights=assets.observed ./assets.hist_to_count,bins=assets.Ebins, color=:grey, label="Observed")
        # stephist!(ax2, Ec, weights = sig ./ assets.observed, bins=assets.Ebins, label="Newtrinos.jl signal / Juno signal")
        
        #for (k, h) in pairs(bg)
        #    stephist!(ax, Ec, weights = h ./assets.hist_to_count, bins=assets.Ebins, label=String(k), color=colors[k])
        #end
        
        # relative deviation
        #=
        scatter!(ax2, Ec, assets.observed ./ m, color="black")
        barplot!(ax2, Ec, 1 .+ s ./ m, width=bin_width, gap=0, fillto=1.0 .- s./m, alpha=0.5, label="Standard deviation")
        hlines!(ax2, 1, label="Expected")
        axislegend(ax, position=:rt)
        =#
        rowsize!(f.layout, 1, Relative(3/4))
        rowgap!(f.layout, 1, 0)


        return f
    end

end

end
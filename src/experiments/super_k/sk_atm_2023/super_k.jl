module super_k

using CSV, DataFrames
using Interpolations
using CairoMakie
using Distributions
using DensityInterface
using BAT
using Accessors
using StatsBase
using Statistics: mean
using Printf
using SpecialFunctions: besseli
using JLD2
using Optim
using ..Newtrinos
import ForwardDiff

@kwdef struct SuperKAtm <: Newtrinos.Experiment
    physics::NamedTuple
    params::NamedTuple
    priors::NamedTuple
    assets::NamedTuple
    forward_model::Function
    plot::Function
    plot_bins::Function
end

function default_physics()
    # Spray propagation: sigma_E matched to logE grid for Nyquist (no aliasing),
    # sigma_h = 10 km atmospheric production height uncertainty
    dlogE = 4.0 / 200.0  # logE grid step
    sigma_E = 10.0^dlogE - 1.0  # ~ 0.047, fractional energy smearing
    propagation = Newtrinos.osc.Spray(averaging=:gaussian, σ_E=sigma_E, σ_h=10.0)
    osc = Newtrinos.osc.configure(Newtrinos.osc.OscillationConfig(interaction=Newtrinos.osc.SI(), propagation=propagation, eigen_method=Newtrinos.BargerEigen()))
    atm_flux = Newtrinos.atm_flux.configure(Newtrinos.atm_flux.AtmFluxConfig(
        nominal_model=Newtrinos.atm_flux.HKKM("kam-ally-20-01-mtn-solmin.d"),
        systematics_model=Newtrinos.atm_flux.BarrEnergyBands()))
    earth_layers = Newtrinos.earth_layers.configure(Newtrinos.earth_layers.VariableDensity())
    xsec = Newtrinos.xsec.configure(Newtrinos.xsec.H2O_PCA())
    (; osc, atm_flux, earth_layers, xsec)
end

function configure(physics=default_physics(); analysis_mask = :default)
    physics = (;physics.osc, physics.atm_flux, physics.earth_layers, physics.xsec)
    assets = get_assets(physics; analysis_mask)
    return SuperKAtm(
        physics = physics,
        params = get_params(),
        priors = get_priors(),
        assets = assets,
        forward_model = get_forward_model(physics, assets),
        plot = get_plot(physics, assets),
        plot_bins = get_plot_bins(physics, assets)
    )
end

function read_sk_file(filepath::String)
    df = CSV.read(filepath, DataFrame; delim=' ', ignorerepeated=true, comment="#", header=false)
    rename!(df, [
        :Counts, :EnergyAvg, :EnergyRMS, :EnergyQuantile2_3Percent, :EnergyQuantile15_9Percent,
        :EnergyQuantile50_0Percent, :EnergyQuantile84_1Percent, :EnergyQuantile97_7Percent,
        :CosZAvg, :CosZRMS, :CosZQuantile2_3Percent, :CosZQuantile15_9Percent,
        :CosZQuantile50_0Percent, :CosZQuantile84_1Percent, :CosZQuantile97_7Percent
    ])
    return df
end


# 2-component LogNormal mixture for energy response.
# Equivalent to a 2-Gaussian mixture in log₁₀(E) space.
# Fits all 7 data release statistics: 5 quantiles + mean + std (in linear E).
# Two overlapping components produce smooth, nearly-unimodal distributions with
# enough flexibility to capture asymmetry, while analytic moments keep fitting fast.
# Falls back to single LogNormal when K=2 produces spurious tails.

const _LN10 = log(10.0)

function lognormal_mix_cdf(E, μs, σs, ws)
    x = log10(E)
    ws[1] * cdf(Normal(μs[1], σs[1]), x) + ws[2] * cdf(Normal(μs[2], σs[2]), x)
end

function lognormal_mix_mean(μs, σs, ws)
    ws[1] * exp(μs[1] * _LN10 + 0.5 * σs[1]^2 * _LN10^2) +
    ws[2] * exp(μs[2] * _LN10 + 0.5 * σs[2]^2 * _LN10^2)
end

function lognormal_mix_std(μs, σs, ws)
    m1 = lognormal_mix_mean(μs, σs, ws)
    m2 = ws[1] * exp(2 * μs[1] * _LN10 + 2 * σs[1]^2 * _LN10^2) +
         ws[2] * exp(2 * μs[2] * _LN10 + 2 * σs[2]^2 * _LN10^2)
    sqrt(max(m2 - m1^2, 0.0))
end

function _mix_unpack(x, σ_min)
    μs = (x[1], x[2])
    σs = (σ_min + exp(x[3]), σ_min + exp(x[4]))
    w1 = 1.0 / (1.0 + exp(-x[5]))
    ws = (w1, 1.0 - w1)
    μs, σs, ws
end

function _mix_loss(x, eq, qp, mean_obs, std_obs, σ_min)
    μs, σs, ws = _mix_unpack(x, σ_min)
    loss = 0.0
    for i in 1:5
        c = lognormal_mix_cdf(eq[i], μs, σs, ws)
        (isnan(c) || c <= 0.0 || c >= 1.0) && return 1e10
        loss += (c - qp[i])^2
    end
    m = lognormal_mix_mean(μs, σs, ws)
    (isnan(m) || m <= 0.0 || isinf(m)) && return 1e10
    loss += 5.0 * ((m - mean_obs) / mean_obs)^2
    s = lognormal_mix_std(μs, σs, ws)
    (isnan(s) || s <= 0.0 || isinf(s)) && return 1e10
    loss += 5.0 * ((s - std_obs) / std_obs)^2
    loss
end

function _fit_lognormal_mixture(eq, mean_obs, std_obs, qp, σ_min; n_restarts=20)
    # Fit 2-component Gaussian mixture in log₁₀(E) to 5 quantiles + mean + std
    log_q = log10.(max.(eq, 1e-30))
    log_median = log_q[3]
    log_iqr = max((log_q[4] - log_q[2]) / 2.0, 0.03)
    log_range = max(log_q[5] - log_q[1], 0.05)
    log_mean = log10(max(mean_obs, 1e-30))
    to_raw_σ(σ) = log(max(σ - σ_min, 1e-4))

    best_x = nothing
    best_loss = Inf

    inits = [
        ([log_median, log_mean], [log_iqr, log_iqr*0.5], [1.0]),
        ([log_median-0.3*log_iqr, log_median+0.3*log_iqr], [log_iqr*0.8, log_iqr*0.8], [0.0]),
        ([log_q[2], log_q[4]], [log_iqr*0.5, log_iqr*0.5], [0.5]),
        ([log_median, log_q[1]+0.3*log_range], [log_iqr*1.2, log_iqr*0.3], [2.0]),
        ([log_median, log_q[5]-0.3*log_range], [log_iqr*1.0, log_iqr*0.5], [1.5]),
        ([log_median-0.05*log_iqr, log_median+0.05*log_iqr], [log_iqr, log_iqr], [0.0]),
        ([log_q[1]+0.2*log_range, log_q[5]-0.2*log_range], [log_iqr*0.6, log_iqr*0.6], [0.5]),
    ]

    for restart in 1:n_restarts
        if restart <= length(inits)
            μ_init, σ_init, w_init = inits[restart]
        else
            μ_init = [log_median + randn()*0.3*log_iqr, log_median + randn()*0.5*log_iqr]
            σ_init = [log_iqr*(0.3+0.7*rand()), log_iqr*(0.3+0.7*rand())]
            w_init = [randn()]
        end
        x0 = vcat(μ_init, to_raw_σ.(σ_init), w_init)

        try
            result = optimize(x -> _mix_loss(x, eq, qp, mean_obs, std_obs, σ_min), x0, NelderMead(),
                              Optim.Options(iterations=20000, f_reltol=1e-15))
            if Optim.minimum(result) < best_loss
                best_loss = Optim.minimum(result)
                best_x = Optim.minimizer(result)
            end
        catch
            continue
        end

        if best_x !== nothing && restart > 5 && restart % 3 == 0
            try
                result = optimize(x -> _mix_loss(x, eq, qp, mean_obs, std_obs, σ_min),
                                  best_x .+ randn(5) .* 0.02, NelderMead(),
                                  Optim.Options(iterations=20000, f_reltol=1e-15))
                if Optim.minimum(result) < best_loss
                    best_loss = Optim.minimum(result)
                    best_x = Optim.minimizer(result)
                end
            catch
            end
        end
    end

    if best_x === nothing
        return ([log_median, log_median], [log_iqr, log_iqr], [0.5, 0.5])
    end

    μs, σs, ws = _mix_unpack(best_x, σ_min)
    return (collect(μs), collect(σs), collect(ws))
end

function _fit_single_lognormal(eq, qp; n_restarts=10)
    # Fallback: single Gaussian in log₁₀(E), fits quantiles only (no moments).
    # Always produces a clean unimodal PDF with no spurious tails.
    log_q = log10.(max.(eq, 1e-30))
    log_median = log_q[3]
    log_iqr = max((log_q[4] - log_q[2]) / 2.0, 0.01)

    best_mu = log_median; best_sigma = log_iqr; best_loss = Inf
    for restart in 1:n_restarts
        mu0 = log_median + randn() * 0.05 * log_iqr
        sigma0_raw = log(log_iqr * (0.7 + 0.6 * rand()))
        try
            result = optimize(
                x -> begin
                    mu, sigma = x[1], exp(x[2])
                    sigma < 0.005 && return 1e10
                    loss = 0.0
                    for i in 1:5
                        c = cdf(Normal(mu, sigma), log_q[i])
                        (isnan(c) || c <= 0 || c >= 1) && return 1e10
                        loss += (c - qp[i])^2
                    end
                    loss
                end, [mu0, sigma0_raw], NelderMead(),
                Optim.Options(iterations=5000, f_reltol=1e-14))
            if Optim.minimum(result) < best_loss
                best_loss = Optim.minimum(result)
                best_mu = Optim.minimizer(result)[1]
                best_sigma = exp(Optim.minimizer(result)[2])
            end
        catch; end
    end
    return best_mu, best_sigma
end

function fit_energy_response(eq, mean_obs, std_obs, qp; n_restarts=20)
    # Try K=2 mixture first. If edge quantiles are badly off (spurious tails),
    # fall back to single LogNormal.
    log_q = log10.(max.(eq, 1e-30))
    log_range = max(log_q[5] - log_q[1], 0.05)
    σ_min = max(0.02, 0.05 * log_range)

    μs, σs, ws = _fit_lognormal_mixture(eq, mean_obs, std_obs, qp, σ_min; n_restarts)

    c_lo = lognormal_mix_cdf(eq[1], μs, σs, ws)
    c_hi = lognormal_mix_cdf(eq[5], μs, σs, ws)
    if abs(c_lo - qp[1]) > 0.03 || abs(c_hi - qp[5]) > 0.03
        mu, sigma = _fit_single_lognormal(eq, qp)
        return ([mu, mu], [sigma, sigma], [0.5, 0.5])
    end

    return (μs, σs, ws)
end


# Von Mises-Fisher marginal distribution in cosZ
# For vMF on S^2 with mean direction at zenith angle theta_0:
# f(cz) proportional to exp(kappa * mu_z * cz) * I_0(kappa * sqrt(1-mu_z^2) * sqrt(1-cz^2))
# where mu_z = cos(theta_0)

function _log_besseli0(x)
    x = abs(x)
    x < 500.0 ? log(besseli(0, x)) : x - 0.5 * log(2 * pi * x)
end

function _vmf_marginal_log_pdf(cz, mu_z, kappa)
    mu_perp = sqrt(max(0.0, 1.0 - mu_z^2))
    kappa * mu_z * cz + _log_besseli0(kappa * mu_perp * sqrt(max(0.0, 1.0 - cz^2)))
end

function _vmf_cdf_table(mu_z, kappa; n_pts=500)
    cz_pts = collect(range(-1.0, 1.0, length=n_pts))
    dcz = 2.0 / (n_pts - 1)
    lp = [_vmf_marginal_log_pdf(cz, mu_z, kappa) for cz in cz_pts]
    pdfs = exp.(lp .- maximum(lp))
    cumul = zeros(n_pts)
    for i in 2:n_pts
        cumul[i] = cumul[i-1] + 0.5 * (pdfs[i] + pdfs[i-1]) * dcz
    end
    cumul ./= cumul[end]
    cz_pts, cumul
end

function _vmf_cdf_at(ct, cd, x)
    x <= ct[1] && return 0.0
    x >= ct[end] && return 1.0
    i = searchsortedlast(ct, x)
    i = clamp(i, 1, length(ct) - 1)
    cd[i] + (x - ct[i]) / (ct[i+1] - ct[i]) * (cd[i+1] - cd[i])
end

function fit_vmf_cosz(cz_quantiles, qp)
    # Stage 1: mu_z from median, 1D search over kappa
    mu_z = clamp(cz_quantiles[3], -0.999, 0.999)

    sigma_cz = (cz_quantiles[4] - cz_quantiles[2]) / 2.0
    sigma_cz = max(sigma_cz, 0.001)

    best_kappa = 1.0 / sigma_cz^2
    best_mu = mu_z
    best_err = Inf

    for log_k in range(log(0.01), log(20000.0), length=50)
        k = exp(log_k)
        ct, cd = _vmf_cdf_table(mu_z, k)
        err = sum((_vmf_cdf_at.(Ref(ct), Ref(cd), cz_quantiles) .- qp).^2)
        if err < best_err
            best_err = err
            best_kappa = k
            best_mu = mu_z
        end
    end

    # Stage 2: 2D refinement around (mu_z, kappa)
    for _ in 1:2
        mu0, k0 = best_mu, best_kappa
        mu_halfwidth = min(0.1, 3.0 / sqrt(max(k0, 1.0)))
        for m in range(max(-0.999, mu0 - mu_halfwidth), min(0.999, mu0 + mu_halfwidth), length=11)
            for log_k in range(log(max(0.01, k0 * 0.7)), log(k0 * 1.4), length=11)
                k = exp(log_k)
                ct, cd = _vmf_cdf_table(m, k)
                err = sum((_vmf_cdf_at.(Ref(ct), Ref(cd), cz_quantiles) .- qp).^2)
                if err < best_err
                    best_err = err
                    best_kappa = k
                    best_mu = m
                end
            end
        end
    end

    return best_mu, best_kappa
end

function fit_vmf_edep(cz_quantiles, qp, mu_z, kappa_init, logE_grid, energy_params, bin_idx)
    # Fast fit: precompute vMF CDF on a κ grid, then binary search β + κ₀ scan
    # using interpolation instead of recomputing CDF tables.
    μs = (energy_params["mu1"][bin_idx], energy_params["mu2"][bin_idx])
    σs = (energy_params["sigma1"][bin_idx], energy_params["sigma2"][bin_idx])
    ws = (energy_params["w1"][bin_idx], energy_params["w2"][bin_idx])
    E_grid = 10 .^ logE_grid
    c_e = [lognormal_mix_cdf(e, μs, σs, ws) for e in E_grid]
    p_E = max.(diff(c_e), 0.0)
    s = sum(p_E); s > 0 && (p_E ./= s)

    cdf_e = cumsum(p_E)
    med_idx = clamp(searchsortedfirst(cdf_e, 0.5), 1, length(p_E))
    E_ref = 10.0^((logE_grid[med_idx] + logE_grid[med_idx+1]) / 2)

    active = findall(p_E .> 1e-4 * maximum(p_E))
    E_mids = [10.0^((logE_grid[i] + logE_grid[i+1]) / 2) for i in active]
    p_active = p_E[active]

    # Precompute vMF CDF at the 5 quantile points for a grid of log(κ) values.
    # κ range: kappa_init * 0.01 to kappa_init * 100 (covers β∈[0,2] with E ratios)
    n_kgrid = 200
    log_k_min = log(max(kappa_init * 0.01, 0.1))
    log_k_max = log(min(kappa_init * 100.0, 1e6))
    log_k_grid = range(log_k_min, log_k_max, length=n_kgrid)
    # cdf_lookup[qi, ki] = CDF of vMF(mu_z, κ_ki) at cz_quantiles[qi]
    cdf_lookup = zeros(5, n_kgrid)
    for ki in 1:n_kgrid
        k = exp(log_k_grid[ki])
        ct, cd = _vmf_cdf_table(mu_z, k; n_pts=100)
        for qi in 1:5
            cdf_lookup[qi, ki] = _vmf_cdf_at(ct, cd, cz_quantiles[qi])
        end
    end

    # Interpolate CDF from precomputed grid
    function interp_cdf(qi, log_k)
        log_k <= log_k_grid[1] && return cdf_lookup[qi, 1]
        log_k >= log_k_grid[end] && return cdf_lookup[qi, end]
        # Linear interpolation
        t = (log_k - log_k_grid[1]) / (log_k_grid[end] - log_k_grid[1]) * (n_kgrid - 1) + 1
        i = clamp(floor(Int, t), 1, n_kgrid - 1)
        f = t - i
        cdf_lookup[qi, i] * (1 - f) + cdf_lookup[qi, i+1] * f
    end

    function loss_for_params(kappa0, beta)
        l = 0.0
        for qi in 1:5
            c = 0.0
            for j in eachindex(active)
                log_k = log(kappa0) + beta * log(E_mids[j] / E_ref)
                c += p_active[j] * interp_cdf(qi, log_k)
            end
            (isnan(c) || c <= 0 || c >= 1) && return 1e10
            l += (c - qp[qi])^2
        end
        l
    end

    function best_kappa_for_beta(beta)
        best_l = Inf; best_k = kappa_init
        for log_k in range(log(max(kappa_init * 0.3, 1.0)), log(kappa_init * 3.0), length=15)
            l = loss_for_params(exp(log_k), beta)
            if l < best_l; best_l = l; best_k = exp(log_k); end
        end
        best_l, best_k
    end

    # Binary search for β in [0, 2]
    lo = 0.0; hi = 2.0
    for _ in 1:6
        m1 = (2lo + hi) / 3; m2 = (lo + 2hi) / 3
        l1, _ = best_kappa_for_beta(m1)
        l2, _ = best_kappa_for_beta(m2)
        l1 < l2 ? (hi = m2) : (lo = m1)
    end
    best_beta = (lo + hi) / 2
    best_loss, best_kappa = best_kappa_for_beta(best_beta)

    # Check β=0 (factorized) — keep if better
    loss_0, kappa_0 = best_kappa_for_beta(0.0)
    if loss_0 <= best_loss
        return kappa_0, 0.0, E_ref
    end

    return best_kappa, best_beta, E_ref
end


function _build_R_from_params(MC_component, logE_grid, cosZ_grid, energy_params, vmf_params)
    # Build response matrix from precomputed energy + E-dependent vMF cosZ parameters
    n_bins = size(MC_component, 1)
    n_logE = length(logE_grid) - 1
    n_cosZ = length(cosZ_grid) - 1
    E_grid = 10 .^ logE_grid

    response_matrix = zeros(Float64, n_bins, n_logE, n_cosZ)

    for bin_idx in 1:n_bins
        counts = MC_component[bin_idx, :].Counts
        counts == 0 && continue

        # Energy: LogNormal mixture CDF (K=2)
        μs = (energy_params["mu1"][bin_idx], energy_params["mu2"][bin_idx])
        σs = (energy_params["sigma1"][bin_idx], energy_params["sigma2"][bin_idx])
        ws = (energy_params["w1"][bin_idx], energy_params["w2"][bin_idx])
        (σs[1] == 0 && σs[2] == 0) && continue
        c_e = [lognormal_mix_cdf(e, μs, σs, ws) for e in E_grid]
        p_e = diff(c_e)

        # Apply sigmoid low-energy efficiency if parameters are present
        if haskey(energy_params, "sigmoid_thresh")
            thresh = energy_params["sigmoid_thresh"][bin_idx]
            width = energy_params["sigmoid_width"][bin_idx]
            if thresh > -1.5  # only apply if sigmoid is active
                logE_mid = [(logE_grid[i] + logE_grid[i+1]) / 2 for i in 1:n_logE]
                sig = [1.0 / (1.0 + exp(-(x - thresh) / max(width, 1e-4))) for x in logE_mid]
                p_e = p_e .* sig
                s = sum(p_e)
                s > 0 && (p_e ./= s)
            end
        end

        # CosZ: E-dependent vMF — κ(E) = κ₀ × (E/E_ref)^β
        kappa0 = vmf_params["kappa"][bin_idx]
        kappa0 <= 0 && continue
        mu_z = vmf_params["mu_z"][bin_idx]
        beta = vmf_params["beta"][bin_idx]
        E_ref = vmf_params["E_ref"][bin_idx]

        if beta == 0
            # Factorized: single vMF for all energies
            ct, cd = _vmf_cdf_table(mu_z, kappa0)
            c_cosz = [_vmf_cdf_at(ct, cd, x) for x in cosZ_grid]
            p_cosz = diff(c_cosz)
            response_matrix[bin_idx, :, :] .= p_e * p_cosz'
        else
            # E-dependent: different κ per energy bin
            for i in 1:n_logE
                p_e[i] < 1e-15 && continue
                E_mid = 10.0^((logE_grid[i] + logE_grid[i+1]) / 2)
                k = kappa0 * (E_mid / E_ref)^beta
                k = clamp(k, 0.1, 1e6)
                ct, cd = _vmf_cdf_table(mu_z, k; n_pts=200)
                c_cosz = [_vmf_cdf_at(ct, cd, x) for x in cosZ_grid]
                p_cosz = diff(c_cosz)
                response_matrix[bin_idx, i, :] .= p_e[i] .* p_cosz
            end
        end
    end
    return response_matrix
end


# Divide each channel's response (n_bins, n_E, n_cz) by its nominal unoscillated rate spectrum on the grid,
# Φ × E² × σ/E as in calc_weights (ντ: as full νμ → ντ appearance, the convention of the NoOsc ντ MC;
# NC: ν and ν̄ of both flavours). Grid cells without rate (below threshold) get zero response.
function _deconvolve_R(R_3d, flux, σ0, E)
    s = (length(E), size(first(R_3d), 3))
    F = NamedTuple(k => reshape(getproperty(flux, k), s) .* E .* E for k in (:nue, :numu, :nuebar, :numubar))
    S0 = (nue = F.nue .* σ0.nue, numu = F.numu .* σ0.numu, nuebar = F.nuebar .* σ0.nuebar, numubar = F.numubar .* σ0.numubar,
          nutau = F.numu .* σ0.nutau .+ F.numubar .* σ0.nutaubar,
          nunc = (F.nue .+ F.numu) .* σ0.nc .+ (F.nuebar .+ F.numubar) .* σ0.nc_anti)
    NamedTuple(k => R_3d[k] .* reshape(ifelse.(S0[k] .> 0, 1 ./ max.(S0[k], floatmin(Float64)), 0.0), 1, s...) for k in keys(R_3d))
end

function contract_R(R_flat, weighted_flux)
    # R_flat is (n_bins, n_E*n_cz), weighted_flux is (n_E, n_cz)
    R_flat * vec(weighted_flux)
end

# With dual numbers (ForwardDiff) `R_flat * w` falls back to a generic matrix-vector product, half of Super-K's
# gradient time: lay out values and partials as the columns of a Float64 matrix and use one BLAS product instead
# (equal up to the summation order, ~1e-16 relative)
function contract_R(R_flat::Matrix{Float64}, weighted_flux::AbstractArray{ForwardDiff.Dual{T, Float64, K}}) where {T, K}
    w = vec(weighted_flux)
    D = Matrix{Float64}(undef, length(w), K + 1)
    @inbounds for (i, x) in enumerate(w)
        D[i, 1] = ForwardDiff.value(x)
        p = ForwardDiff.partials(x)
        for j in 1:K
            D[i, j + 1] = p[j]
        end
    end
    Y = R_flat * D
    [ForwardDiff.Dual{T}(Y[b, 1], ForwardDiff.Partials(ntuple(j -> Y[b, j + 1], Val(K)))) for b in axes(Y, 1)]
end

function make_gaussian_kernel_matrix(n, sigma_bins)
    # Precompute a banded Gaussian convolution matrix for 1D smoothing.
    # K[i,j] = normalized Gaussian weight from bin j contributing to bin i.
    # Truncate at 3σ for efficiency. Returns a dense Float64 matrix.
    K = zeros(n, n)
    hw = ceil(Int, 3 * sigma_bins)
    for i in 1:n
        s = 0.0
        for j in max(1, i-hw):min(n, i+hw)
            v = exp(-0.5 * ((i - j) / sigma_bins)^2)
            K[i, j] = v
            s += v
        end
        K[i, :] ./= s
    end
    return K
end

# Energy scale via reco bin overlap method
struct EnergyGroup
    indices::Vector{Int}
    logP_edges::Vector{Float64}
end

function build_energy_groups(bininfo, bin_mask)
    groups = EnergyGroup[]
    masked_indices = findall(bin_mask)
    sub_bininfo = bininfo[masked_indices, :]
    for key in unique(zip(sub_bininfo.Sample, sub_bininfo.CosZMin, sub_bininfo.CosZMax))
        local_mask = (sub_bininfo.Sample .== key[1]) .& (sub_bininfo.CosZMin .== key[2]) .& (sub_bininfo.CosZMax .== key[3])
        local_idxs = findall(local_mask)
        order = sortperm(sub_bininfo.logPMin[local_idxs])
        sorted_local = local_idxs[order]
        global_idxs = masked_indices[sorted_local]
        edges = vcat(sub_bininfo.logPMin[sorted_local], [sub_bininfo.logPMax[sorted_local[end]]])
        push!(groups, EnergyGroup(global_idxs, edges))
    end
    return groups
end

function apply_energy_scale(counts, energy_groups, delta)
    result = copy(counts)
    for group in energy_groups
        n = length(group.indices)
        edges = group.logP_edges
        for i in 1:n
            # Clamp edge bins to group boundaries for count conservation
            shifted_lo = (i == 1) ? edges[1] : edges[i] + delta
            shifted_hi = (i == n) ? edges[end] : edges[i+1] + delta
            acc = zero(eltype(counts))
            for j in 1:n
                overlap = max(zero(eltype(counts)), min(shifted_hi, edges[j+1]) - max(shifted_lo, edges[j]))
                nom_width = edges[j+1] - edges[j]
                acc += (overlap / nom_width) * counts[group.indices[j]]
            end
            result[group.indices[i]] = acc
        end
    end
    return result
end

function apply_all_energy_scales(counts, assets, params)
    # Absolute energy scale: shifts events between momentum bins
    delta_i_iii = log10(params.sk_i_iii_energy_scale)
    delta_iv_v = log10(params.sk_iv_v_energy_scale)
    result = apply_energy_scale(counts, assets.energy_groups_sk_i_iii, delta_i_iii)
    result = apply_energy_scale(result, assets.energy_groups_sk_iv_v, delta_iv_v)

    # Up/down energy scale: relative normalization of upgoing vs downgoing FC+PC events
    # (T. Wester, PhD thesis (2023), https://open.bu.edu/handle/2144/46427, Sec 5.2.3: "varies the normalization of upward-going and
    # downward-going FC and PC events")
    delta_ud_i_iii = params.sk_i_iii_updown_energy_scale - one(params.sk_i_iii_updown_energy_scale)
    delta_ud_iv_v = params.sk_iv_v_updown_energy_scale - one(params.sk_iv_v_updown_energy_scale)
    result = result .* (one(delta_ud_i_iii) .+ delta_ud_i_iii .* assets.masks.sk_i_iii_updown .+ delta_ud_iv_v .* assets.masks.sk_iv_v_updown)
    return result
end

# Energy-banded normalisations (in true neutrino energy; bathtub-shaped widths of the atmospheric flux
# uncertainty, which they absorb together with other energy-dependent rate systematics):
# low (< 1 GeV): 25% at 0.1 GeV, linear in log E to 7% at 1 GeV
band_norm_sigma_low(logE) = logE < zero(logE) ? max(0.07, 0.25 - 0.18 * (logE + 1)) : zero(logE)
# high (> 1 GeV): 7% from 1 to 10 GeV, linear in log E to 12% at 100 GeV and 20% at 1 TeV
band_norm_sigma_high(logE) = logE < zero(logE) ? zero(logE) : logE <= 1 ? oftype(logE, 0.07) : logE <= 2 ? 0.07 + 0.05 * (logE - 1) : 0.12 + 0.08 * (logE - 2)


function calc_weights(params, assets, physics)

    E = 10. .^midpoints(assets.loge_grid)
    logE = midpoints(assets.loge_grid)

    # density parameters of the Earth model applied to the nominal layers; the paths (geometry) are precomputed
    layers = physics.earth_layers.apply_density(assets.nominal_layers, params)
    paths = assets.paths

    p = physics.osc.osc_prob(E, paths, layers, params)
    p_anti = physics.osc.osc_prob(E, paths, layers, params; anti=true)

    flux = physics.atm_flux.sys_flux(assets.flux_nominal, params)

    # Interpolate between solar min (s=0) and solar max (s=1): (1-s)·Φ_min + s·Φ_max, with the configured nominal flux
    # taken as the solar-min flux and the HKKM Kamioka max/min ratio as the modulation
    s_sol = haskey(params, :sk_solar_activity) ? params.sk_solar_activity : zero(eltype(E))
    flux = (
        nue     = flux.nue     .* (1 .+ s_sol .* (assets.flux_solar_ratio.nue .- 1)),
        numu    = flux.numu    .* (1 .+ s_sol .* (assets.flux_solar_ratio.numu .- 1)),
        nuebar  = flux.nuebar  .* (1 .+ s_sol .* (assets.flux_solar_ratio.nuebar .- 1)),
        numubar = flux.numubar .* (1 .+ s_sol .* (assets.flux_solar_ratio.numubar .- 1)),
    )

    s = (size(p)[1], size(p)[2])

    # Energy-banded normalisations (pulls in units of the band widths; absent when only physics parameters are given)
    pull(k) = haskey(params, k) ? params[k] : zero(eltype(E))
    band_norm = 1 .+ pull(:sk_low_norm) .* band_norm_sigma_low.(logE) .+ pull(:sk_high_norm) .* band_norm_sigma_high.(logE)

    # σ/E: NEUT 5.4.0 on water times the cross-section model's weights
    xs = map((σ0, w) -> σ0 .* w(params), assets.xsec.σ0, assets.xsec.w)
    xsec_nue, xsec_numu, xsec_nutau = xs.nue, xs.numu, xs.nutau
    xsec_nuebar, xsec_numubar, xsec_nutaubar = xs.nuebar, xs.numubar, xs.nutaubar
    xsec_nc = xs.nc

    # HKKM flux is differential: Φ(E) in (m² s sr GeV)⁻¹.
    # xsec_* are σ/E (cross-section per nucleon per GeV, divided by E).
    # On our logE grid: event rate ∝ Φ(E) × σ(E) × dE = Φ(E) × (σ/E × E) × (E × dlogE × ln10)
    # = Φ(E) × σ/E × E² × dlogE × ln10
    # So we need E² after reshape: one E from the Jacobian, one E from σ/E → σ.
    flux_nue    = reshape(flux.nue,    s) .* E .* E
    flux_numu   = reshape(flux.numu,   s) .* E .* E
    flux_nuebar = reshape(flux.nuebar, s) .* E .* E
    flux_numubar= reshape(flux.numubar,s) .* E .* E

    nue_flux   = (flux_nue .* p[:, :, 1, 1] .+
                  flux_numu .* p[:, :, 2, 1]) .* xsec_nue .* band_norm
    numu_flux  = (flux_nue .* p[:, :, 1, 2] .+
                  flux_numu .* p[:, :, 2, 2]) .* xsec_numu .* band_norm
    nutau_flux = (flux_nue .* p[:, :, 1, 3] .+
                  flux_numu .* p[:, :, 2, 3]) .* xsec_nutau .* band_norm
    nuebar_flux  = (flux_nuebar .* p_anti[:, :, 1, 1] .+
                    flux_numubar .* p_anti[:, :, 2, 1]) .* xsec_nuebar .* band_norm
    numubar_flux = (flux_nuebar .* p_anti[:, :, 1, 2] .+
                    flux_numubar .* p_anti[:, :, 2, 2]) .* xsec_numubar .* band_norm
    nutaubar_flux = (flux_nuebar .* p_anti[:, :, 1, 3] .+
                     flux_numubar .* p_anti[:, :, 2, 3]) .* xsec_nutaubar .* band_norm

    nue     = contract_R(assets.R.nue,     nue_flux)
    numu    = contract_R(assets.R.numu,    numu_flux)
    nuebar  = contract_R(assets.R.nuebar,  nuebar_flux)
    numubar = contract_R(assets.R.numubar, numubar_flux)

    # nutau: SK MC lumps nutau + nutaubar CC into one channel. Both rates already carry their own
    # flux, oscillation probability and cross-section, so the lumped rate is their sum.
    nutau_combined = nutau_flux .+ nutaubar_flux
    nutau   = contract_R(assets.R.nutau,   nutau_combined)

    # NC: SK MC lumps all NC (nu + nubar, all flavors) into one channel; the lumped rate is the sum
    # of the nu and nubar rates (each with its own flux and cross-section).
    xsec_nc_anti = xs.nc_anti
    flux_nu_total = flux_nue .+ flux_numu
    flux_nubar_total = flux_nuebar .+ flux_numubar
    nc_nu_flux = flux_nu_total .* xsec_nc
    nc_nubar_flux = flux_nubar_total .* xsec_nc_anti
    nc_combined = nc_nu_flux .+ nc_nubar_flux
    nunc    = contract_R(assets.R.nunc,    nc_combined .* band_norm)

    return (; nue, numu, nutau, nuebar, numubar, nunc)
end

safe_div(a, b, ε=1e-10) = a / (b + ε)

# Cross-section model of the predictions: NEUT 5.4.0 (water), and the reweighting closures of the
# configured cross-section physics (`physics.xsec.weights`) relative to it
const XSEC_GENERATOR = :NEUT5_4_0
const XSEC_TARGET = :H2O
const XSEC_CHANNELS = (nue = (:nue, false, :CC), numu = (:numu, false, :CC), nutau = (:nutau, false, :CC),
                       nuebar = (:nue, true, :CC), numubar = (:numu, true, :CC), nutaubar = (:nutau, true, :CC),
                       nc = (:nue, false, :NC), nc_anti = (:nue, true, :NC))

function xsec_setup(physics, E)
    tabE = Newtrinos.xsec.load_table().E
    σ0 = map(XSEC_CHANNELS) do (flavour, anti, current)
        Newtrinos.xsec.at_energies(tabE, sum(Newtrinos.xsec.generator_sigma(XSEC_GENERATOR, XSEC_TARGET, flavour, anti, current)), E)
    end
    w = map(XSEC_CHANNELS) do (flavour, anti, current)
        physics.xsec.weights(E; flavour, anti, current, target = XSEC_TARGET, generator = XSEC_GENERATOR)
    end
    (; σ0, w)
end

function get_assets(physics; datadir = @__DIR__, analysis_mask = :default)
    @info "Loading Super-K Data"

    bininfo = CSV.read(joinpath(datadir, "bins/sk_2023_BinInfo.txt"), DataFrame; delim=' ', ignorerepeated=true, comment="#", header=false);
    rename!(bininfo, [:Sample, :logPMin, :logPMax, :CosZMin, :CosZMax]);
    # Data release v1 had three bins with a wrong upper CosZ edge (sk1-5_upmu_thru_*, and
    # sk4-5_fc_subgev_1ring_numubarlike at LogP 3.0-3.2), which had to be patched here; v2 fixes them.
    @assert all(bininfo.CosZMin .< bininfo.CosZMax) "Super-K BinInfo has bins with CosZMin >= CosZMax; data release v2 (DOI 10.5281/zenodo.23934639) required"

    masks = (
        fc = occursin.("_fc_", bininfo.Sample),
        pc = occursin.("_pc_", bininfo.Sample),
        upmu = occursin.("_upmu_", bininfo.Sample),
        pc_stop = occursin.("_pc_stop", bininfo.Sample),
        pc_thru = occursin.("_pc_thru", bininfo.Sample),
        # Directional PC stop/thru masks (top/barrel/bottom exit)
        # cosZ midpoint: bottom < -0.22, barrel in [-0.22, 0.22], top > 0.22
        pc_stop_bottom = occursin.("_pc_stop", bininfo.Sample) .& ((bininfo.CosZMin .+ bininfo.CosZMax) ./ 2 .< -0.22),
        pc_thru_bottom = occursin.("_pc_thru", bininfo.Sample) .& ((bininfo.CosZMin .+ bininfo.CosZMax) ./ 2 .< -0.22),
        pc_stop_barrel = occursin.("_pc_stop", bininfo.Sample) .& ((bininfo.CosZMin .+ bininfo.CosZMax) ./ 2 .>= -0.22) .& ((bininfo.CosZMin .+ bininfo.CosZMax) ./ 2 .<= 0.22),
        pc_thru_barrel = occursin.("_pc_thru", bininfo.Sample) .& ((bininfo.CosZMin .+ bininfo.CosZMax) ./ 2 .>= -0.22) .& ((bininfo.CosZMin .+ bininfo.CosZMax) ./ 2 .<= 0.22),
        pc_stop_top = occursin.("_pc_stop", bininfo.Sample) .& ((bininfo.CosZMin .+ bininfo.CosZMax) ./ 2 .> 0.22),
        pc_thru_top = occursin.("_pc_thru", bininfo.Sample) .& ((bininfo.CosZMin .+ bininfo.CosZMax) ./ 2 .> 0.22),
        umpmu_stop = occursin.("_upmu_stop", bininfo.Sample),
        upmu_thru = occursin.("_upmu_thru", bininfo.Sample),
        upmu_shower = occursin.(r"_upmu_.*_showering",  bininfo.Sample),
        upmu_nonshower = occursin.(r"_upmu_.*_nonshowering", bininfo.Sample),
        mu_indices = occursin.(r"(mulike|numubarlike)", bininfo.Sample),   # mu-like samples of all phases ("mulike" also matches "numulike")
        sk_i_iii_elike_0decay_e = occursin.(r"sk1-3_.*elike_0decaye", bininfo.Sample),
        sk_i_iii_elike_1decay_e = occursin.(r"sk1-3_.*elike_1decaye", bininfo.Sample),
        sk_i_iii_mulike_0decay_e = occursin.(r"sk1-3_.*mulike_0decaye", bininfo.Sample),
        sk_i_iii_mulike_1decay_e = occursin.(r"sk1-3_.*mulike_1decaye", bininfo.Sample),
        sk_i_iii_mulike_2decay_e = occursin.(r"sk1-3_.*mulike_2decaye", bininfo.Sample),
        sk_iv_v_0decay_e = occursin.(r"sk4-5_fc_.*_nuebarlike",  bininfo.Sample),
        sk_iv_v_1decay_e = occursin.(r"sk4-5_fc_.*_nuelike",  bininfo.Sample),
        sk_iv_v_subgev_0neutron = occursin.(r"sk4-5_fc_subgev.*(_0neutron|numulike)", bininfo.Sample),
        sk_iv_v_subgev_1neutron = occursin.(r"sk4-5_fc_subgev.*(_1neutron|numubarlike)", bininfo.Sample),
        sk_iv_v_multigev_0neutron = occursin.(r"sk4-5_fc_multigev.*(_0neutron|numulike)", bininfo.Sample),
        sk_iv_v_multigev_1neutron = occursin.(r"sk4-5_fc_multigev.*(_1neutron|numubarlike)", bininfo.Sample),
        sk_i_v_multigev_multiring_nue = occursin.("sk1-5_fc_multigev_multiring_nuelike", bininfo.Sample),
        sk_i_v_multigev_multiring_nuebar = occursin.("sk1-5_fc_multigev_multiring_nuebarlike", bininfo.Sample),
        sk_i_v_multigev_multiring_mu = occursin.("sk1-5_fc_multigev_multiring_mulike", bininfo.Sample),
        sk_i_v_multigev_multiring_other = occursin.("sk1-5_fc_multigev_multiring_other", bininfo.Sample),
        # PID migration masks
        sk_i_iii_subgev_elike = occursin.(r"sk1-3_fc_subgev_1ring_elike", bininfo.Sample),
        sk_i_iii_subgev_mulike = occursin.(r"sk1-3_fc_subgev_1ring_mulike", bininfo.Sample),
        sk_iv_v_subgev_elike = occursin.(r"sk4-5_fc_subgev_1ring_nue", bininfo.Sample),
        sk_iv_v_subgev_mulike = occursin.(r"sk4-5_fc_subgev_1ring_numu", bininfo.Sample),
        sk_i_iii_multigev_1ring_elike = occursin.(r"sk1-3_fc_multigev_1ring_(elike|nue)", bininfo.Sample),
        sk_i_iii_multigev_1ring_mulike = occursin.(r"sk1-3_fc_multigev_1ring_(mulike|numu)", bininfo.Sample),
        sk_iv_v_multigev_1ring_elike = occursin.(r"sk4-5_fc_multigev_1ring_nue", bininfo.Sample),
        sk_iv_v_multigev_1ring_mulike = occursin.(r"sk4-5_fc_multigev_1ring_numu", bininfo.Sample),
        # Ring counting masks
        sk_1ring = occursin.(r"_1ring_", bininfo.Sample),
        sk_multiring = occursin.(r"_(2ring|multiring)_", bininfo.Sample),
        # E-like mask (for nue contamination and NC pi0)
        sk_elike = occursin.(r"(elike|nuebarlike)", bininfo.Sample) .| occursin.(r"_nuelike", bininfo.Sample),
        # SK phase masks (for split energy scale)
        sk_i_iii_bins = occursin.(r"^sk1-3_", bininfo.Sample),
        sk_iv_v_bins = .!occursin.(r"^sk1-3_", bininfo.Sample),
        # Multi-GeV FC mask (for relative normalization)
        fc_multigev = occursin.(r"_fc_multigev_", bininfo.Sample),
        # PC + Up-mu mask (for relative normalization)
        pc_upmu = occursin.("_pc_", bininfo.Sample) .| occursin.("_upmu_", bininfo.Sample),
        # FC multi-GeV mu-like single-ring (for FC/PC separation)
        fc_multigev_mulike = occursin.(r"_fc_multigev_1ring_(mulike|numulike|numubarlike)", bininfo.Sample),
        # pi0 samples
        sk_1ring_pi0 = occursin.("_1ring_ncpi0", bininfo.Sample),
        sk_2ring_pi0 = occursin.("_2ring_ncpi0", bininfo.Sample),
        # Ring separation sub-GeV vs multi-GeV
        # Sub-GeV ring counting is disabled: the 2023 release has no sub-GeV multi-ring sample (the
        # only sub-GeV 2-ring sample is sk1-5_fc_2ring_ncpi0, ~5 bins, too small to be the migration
        # partner of the sub-GeV 1-ring samples), so sk_subgev_ring_counting had no effect.
        # sk_subgev_1ring = occursin.(r"_fc_subgev_1ring_", bininfo.Sample),
        # sk_subgev_multiring = occursin.(r"_fc_subgev.*(2ring|multiring)", bininfo.Sample),
        sk_multigev_1ring = occursin.(r"_fc_multigev_1ring_", bininfo.Sample),
        sk_multigev_multiring = occursin.(r"_fc_multigev.*(2ring|multiring)", bininfo.Sample),
    )

    data = CSV.read(joinpath(datadir, "bins/sk_2023_Data.txt"), DataFrame; delim=' ', ignorerepeated=true, comment="#", header=false)
    observed_all = round.(data.Column1);

    # Bins used in the likelihood. :default (default) drops 50 bins (1:20, 571:590, 621:630: the lowest-momentum
    # rows, logP 2.0-2.6, of SK-I-III e-like 0-decay-e and SK-IV-V ν̄e-like 0n/1n); :none uses all 930 bins; a Bool
    # vector of length 930 is used as given. With data release v2 and the deconvolved response the fit describes
    # these bins (0.74 deviance/bin), but they carry ~40% of the expected δCP sensitivity (δCP moves νe and ν̄e there
    # by several % in opposite directions, nearly flat in zenith) without SK's low-energy systematics: with :none the
    # profiled Δχ²(δCP) reaches ~9 (−2Δ log posterior; SK θ13-constrained NO: 5.6), with :default ~6.
    analysis_mask = if analysis_mask === :default
        mask = trues(930)
        mask[1:20] .= false
        mask[571:590] .= false
        mask[621:630] .= false
        mask
    elseif analysis_mask === :none
        trues(930)
    else
        @assert analysis_mask isa AbstractVector{Bool} && length(analysis_mask) == 930 "analysis_mask: :default, :none or a Bool vector of length 930"
        BitVector(analysis_mask)
    end

    observed = observed_all[analysis_mask];

    MC = (nue=read_sk_file(joinpath(datadir, "bins/normal/sk_2023_MCNueNO.txt")),
        numu=read_sk_file(joinpath(datadir, "bins/normal/sk_2023_MCNumuNO.txt")),
        nutau=read_sk_file(joinpath(datadir, "bins/normal/sk_2023_MCNutauNO.txt")),
        nuebar=read_sk_file(joinpath(datadir, "bins/normal/sk_2023_MCNueBarNO.txt")),
        numubar=read_sk_file(joinpath(datadir, "bins/normal/sk_2023_MCNumuBarNO.txt")),
        nunc=read_sk_file(joinpath(datadir, "bins/normal/sk_2023_MCNCNO.txt")))

        
    loge_grid = LinRange(-1,3,201)
    cz_grid = LinRange(-1.0,1.0,101)

    nominal_layers = physics.earth_layers.compute_layers()
    cz_midpoints = midpoints(cz_grid)
    paths = physics.earth_layers.compute_paths(cz_midpoints, nominal_layers)
    E_mid = 10. .^midpoints(loge_grid)
    flux_nominal = physics.atm_flux.nominal_flux(E_mid, cz_midpoints)

    # Solar max/min flux ratio for the solar activity interpolation, from the HKKM Kamioka tables (with mountain) and
    # independent of the configured nominal flux, so that only the solar modulation enters (not the difference between
    # flux models when SK is configured with another nominal flux)
    hkkm_kamioka(fname) = Newtrinos.atm_flux.configure(Newtrinos.atm_flux.AtmFluxConfig(
        nominal_model=Newtrinos.atm_flux.HKKM(fname))).nominal_flux(E_mid, cz_midpoints)
    flux_solmin = hkkm_kamioka("kam-ally-20-01-mtn-solmin.d")
    flux_solmax = hkkm_kamioka("kam-ally-20-01-mtn-solmax.d")
    flux_solar_ratio = NamedTuple(f => Float64.(getproperty(flux_solmax, f) ./ getproperty(flux_solmin, f)) for f in (:nue, :numu, :nuebar, :numubar))

    flatten_R(R3d) = NamedTuple(key => reshape(R3d[key], size(R3d[key], 1), :) for key in keys(R3d))

    # Load precomputed response parameters (from generate_response_params.jl)
    vmf_data = load(joinpath(datadir, "vmf_cosz_params.jld2"))
    vmf_params = vmf_data["vmf_params"]

    e_params = load(joinpath(datadir, "energy_response_params.jld2"))
    energy_params = e_params["mix_logE"]

    # Build response matrices from precomputed energy + E-dependent vMF cosZ parameters
    R_3d = NamedTuple(key => _build_R_from_params(
        MC[key], loge_grid, cz_grid,
        energy_params[key], vmf_params[key]) for key in keys(MC))

    xsec = xsec_setup(physics, E_mid)

    # Reference of the MC: SK's best fit with the module's default physics (standard 3ν, nominal HKKM flux, NEUT
    # cross sections), independent of the configured physics (BSM, shared flux or cross-section models). The released
    # NO/IO MC uses the θ13-constrained best fits (data release v2 README): Δm²₃₂ = 2.4e-3 eV², sin²θ₂₃ = 0.45,
    # δCP = 4.5379, sin²θ₁₃ = 0.022 (chi2/sk_2023_q13-constrained_no.txt). The response matrices describe the
    # unoscillated MC, so they are deconvolved with the unoscillated spectrum of this reference.
    ref = default_physics()
    ref_flux = ref.atm_flux.nominal_flux(E_mid, cz_midpoints)
    ref_xsec = xsec_setup(ref, E_mid)

    # The fitted energy/cosZ pdfs are the *event* distributions of each bin (they already contain flux × σ);
    # calc_weights contracts R with flux × σ × P. Dividing by the nominal unoscillated rate spectrum makes the
    # nominal contraction return the event distribution itself instead of counting the spectrum twice.
    R = flatten_R(_deconvolve_R(R_3d, ref_flux, ref_xsec.σ0, E_mid))

    params_nominal = Newtrinos.get_params(ref)
    @reset params_nominal.Δm²₃₁ = 2.4e-3 + params_nominal.Δm²₂₁
    @reset params_nominal.θ₂₃ = asin(sqrt(0.45))
    @reset params_nominal.θ₁₃ = asin(sqrt(0.022))
    @reset params_nominal.δCP = 4.5379
    params_nominal = merge(params_nominal, (; sk_solar_activity = 0.44))  # solar-max fraction of the released MC: live-time average over SK phases (Wester thesis, Table 4.1)
    ref_layers = ref.earth_layers.compute_layers()
    ref_assets = (; R, flux_nominal = ref_flux, flux_solar_ratio, nominal_layers = ref_layers,
                  paths = ref.earth_layers.compute_paths(cz_midpoints, ref_layers), loge_grid, cz_grid, cz_midpoints, xsec = ref_xsec)
    nominal_weights = calc_weights(params_nominal, ref_assets, ref)

    # Build energy groups for reco bin overlap energy scale method
    sk_i_iii_mask = masks.sk_i_iii_bins
    sk_iv_v_mask = masks.sk_iv_v_bins

    energy_groups_sk_i_iii = build_energy_groups(bininfo, sk_i_iii_mask)
    energy_groups_sk_iv_v = build_energy_groups(bininfo, sk_iv_v_mask)

    # Up/down normalization masks for FC+PC bins:
    # +1 for upgoing (CosZMax ≤ 0), -1 for downgoing (CosZMin ≥ 0), 0 otherwise
    fc_pc_mask = masks.fc .| masks.pc
    upgoing = bininfo.CosZMax .<= 0
    downgoing = bininfo.CosZMin .>= 0

    sk_i_iii_updown = Float64.(sk_i_iii_mask .& fc_pc_mask .& upgoing) .- Float64.(sk_i_iii_mask .& fc_pc_mask .& downgoing)
    sk_iv_v_updown = Float64.(sk_iv_v_mask .& fc_pc_mask .& upgoing) .- Float64.(sk_iv_v_mask .& fc_pc_mask .& downgoing)

    masks = (; masks..., sk_i_iii_updown, sk_iv_v_updown)


    return (; MC, R, flux_nominal, flux_solar_ratio, nominal_layers, paths, loge_grid, cz_grid, cz_midpoints, xsec, nominal_weights, observed, bininfo, masks,
              energy_groups_sk_i_iii, energy_groups_sk_iv_v, analysis_mask)

end



    
function get_params()
    params = (
        sk_i_iii_energy_scale = 1.0,
        sk_iv_v_energy_scale = 1.0,
        sk_i_iii_updown_energy_scale = 1.0,
        sk_iv_v_updown_energy_scale = 1.0,
        sk_overall_norm = 1.0,
        sk_fc_norm = 1.0,
        sk_pc_norm = 1.0,
        sk_upmu_norm = 1.0,
        sk_fiducial_norm = 1.0,
        sk_nc_mu_norm = 1.0,
        sk_pc_stop_thru_top = 1.0,
        sk_pc_stop_thru_barrel = 1.0,
        sk_pc_stop_thru_bottom = 1.0,
        sk_upmu_stopping_vs_througoing = 1.0,
        sk_upmu_nonshower_vs_shower = 1.0,
        sk_i_iii_decay_e_tag_eff = 1.0,
        sk_iv_v_decay_e_tag_eff = 1.0,
        sk_iv_v_subgev_neutron_tag_eff = 1.0,
        sk_iv_v_multigev_neutron_tag_eff = 1.0,
        sk_i_v_bdt_1 = 1.0,
        sk_i_v_bdt_2 = 1.0,
        sk_i_v_bdt_3 = 1.0,
        sk_i_iii_subgev_pid = 1.0,
        sk_iv_v_subgev_pid = 1.0,
        sk_i_iii_multigev_pid = 1.0,
        sk_iv_v_multigev_pid = 1.0,
        sk_ring_counting = 1.0,
        sk_nue_contamination = 1.0,
        sk_ncpi0_norm = 1.0,
        # Relative normalizations (flux model differences at high energy)
        sk_fc_multigev_rel_norm = 1.0,
        sk_pc_upmu_rel_norm = 1.0,
        # FC/PC separation
        sk_fc_pc_separation = 1.0,
        # pi0 selection
        sk_pi0_norm = 1.0,
        # Split ring counting: sub-GeV and multi-GeV
        # sk_subgev_ring_counting = 1.0,   # disabled: no sub-GeV multi-ring sample (see masks in get_assets)
        sk_multigev_ring_counting = 1.0,
        # Energy-banded normalisations (< 1 GeV, > 1 GeV)
        sk_low_norm = 0.0,
        sk_high_norm = 0.0,
        sk_solar_activity = 0.44,  # solar-max fraction of the released MC: live-time average over SK phases (Wester thesis, Table 4.1)
        )
end

function get_priors()
    priors = (
        # Energy scales from Table 5.6 of T. Wester, PhD thesis, Boston U. (2023), https://open.bu.edu/handle/2144/46427
        # (conventional FV), exposure-weighted by livetime
        # SK I: 3.3% (~1489d), SK II: 2.0% (~799d), SK III: 2.4% (~518d) → exposure-weighted ~2.8%, use SK I-dominated 3.3%
        # SK IV: 2.1% (~3244d), SK V: 1.8% (~2970d) → exposure-weighted ~2.0%
        sk_i_iii_energy_scale = Truncated(Normal(1.0, 0.033), 0.5, 1.5),
        sk_iv_v_energy_scale = Truncated(Normal(1.0, 0.021), 0.5, 1.5),
        # Up/down energy scale from Table 5.6, split by phase group
        # SK I: 1.3%, SK II: 0.6%, SK III: 0.7% → exposure-weighted ~1.0%
        # SK IV: 0.5%, SK V: 0.7% → exposure-weighted ~0.6%
        sk_i_iii_updown_energy_scale = Truncated(Normal(1.0, 0.01), 0.5, 1.5),
        sk_iv_v_updown_energy_scale = Truncated(Normal(1.0, 0.006), 0.5, 1.5),
        sk_overall_norm = Normal(1.0, 0.2),
        sk_fc_norm = Normal(1.0, 0.015),
        sk_pc_norm = Normal(1.0, 0.03),
        sk_upmu_norm = Normal(1.0, 0.01),
        sk_fiducial_norm = Normal(1.0, 0.02),
        sk_nc_mu_norm = Normal(1.0, 0.1),
        sk_pc_stop_thru_top = Normal(1.0, 0.2),
        sk_pc_stop_thru_barrel = Normal(1.0, 0.2),
        sk_pc_stop_thru_bottom = Normal(1.0, 0.2),
        sk_upmu_stopping_vs_througoing = Normal(1.0, 0.01),
        sk_upmu_nonshower_vs_shower = Normal(1.0, 0.04),
        sk_i_iii_decay_e_tag_eff = Normal(1.0, 0.015),
        sk_iv_v_decay_e_tag_eff = Normal(1.0, 0.008),
        sk_iv_v_subgev_neutron_tag_eff = Normal(1.0, 0.12),
        sk_iv_v_multigev_neutron_tag_eff = Normal(1.0, 0.12),
        sk_i_v_bdt_1 = Normal(1, 0.05),
        sk_i_v_bdt_2 = Normal(1, 0.05),
        sk_i_v_bdt_3 = Normal(1, 0.05),
        # PID: thesis shows <1% for most phases, up to ~2-3% for some
        # Sub-GeV PID is better constrained than multi-GeV
        sk_i_iii_subgev_pid = Normal(1, 0.03),
        sk_iv_v_subgev_pid = Normal(1, 0.02),
        sk_i_iii_multigev_pid = Normal(1, 0.03),
        sk_iv_v_multigev_pid = Normal(1, 0.03),
        # Ring counting: split into sub-GeV (better constrained) and multi-GeV
        sk_ring_counting = Normal(1, 0.05),
        sk_nue_contamination = Normal(1, 0.05),
        sk_ncpi0_norm = Normal(1, 0.1),
        # Relative normalizations (Section 5.2.1): 5% for multi-GeV FC and PC+upmu
        sk_fc_multigev_rel_norm = Normal(1, 0.05),
        sk_pc_upmu_rel_norm = Normal(1, 0.05),
        # FC/PC separation: ~1% migration
        sk_fc_pc_separation = Normal(1, 0.01),
        # pi0 selection uncertainty
        sk_pi0_norm = Normal(1, 0.1),
        # Split ring counting
        # sk_subgev_ring_counting = Normal(1, 0.03),   # disabled: no sub-GeV multi-ring sample
        sk_multigev_ring_counting = Normal(1, 0.05),
        # Energy-banded normalisations (pulls; widths in band_norm_sigma_*): mostly the atmospheric flux
        # uncertainty, 25% at 0.1 GeV to 7% at 1 GeV, 7% from 1 to 10 GeV, rising to 20% at 1 TeV
        sk_low_norm = Truncated(Normal(0, 1), -3, 3),
        sk_high_norm = Truncated(Normal(0, 1), -3, 3),
        # Solar activity: 0 = solar min, 1 = solar max
        sk_solar_activity = Uniform(0, 1),
        )
end


function reweight(params, physics, assets)
    weights = calc_weights(params, assets, physics)
    return map((mc, w, nw) -> mc.Counts .* safe_div.(w, nw), assets.MC, weights, assets.nominal_weights)
end

function get_factor(mask, factor)
    mask * factor .+ .!mask 
end

function get_double_factor(total, mask1, mask2, factor1)
    total1 = sum(total[mask1])
    total2 = sum(total[mask2])
    new_total1 = factor1 * total1
    new_total2 = total2 + total1 - new_total1
    factor2 = new_total2 / total2

    factor = (mask1 * factor1 .+ .!mask1) .* (mask2 * factor2 .+ .!mask2)

    return factor
end

"""
    get_gaussian_double_factor(total, channel, mask1, mask2, param) → Vector

Gaussian discriminant model for binary classifier migration systematics.

Models each flavor channel's discriminant distribution as a Gaussian with shared
width σ=1 and flavor-dependent mean μ_f, inferred from the nominal event fraction
on each side of the classification threshold. A systematic parameter shift moves
the threshold, changing fractions non-linearly via the Gaussian CDF.

This is more physical than the linear `get_double_factor`: a flavor that dominates
one side (e.g., nue in e-like bins, 95% on correct side) is barely affected by a
small threshold shift, while a contamination flavor near the threshold (e.g., numu
in e-like, 20%) is affected much more.

**Derivation**:
- For each channel, the nominal fraction frac1 = n1/(n1+n2) determines the Gaussian
  mean: μ = -Φ⁻¹(frac1), where Φ is the standard normal CDF.
- The threshold shift δ is derived from the total (all-flavor) counts so that the
  total-count behavior matches the linear model: Φ(δ - μ_total) = param × frac1_total.
- The same δ is applied to each channel's Gaussian: new_frac1 = Φ(δ - μ_channel).
- Per-side factors: factor1 = new_frac1/frac1, factor2 = (1-new_frac1)/(1-frac1).

At param=1.0, δ=0 and all factors are exactly 1.0. For small deviations, the model
reproduces the linear behavior for total counts but gives physically motivated
non-linear per-channel responses.
"""
function get_gaussian_double_factor(total, channel, mask1, mask2, param)
    # Threshold shift δ from total counts (backward compatible with linear model)
    total1 = sum(total[mask1])
    total2 = sum(total[mask2])
    total_sum = total1 + total2
    (total_sum < 1e-10) && return ones(eltype(param), length(channel))

    frac1_total = total1 / total_sum
    μ_total = -quantile(Normal(), clamp(frac1_total, 1e-6, 1 - 1e-6))
    new_frac1_total = clamp(param * frac1_total, 1e-6, 1 - 1e-6)
    δ = quantile(Normal(), new_frac1_total) + μ_total

    # Apply same δ to this channel's Gaussian
    ch1 = sum(channel[mask1])
    ch2 = sum(channel[mask2])
    ch_sum = ch1 + ch2
    (ch_sum < 1e-10) && return ones(eltype(param), length(channel))

    frac1_ch = ch1 / ch_sum
    # Channel entirely on one side — no migration possible
    (frac1_ch < 1e-10 || frac1_ch > 1 - 1e-10) && return ones(eltype(param), length(channel))
    μ_ch = -quantile(Normal(), clamp(frac1_ch, 1e-6, 1 - 1e-6))
    new_frac1_ch = cdf(Normal(), δ - μ_ch)

    f1 = frac1_ch > 1e-10 ? new_frac1_ch / frac1_ch : one(param)
    f2 = (1 - frac1_ch) > 1e-10 ? (1 - new_frac1_ch) / (1 - frac1_ch) : one(param)

    return (mask1 * f1 .+ .!mask1) .* (mask2 * f2 .+ .!mask2)
end

function get_norm_factors(params, assets, total)
    # Overall normalization factors — computed from total counts, applied to all channels
    return (
        (get_factor(assets.masks.fc, params.sk_fc_norm * params.sk_fiducial_norm) .- 1) .+
        (get_factor(assets.masks.pc, params.sk_pc_norm * params.sk_fiducial_norm) .- 1) .+
        (get_factor(assets.masks.upmu, params.sk_upmu_norm) .- 1) .+
        (get_double_factor(total, assets.masks.pc_stop_top, assets.masks.pc_thru_top, params.sk_pc_stop_thru_top) .- 1) .+
        (get_double_factor(total, assets.masks.pc_stop_barrel, assets.masks.pc_thru_barrel, params.sk_pc_stop_thru_barrel) .- 1) .+
        (get_double_factor(total, assets.masks.pc_stop_bottom, assets.masks.pc_thru_bottom, params.sk_pc_stop_thru_bottom) .- 1) .+
        (get_double_factor(total, assets.masks.umpmu_stop, assets.masks.upmu_thru, params.sk_upmu_stopping_vs_througoing) .- 1) .+
        (get_double_factor(total, assets.masks.upmu_nonshower, assets.masks.upmu_shower, params.sk_upmu_nonshower_vs_shower) .- 1) .+
        # Relative normalizations for high-energy samples
        (get_factor(assets.masks.fc_multigev, params.sk_fc_multigev_rel_norm) .- 1) .+
        (get_factor(assets.masks.pc_upmu, params.sk_pc_upmu_rel_norm) .- 1)
    )
end

function get_migration_factors(params, assets, channel, total)
    # Migration/classification factors using Gaussian discriminant model.
    # The threshold shift δ is derived from total counts (backward compatible),
    # then applied per-channel with flavor-specific Gaussian means.
    G = (m1, m2, p) -> get_gaussian_double_factor(total, channel, m1, m2, p)
    return (
        # Decay-e tagging
        (G(assets.masks.sk_i_iii_elike_1decay_e, assets.masks.sk_i_iii_elike_0decay_e, params.sk_i_iii_decay_e_tag_eff) .- 1) .+
        (G(assets.masks.sk_i_iii_mulike_1decay_e, assets.masks.sk_i_iii_mulike_0decay_e, params.sk_i_iii_decay_e_tag_eff) .- 1) .+
        (G(assets.masks.sk_i_iii_mulike_2decay_e, assets.masks.sk_i_iii_mulike_1decay_e, params.sk_i_iii_decay_e_tag_eff) .- 1) .+
        (G(assets.masks.sk_iv_v_1decay_e, assets.masks.sk_iv_v_0decay_e, params.sk_iv_v_decay_e_tag_eff) .- 1) .+
        # Neutron tagging
        (G(assets.masks.sk_iv_v_subgev_0neutron, assets.masks.sk_iv_v_subgev_1neutron, params.sk_iv_v_subgev_neutron_tag_eff) .- 1) .+
        (G(assets.masks.sk_iv_v_multigev_0neutron, assets.masks.sk_iv_v_multigev_1neutron, params.sk_iv_v_multigev_neutron_tag_eff) .- 1) .+
        # BDT multi-ring classification
        (G(assets.masks.sk_i_v_multigev_multiring_nuebar, assets.masks.sk_i_v_multigev_multiring_nue, params.sk_i_v_bdt_1) .- 1) .+
        (G(assets.masks.sk_i_v_multigev_multiring_nue, assets.masks.sk_i_v_multigev_multiring_mu, params.sk_i_v_bdt_2) .- 1) .+
        (G(assets.masks.sk_i_v_multigev_multiring_mu, assets.masks.sk_i_v_multigev_multiring_other, params.sk_i_v_bdt_3) .- 1) .+
        # PID migration: e-like ↔ mu-like
        (G(assets.masks.sk_i_iii_subgev_elike, assets.masks.sk_i_iii_subgev_mulike, params.sk_i_iii_subgev_pid) .- 1) .+
        (G(assets.masks.sk_iv_v_subgev_elike, assets.masks.sk_iv_v_subgev_mulike, params.sk_iv_v_subgev_pid) .- 1) .+
        (G(assets.masks.sk_i_iii_multigev_1ring_elike, assets.masks.sk_i_iii_multigev_1ring_mulike, params.sk_i_iii_multigev_pid) .- 1) .+
        (G(assets.masks.sk_iv_v_multigev_1ring_elike, assets.masks.sk_iv_v_multigev_1ring_mulike, params.sk_iv_v_multigev_pid) .- 1) .+
        # Ring counting migration: overall + split by energy
        (G(assets.masks.sk_1ring, assets.masks.sk_multiring, params.sk_ring_counting) .- 1) .+
        # (G(assets.masks.sk_subgev_1ring, assets.masks.sk_subgev_multiring, params.sk_subgev_ring_counting) .- 1) .+   # disabled, see get_assets
        (G(assets.masks.sk_multigev_1ring, assets.masks.sk_multigev_multiring, params.sk_multigev_ring_counting) .- 1) .+
        # FC/PC separation: FC multi-GeV mu-like ↔ PC
        (G(assets.masks.fc_multigev_mulike, assets.masks.pc, params.sk_fc_pc_separation) .- 1) .+
        # pi0 selection
        (G(assets.masks.sk_1ring_pi0, assets.masks.sk_2ring_pi0, params.sk_pi0_norm) .- 1)
    )
end

function get_expected(params, physics, assets)
    expected = reweight(params, physics, assets)

    # Overall MC normalization
    expected = map(e -> e .* params.sk_overall_norm, expected)

    total = reduce(+, values(expected))

    # Normalization factors (from total counts, same for all channels)
    norm = get_norm_factors(params, assets, total)

    # Migration factors (per-channel Gaussian discriminant model)
    nue_mig = get_migration_factors(params, assets, expected.nue, total)
    numu_mig = get_migration_factors(params, assets, expected.numu, total)
    nutau_mig = get_migration_factors(params, assets, expected.nutau, total)
    nuebar_mig = get_migration_factors(params, assets, expected.nuebar, total)
    numubar_mig = get_migration_factors(params, assets, expected.numubar, total)
    nunc_mig = get_migration_factors(params, assets, expected.nunc, total)

    # Per-sample scale: norm + migration + sample-specific deviations
    nue = apply_all_energy_scales(expected.nue .* (1 .+ norm .+ nue_mig), assets, params)
    numu = apply_all_energy_scales(expected.numu .* (1 .+ norm .+ numu_mig .+ (get_factor(assets.masks.sk_elike, params.sk_nue_contamination) .- 1)), assets, params)
    nutau = apply_all_energy_scales(expected.nutau .* (1 .+ norm .+ nutau_mig), assets, params)
    nuebar = apply_all_energy_scales(expected.nuebar .* (1 .+ norm .+ nuebar_mig), assets, params)
    numubar = apply_all_energy_scales(expected.numubar .* (1 .+ norm .+ numubar_mig .+ (get_factor(assets.masks.sk_elike, params.sk_nue_contamination) .- 1)), assets, params)
    nunc = apply_all_energy_scales(expected.nunc .* (1 .+ norm .+ nunc_mig .+ (get_factor(assets.masks.mu_indices, params.sk_nc_mu_norm) .- 1) .+ (get_factor(assets.masks.sk_elike, params.sk_ncpi0_norm) .- 1)), assets, params)

    return (; nue, numu, nutau, nuebar, numubar, nunc)
end

function get_forward_model(physics, assets)
    function fwd_model(params)
        expected = get_expected(params, physics, assets)
        total = reduce(+, values(expected))
        total = total[assets.analysis_mask]
        # max(1e-3, NaN) = NaN in IEEE 754, so guard NaN explicitly
        clamped = ifelse.(isnan.(total), 1e-3, max.(1e-3, total))
        distprod(Poisson.(clamped))
    end
end


function get_plot(physics, assets)

    function format_plot_title(raw::String)
        # Replace underscores with spaces
        title = replace(raw, "_" => " ")

        # Replace known abbreviations with readable forms
        replacements = Dict(
            "fc" => "FC",
            "pc" => "PC",
            "subgev" => "Sub-GeV",
            "multigev" => "Multi-GeV",
            "1ring" => "1-Ring",
            "decaye" => "Decay-e",
            "sk1-3" => "SKI-III",
            "sk1-5" => "SKI-V",
            "sk4-5" => "SKIV-V",
            "nuelike" => "νe-like",
            "nuebarlike" => "νe-bar-like",
            "numubarlike" => "‾νμ-bar-like",
            "numulike" => "νμ-like",
        )

        for (key, val) in replacements
            title = replace(title, key => val)
        end

        # Capitalize first letter of each word
        #title = join(uppercasefirst.(split(title)), " ")

        return title
    end

    plot_order = [:nunc, :numubar, :nuebar, :nutau, :numu, :nue]
    plot_color = Dict(zip(plot_order, [:gray80, :paleturquoise, :lightpink, :purple, :steelblue3, :red3]))
    plot_labels = Dict(zip(plot_order, [L"NC", L"$\bar{\nu}_\mu$", L"$\bar{\nu}_e$", L"$\nu_\tau$", L"$\nu_\mu$", L"$\nu_e$"]))

    function plot(params, data=assets.observed)

        bininfo = assets.bininfo
        expected = get_expected(params, physics, assets)

        # Apply analysis mask so bininfo/expected align with masked observed data
        mask = assets.analysis_mask
        bininfo = bininfo[mask, :]
        expected = map(e -> e[mask], expected)

        fig = Figure()
        for (i,sample) in enumerate(unique(bininfo.Sample))
            grid_idx = (Int(floor((i-1)/5))+1, (i-1)%5+1)
            inds = findall(bininfo.Sample .== sample)
            e = NamedTuple(key => expected[key][inds] for key in keys(expected))
            o = data[inds]
            ax = Axis(fig[grid_idx...]; title=format_plot_title(sample), width = 200, height = 150, titlesize=10)
            if all(bininfo.CosZMin[inds] .== -1.0)
                bins = vcat(bininfo.logPMin[inds], [bininfo.logPMax[inds][end]])
                bottom = first(e) * 0.0
                for key in plot_order
                    hist!(ax, midpoints(bins), bins=bins, weights=e[key], offset=bottom, label=plot_labels[key], color=plot_color[key])
                    bottom .+= e[key]
                end
                scatter!(ax, midpoints(bins), o, color=:black)
            else
                bins = vcat(unique(bininfo.CosZMin[inds]), [bininfo.CosZMax[inds][end]])
                bottom = fit(Histogram, bininfo.CosZMin[inds], weights(first(e)), bins).weights * 0.0

                for key in plot_order
                    hist!(ax, bininfo.CosZMin[inds], bins=bins, weights=e[key], offset=bottom, label=plot_labels[key], color=plot_color[key])
                    bottom .+= fit(Histogram, bininfo.CosZMin[inds], weights(e[key]), bins).weights
                end
                h = fit(Histogram, bininfo.CosZMin[inds], weights(o), bins)
                scatter!(ax, midpoints(bins), h.weights, color=:black, label="Data")
            end

            total_e = sum(e[key] for key in keys(e))
            t_e = sum(total_e)
            t_o = sum(o)
            chi2_ndf = sum((total_e .- o).^2 ./ total_e) / size(o)[1]
            text!(ax, 0, 1, text = @sprintf("χ²/n.d.f = %.2f\nTotal MC: %.1f\nTotal Data: %.1f", chi2_ndf, t_e, t_o), space=:relative, fontsize=10, align = (:left, :top), offset = (4, -2))

        end
        Legend(fig[6,5], fig.content[1]; position=:rb, nbanks=2)
        resize_to_layout!(fig)
        fig
    end
end

function get_plot_bins(physics, assets)

    function plot_bins(params, data=assets.observed)

        # Apply analysis mask
        mask    = assets.analysis_mask
        bininfo = assets.bininfo[mask, :]

        # Compute per-bin expected counts (Poisson means) and std
        exp_fl  = get_expected(params, physics, assets)
        exp_fl  = map(e -> e[mask], exp_fl)
        total_e = reduce(+, values(exp_fl))
        std_e   = sqrt.(max.(total_e, 1e-3))

        samples  = unique(bininfo.Sample)
        ncols    = 5
        nrows    = ceil(Int, length(samples) / ncols)
        fig      = Figure(size = (ncols * 230, nrows * 180))
        pal      = Makie.wong_colors()

        # Helper: build stepped x/y arrays from bin edges + per-bin values (step=:post style)
        # Result: 2N x-values [e0,e1, e1,e2, ...] and 2N y-values [v1,v1, v2,v2, ...]
        function make_stepped(x_edges, vals)
            x_step = vec([x_edges[1:end-1] x_edges[2:end]]')
            y_step = repeat(vals, inner = 2)
            x_step, y_step
        end

        for (i, sample) in enumerate(samples)
            row  = ceil(Int, i / ncols)
            col  = (i - 1) % ncols + 1
            inds = findall(bininfo.Sample .== sample)
            bi   = bininfo[inds, :]
            e    = total_e[inds]
            s    = std_e[inds]
            o    = data[inds]

            ax = Axis(fig[row, col];
                title     = replace(sample, "_" => " "),
                titlesize = 10,
                width = 210, height = 155)

            has_cosz = length(unique(bi.CosZMin)) > 1

            if !has_cosz
                ord     = sortperm(bi.logPMin)
                c       = :steelblue3
                x_edges = vcat(bi.logPMin[ord], [bi.logPMax[ord][end]])
                e_ord   = e[ord];  s_ord = s[ord];  o_ord = o[ord]
                lp_mids = 0.5 .* (bi.logPMin[ord] .+ bi.logPMax[ord])
                x_step, y_step = make_stepped(x_edges, e_ord)
                band!(ax, x_step, y_step .- repeat(s_ord, inner=2),
                               y_step .+ repeat(s_ord, inner=2); color = (c, 0.3))
                stairs!(ax, x_edges, vcat(e_ord, [e_ord[end]]); step = :post,
                        color = c, linewidth = 1.5)
                scatter!(ax, lp_mids, o_ord; color = c, markersize = 8)
                xlims!(ax, x_edges[1], x_edges[end])
                ymax = maximum(e_ord .+ s_ord) * 1.15
                ylims!(ax, 0, ymax)
                ax.xlabel = "log\u2081\u2080(p / MeV/c)"

            else
                lp_pairs  = sort(unique(zip(bi.logPMin, bi.logPMax)), by = x -> x[1])
                cumoffset = 0.0
                y_ann_top = 0.0   # track highest annotation y for ylims

                for (j, (lpmin, lpmax)) in enumerate(lp_pairs)
                    lp_sel  = findall((bi.logPMin .== lpmin) .& (bi.logPMax .== lpmax))
                    ord     = sortperm(bi.CosZMin[lp_sel])
                    sel_ord = lp_sel[ord]

                    x_edges = vcat(bi.CosZMin[sel_ord], [bi.CosZMax[sel_ord][end]])
                    cz_mids = 0.5 .* (bi.CosZMin[sel_ord] .+ bi.CosZMax[sel_ord])
                    e_sl    = e[sel_ord]
                    s_sl    = s[sel_ord]
                    o_sl    = o[sel_ord]
                    c       = pal[mod1(j, length(pal))]

                    # Stepped uncertainty band
                    x_step, y_step = make_stepped(x_edges, e_sl)
                    band!(ax, x_step,
                          y_step .- repeat(s_sl, inner=2) .+ cumoffset,
                          y_step .+ repeat(s_sl, inner=2) .+ cumoffset;
                          color = (c, 0.3))
                    # Step histogram
                    stairs!(ax, x_edges, vcat(e_sl, [e_sl[end]]) .+ cumoffset;
                            step = :post, color = c, linewidth = 1.5)
                    # Data points
                    scatter!(ax, cz_mids, o_sl .+ cumoffset;
                             color = c, markersize = 8, marker = :circle)

                    # Annotation centered above this slice
                    x_cen = 0.5 * (x_edges[1] + x_edges[end])
                    y_top = maximum(max.(e_sl .+ s_sl, o_sl)) + cumoffset
                    ann   = @sprintf("logP \u2208 [%.1f,%.1f], offset +%.0f",
                                     lpmin, lpmax, cumoffset)
                    text!(ax, x_cen, y_top;
                          text = ann, color = c, fontsize = 11,
                          align = (:center, :bottom))

                    y_ann_top = y_top
                    # Next offset: ensure gap above annotation, then round up to multiple of 10
                    cumoffset = ceil((y_top + maximum(e_sl) * 0.2) / 10) * 10
                end

                xlims!(ax, minimum(bi.CosZMin), maximum(bi.CosZMax))
                # Pad y-axis so the last annotation fits; approximate annotation height
                ylims!(ax, 0, y_ann_top * 1.12)
                ax.xlabel = "cos \u03b8z"
            end
        end

        resize_to_layout!(fig)
        fig
    end
end

end
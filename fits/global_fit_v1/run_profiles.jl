# Profiles of the global fit (log posterior): per point the scanned parameter is fixed and all others are fitted. One
# process per ordering builds the likelihood (the Mooncake rules) once and runs the scans one after another, each with
# `Newtrinos.profile(...; seeding = :path)` from the ordering's best fit: outward from the best fit, every point started
# from the linear extrapolation of the previous ones.
#   julia -t 24 --project=fits/global_fit_v1 fits/global_fit_v1/run_profiles.jl <NO|IO> <outdir> --seed=<result.jld2>
#         [--ad=mooncake|forward] [--only=θ₁₂,δCP] [--grids=θ₁₂:0.2:0.45:11,...] [--extend=θ₁₃:3,Δm²₃₁:3:6]
#         [--fix=θ₁₂,Δm²₂₁] [--exps=t2k,nova]
# --seed: the ordering's best fit (result.jld2 of run_fit.jl). Per scan, <outdir>/<param>/: the fits (cache files: a
# rerun skips the finished points) and profile.jld2 with `param`, `kind`, `grid` (in the scanned quantity: sin²θ for
# the angles), `bestfit_value` (same quantity),
# `log_posterior`, `llh`, `params`, `bestfit_log_posterior`, `prior_offset` (the log prior density of the parameter at
# the best fit, which the profile points lack: Δχ² = 2·(bestfit_log_posterior − log_posterior − prior_offset)) and
# `result` (NewtrinosResult).
include(joinpath(@__DIR__, "common.jl"))
const ORD = Symbol(ARGS[1]); @assert ORD in (:NO, :IO)
const OUT = ARGS[2]
const SEED = opt("seed", ""); @assert !isempty(SEED) "--seed=<result.jld2> required"
const AD = Symbol(opt("ad", "mooncake")); @assert AD in (:forward, :mooncake)
const ONLY = opt("only", "")
# (parameter, scanned quantity, grid): :sin2 scans sin²θ, :value the parameter itself
const SCANS = [(:θ₂₃, :sin2, collect(LinRange(0.40, 0.60, 11))),
               (:θ₁₂, :sin2, collect(LinRange(0.26, 0.36, 11))),
               (:θ₁₃, :sin2, collect(LinRange(0.0195, 0.0245, 11))),
               (:δCP, :value, collect(LinRange(0, 2π, 13))[1:12]),
               (:Δm²₂₁, :value, collect(LinRange(6.8e-5, 8.2e-5, 11))),
               (:Δm²₃₁, :value, ORD === :NO ? collect(LinRange(2.43e-3, 2.58e-3, 11)) : collect(LinRange(-2.51e-3, -2.36e-3, 11)))]
# --grids=θ₁₂:0.2:0.45:11,Δm²₂₁:4e-5:1.1e-4:15 replaces those grids (same quantity: sin²θ for the angles), e.g. for
# experiment groups whose best fits lie outside the global grids
for g in split(opt("grids", ""), ",", keepempty = false)
    k, lo, hi, n = split(g, ":"); i = findfirst(s -> string(s[1]) == k, SCANS)
    i === nothing && error("--grids: unknown parameter $k")
    SCANS[i] = (SCANS[i][1], SCANS[i][2], collect(LinRange(parse(Float64, lo), parse(Float64, hi), parse(Int, n))))
end
# --extend=θ₁₃:3,Δm²₃₁:3:6 adds points with the grid's step below and above it (n, or n_below:n_above). The grid's
# own values stay bit-identical, so a rerun into the same <outdir> takes them from the cache: only the new points are fitted.
for e in split(opt("extend", ""), ",", keepempty = false)
    f = split(e, ":"); i = findfirst(s -> string(s[1]) == f[1], SCANS)
    i === nothing && error("--extend: unknown parameter $(f[1])")
    lo, hi = parse(Int, f[2]), parse(Int, f[end]); gr = SCANS[i][3]; st = gr[2] - gr[1]
    SCANS[i] = (SCANS[i][1], SCANS[i][2], vcat(gr[1] .- st .* (lo:-1:1), gr, gr[end] .+ st .* (1:hi)))
end
pval(kind, x) = kind === :sin2 ? asin(sqrt(x)) : x
mkpath(OUT)
logmsg("profiles, ordering $ORD, seed $SEED, AD $AD, threads $(Threads.nthreads())")

g = setup_fit(ORD)
seed = load_params(SEED, g.params)
g = fix_priors(g, seed)
prior = distprod(; g.priors...)
lp0 = logdensityof(g.likelihood, seed) + logdensityof(prior, seed)
logmsg(@sprintf("best fit: log posterior %.4f", lp0))
LIKE, ADSEL = fit_likelihood(g, seed, AD)

for (k, kind, grid) in SCANS
    (isempty(ONLY) || string(k) in split(ONLY, ",")) || continue
    dir = joinpath(OUT, string(k)); mkpath(dir)
    logmsg("profile $k ($kind): $(round.(grid, sigdigits = 4))")
    t = time()
    res = N.profile(Tracked(LIKE, g.priors; scanned = k), g.priors, N.OrderedDict(k => pval.(kind, grid)), seed;
                    seeding = :path, cache_dir = dir, adsel = ADSEL)
    v = res.values
    JLD2.jldsave(joinpath(dir, "profile.jld2"); param = string(k), grid, kind = string(kind),
                 bestfit_value = kind === :sin2 ? sin(seed[k])^2 : seed[k], log_posterior = v.log_posterior, llh = v.llh,
                 params = [NamedTuple(q => v[q][i] for q in keys(g.params)) for i in eachindex(grid)],
                 bestfit_log_posterior = lp0, prior_offset = logpdf(g.priors[k], seed[k]), result = res)
    logmsg(@sprintf("PROFILE %s DONE (%.1f h)", k, (time() - t) / 3600))
    for (x, l) in zip(grid, v.log_posterior)
        @printf("  %s %.5g   log posterior %.4f   Δχ² %.3f\n", k, x, l, 2 * (lp0 - l - logpdf(g.priors[k], seed[k])))
    end
end
logmsg("ALL PROFILES DONE")

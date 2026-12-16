# Refit a best fit and its profiles after a model change, each point started from its own previous result (e.g. a new
# nominal value of a nuisance parameter: --reset=sk_solar_activity takes it from the current model's defaults).
#   julia -t 24 --project=fits/global_fit_v1 fits/global_fit_v1/refit_points.jl <NO|IO> <outdir> --seed=<result.jld2>
#         --profiles=<dir>,<param>=<path>,... [--only=θ₂₃,δCP] [--reset=sk_solar_activity] [--extend=Δm²₃₁:9:8]
#         [--add=θ₁₂:0.285/0.295] [--new-only] [--fix=θ₁₂,Δm²₂₁ --fixfrom=<result.jld2>] [--exps=...] [--ad=mooncake|forward]
# --seed: the previous best fit; refitted first (<outdir>/result.jld2, as run_fit.jl).
# --profiles: a directory with <param>/profile.jld2 (run_profiles.jl), or <param>=<path> to a profile.jld2 or a directory
#   of point_<sin²θ₂₃>.jld2 (the first θ₂₃ scans). Points without stored parameters, and the --extend points (the grid's
#   step below and above it, as in run_profiles.jl), start from the already refitted neighbour towards the best fit.
# --add: extra grid values (`/`-separated) inserted into a profile; they start from their neighbour towards the best fit.
# --new-only: fit only the --extend and --add points; the previous points are kept, their log posterior shifted by the
#   change of the best fit (new − previous), so a model change that moves all points alike is absorbed.
# --fix: those parameters held at their values in --fixfrom (default: --seed).
# Per point <outdir>/<param>/pt_<i>.jld2 (a rerun skips finished points); per scan <outdir>/<param>/profile.jld2 with the
# keys of run_profiles.jl except `result`.
include(joinpath(@__DIR__, "common.jl"))
const ORD = Symbol(ARGS[1]); @assert ORD in (:NO, :IO)
const OUT = ARGS[2]
const SEED = opt("seed", ""); @assert !isempty(SEED) "--seed=<result.jld2> required"
const AD = Symbol(opt("ad", "mooncake")); @assert AD in (:forward, :mooncake)
const ONLY = split(opt("only", ""), ",", keepempty = false)
const NEWONLY = "--new-only" in ARGS
const RESET = Symbol.(split(opt("reset", ""), ",", keepempty = false))
mkpath(OUT)
logmsg("refit, ordering $ORD, seed $SEED, reset $(join(RESET, ",")), AD $AD, threads $(Threads.nthreads())")

g = setup_fit(ORD)
renew(p) = merge(p, NamedTuple(k => g.params[k] for k in RESET))         # the reset parameters at the new nominal
g = fix_priors(g, load_params(opt("fixfrom", SEED), g.params))
fixed = NamedTuple(k => v for (k, v) in pairs(g.priors) if v isa Real)
start(p) = merge(renew(p), fixed)
seed = start(load_params(SEED, g.params))
LIKE, ADSEL = fit_likelihood(g, seed, AD)

"Rounds of find_mle until the gain is < 0.01; (llh, log posterior, params)."
function fit(TL, prior, x)
    r = (NaN, -Inf, x)
    for _ in 1:20
        rn = N.find_mle(TL, prior, r[3]; adsel = ADSEL)
        gain = rn[2] - r[2]; r = rn
        gain < 0.01 && break
    end
    r
end

# --- best fit ---
bf_file = joinpath(OUT, "result.jld2")
if !isfile(bf_file)
    t = time()
    r = fit(Tracked(LIKE, g.priors), distprod(; g.priors...), seed)
    JLD2.jldsave(bf_file; llh = r[1], logpost = r[2], params = r[3])
    logmsg(@sprintf("BEST FIT DONE: log posterior %.4f (%.1f min)", r[2], (time() - t) / 60))
end
bf = JLD2.load(bf_file)
best, lp0 = bf["params"], bf["logpost"]
logmsg(@sprintf("best fit: log posterior %.4f  sin²θ₂₃ %.4f δCP %.3f Δm²₃₁ %.5e", lp0, sin(best.θ₂₃)^2, best.δCP, best.Δm²₃₁))

# --- previous profiles: param => (kind, grid, start params or nothing per point) ---
function previous(k, path)
    if isfile(path)
        d = JLD2.load(path)
        n = length(d["grid"])
        ps = haskey(d, "params") ? [load_params_nt(p) for p in d["params"]] : fill(nothing, n)
        old = [(get(d, "llh", fill(NaN, n))[i], d["log_posterior"][i]) for i in 1:n]
        return (Symbol(get(d, "kind", "value")), collect(Float64, d["grid"]), ps, old, d["bestfit_log_posterior"])
    end
    NEWONLY && error("--new-only needs a profile.jld2 for $k")
    fs = sort(filter(f -> startswith(f, "point_"), readdir(path)))
    ds = [JLD2.load(joinpath(path, f)) for f in fs]
    (:sin2, [Float64(d["s23"]) for d in ds], [load_params_nt(d["params"]) for d in ds], fill(nothing, length(ds)), NaN)
end
load_params_nt(prev) = merge(g.params, NamedTuple(k => convert(typeof(g.params[k]), prev[k]) for k in keys(g.params) if haskey(prev, k)))
src = Dict{Symbol, Any}()
for e in split(opt("profiles", ""), ",", keepempty = false)
    if occursin("=", e)
        k, p = split(e, "=", limit = 2); src[Symbol(k)] = previous(Symbol(k), p)
    else
        for k in readdir(e); f = joinpath(e, k, "profile.jld2"); isfile(f) && (src[Symbol(k)] = previous(Symbol(k), f)); end
    end
end
for e in split(opt("extend", ""), ",", keepempty = false)
    f = split(e, ":"); k = Symbol(f[1]); haskey(src, k) || error("--extend: no profile of $k")
    kind, gr, ps, old, ob = src[k]; lo, hi = parse(Int, f[2]), parse(Int, f[end]); st = gr[2] - gr[1]
    src[k] = (kind, vcat(gr[1] .- st .* (lo:-1:1), gr, gr[end] .+ st .* (1:hi)), vcat(fill(nothing, lo), ps, fill(nothing, hi)),
              vcat(fill(nothing, lo), old, fill(nothing, hi)), ob)
end
for e in split(opt("add", ""), ",", keepempty = false)
    f = split(e, ":"); k = Symbol(f[1]); haskey(src, k) || error("--add: no profile of $k")
    kind, gr, ps, old, ob = src[k]; v = parse.(Float64, split(f[2], "/"))
    g2 = sort(vcat(gr, filter(x -> !any(isapprox.(x, gr; rtol = 1e-9)), v)))
    j = [findfirst(y -> isapprox(y, x; rtol = 1e-9), gr) for x in g2]
    src[k] = (kind, g2, [i === nothing ? nothing : ps[i] for i in j], [i === nothing ? nothing : old[i] for i in j], ob)
end

pval(kind, x) = kind === :sin2 ? asin(sqrt(x)) : x
qval(kind, θ) = kind === :sin2 ? sin(θ)^2 : θ
for k in sort(collect(keys(src)), by = string)
    (isempty(ONLY) || string(k) in ONLY) || continue
    kind, grid, ps, old, ob = src[k]
    shift = lp0 - ob
    NEWONLY && logmsg(@sprintf("%s: %d new points; previous points shifted by %.4f (best fit, new − previous)", k, count(isnothing, old), shift))
    dir = joinpath(OUT, string(k)); mkpath(dir)
    i0 = argmin(abs.(grid .- qval(kind, best[k])))
    order = vcat(i0:length(grid), i0-1:-1:1)        # outward from the best fit: up, then down
    logmsg("profile $k ($kind): $(length(grid)) points, $(count(isnothing, ps)) from neighbours")
    t = time(); res = Vector{Any}(undef, length(grid))
    TL = Tracked(LIKE, g.priors; scanned = k)
    for i in order
        f = joinpath(dir, "pt_$i.jld2")
        if NEWONLY && old[i] !== nothing
            res[i] = (old[i][1], old[i][2] + shift, something(ps[i], best)); continue
        end
        if isfile(f)
            d = JLD2.load(f); res[i] = (d["llh"], d["logpost"], d["params"]); continue
        end
        x = pval(kind, grid[i])
        nb = i == i0 ? nothing : res[i > i0 ? i - 1 : i + 1][3]
        st = ps[i] !== nothing ? ps[i] : nb !== nothing ? nb : best
        st = start(merge(st, NamedTuple{(k,)}((x,))))
        prior = distprod(; merge(g.priors, NamedTuple{(k,)}((x,)))...)
        tp = time(); r = fit(TL, prior, st)
        res[i] = r
        JLD2.jldsave(f; llh = r[1], logpost = r[2], params = r[3])
        logmsg(@sprintf("POINT %s %.5g: log posterior %.4f  Δχ² %.3f  (%.1f min)", k, grid[i], r[2],
                        2 * (lp0 - r[2] - logpdf(g.priors[k], best[k])), (time() - tp) / 60))
    end
    off = logpdf(g.priors[k], best[k])
    lp = [r[2] for r in res]
    maximum(lp) + off > lp0 + 0.01 && logmsg(@sprintf("WARNING %s: a profile point is above the best fit by %.3f", k, maximum(lp) + off - lp0))
    JLD2.jldsave(joinpath(dir, "profile.jld2"); param = string(k), grid, kind = string(kind), bestfit_value = qval(kind, best[k]),
                 log_posterior = lp, llh = [r[1] for r in res], params = [r[3] for r in res],
                 bestfit_log_posterior = lp0, prior_offset = off)
    logmsg(@sprintf("PROFILE %s DONE (%.1f h)", k, (time() - t) / 3600))
end
logmsg("ALL DONE")

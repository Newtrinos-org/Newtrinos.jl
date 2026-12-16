# Global fit v1: seed, then find_mle until converged (rounds until the gain is < 0.01).
#   julia -t 24 --project=fits/global_fit_v1 fits/global_fit_v1/run_fit.jl <NO|IO> <outdir> [--seed=<result.jld2>]
#         [--ad=forward|mooncake] [--s23=<x>] [--fix=θ₁₂,Δm²₂₁] [--exps=...] [--separate-xsec=t2k,nova,minos] [--dry]
# Default seed: experiments' own parameters from their bestfit.toml (get_params(start = :best_fit)); shared physics
# parameters as the plain average over all bestfit.toml files that contain them; oscillation parameters at the
# ordering's start (GlobalFitV1.osc_start).
# --seed=<file>: all non-oscillation parameters from a previous result (e.g. the other ordering's best fit); θ₁₂, θ₁₃,
#   Δm²₂₁ from it too; θ₂₃, δCP from osc_start(ordering); Δm²₃₁ mirrored to the ordering (|Δm²₃₂| kept).
# --ad=mooncake: gradients by reverse mode per experiment (Newtrinos.reverse_likelihood), handed to BAT's ForwardDiff
#   through the likelihood; several times faster for the full fit.
# --s23=<x>: start at sin²θ₂₃ = x (after --seed).
# --fix=θ₁₂,Δm²₂₁: hold those at their seed values (fix_priors in common.jl), e.g. the solar parameters in groups without them.
# --dry: build the seed, report, and stop.
include(joinpath(@__DIR__, "common.jl"))
using TOML
const ORD = Symbol(ARGS[1]); @assert ORD in (:NO, :IO)
const OUT = ARGS[2]
const SEED = opt("seed", "")
const AD = Symbol(opt("ad", "forward")); @assert AD in (:forward, :mooncake)
const DRY = "--dry" in ARGS
mkpath(OUT)
logmsg("ordering $ORD, seed $(isempty(SEED) ? "bestfit average" : SEED), AD $AD, threads $(Threads.nthreads())")

g = setup_fit(ORD)
p = g.params
osc = keys(GlobalFitV1.osc_priors(ORD))
own = Set(k for x in values(g.experiments) for k in keys(x.params))

# bestfit.toml [params] of every experiment of the fit
files = Dict{Symbol, Dict{String, Any}}()
for n in keys(g.experiments)
    f = joinpath(N.module_dir(getproperty(N, n)), "bestfit.toml")
    isfile(f) && (files[n] = TOML.parsefile(f)["params"])
end
logmsg("bestfit files: $(sort(collect(keys(files))))")

seed = p
report = String[]
for k in keys(p)
    (k in own || k in osc) && continue
    vals = [(n, d[string(k)]) for (n, d) in files if haskey(d, string(k))]
    vals = filter(v -> length(v[2]) == length(p[k]), vals)
    if isempty(vals)
        push!(report, @sprintf("%-34s nominal (in no bestfit file)", k))
        continue
    end
    m = p[k] isa AbstractArray ? sum(Float64.(v[2]) for v in vals) ./ length(vals) : sum(Float64(v[2]) for v in vals) / length(vals)
    m = p[k] isa AbstractArray ? oftype(p[k], m) : m
    global seed = merge(seed, NamedTuple{(k,)}((m,)))
    push!(report, @sprintf("%-34s mean of %d: %s", k, length(vals), join(sort([string(v[1]) for v in vals]), ", ")))
end
println(join(sort(report), "\n"))
seed = merge(seed, NamedTuple{Tuple(osc)}(GlobalFitV1.osc_start(ORD)))
if !isempty(SEED)
    prev = (d = JLD2.load(SEED); haskey(d, "params") ? d["params"] : d["seed"])
    seed = merge(seed, NamedTuple(k => convert(typeof(p[k]), prev[k]) for k in keys(p) if haskey(prev, k) && !(k in osc)))
    s0 = GlobalFitV1.osc_start(ORD)
    # |Δm²₃₂| kept: Δm²₃₁ = ±|Δm²₃₂| + Δm²₂₁ (+ for NO, − for IO)
    dm31 = (ORD === :NO ? 1 : -1) * abs(prev.Δm²₃₁ - prev.Δm²₂₁) + prev.Δm²₂₁
    seed = merge(seed, (θ₁₂ = prev.θ₁₂, θ₁₃ = prev.θ₁₃, Δm²₂₁ = prev.Δm²₂₁, θ₂₃ = s0.θ₂₃, δCP = s0.δCP, Δm²₃₁ = dm31))
    logmsg(@sprintf("seed from %s: Δm²₃₁ %.4e -> %.4e, θ₂₃, δCP from osc_start(%s)", SEED, prev.Δm²₃₁, dm31, ORD))
end

# --s23=<x>: start at sin²θ₂₃ = x (e.g. the other octant), after any seed
const S23 = opt("s23", "")
if !isempty(S23)
    seed = merge(seed, (θ₂₃ = asin(sqrt(parse(Float64, S23))),))
    logmsg("θ₂₃ start: sin²θ₂₃ = $S23")
end
g = fix_priors(g, seed)

prior = distprod(; g.priors...)
DRY || ((LIKE, ADSEL) = fit_likelihood(g, seed, AD))
lp(x) = logdensityof(g.likelihood, x)
logmsg(@sprintf("logL at bestfit start (shared nominal): %.3f", lp(p)))
logmsg(@sprintf("logL at seed:                           %.3f   log prior %.3f", lp(seed), logdensityof(prior, seed)))
for (n, x) in pairs(g.experiments)
    l = N.generate_likelihood((; n => x))
    @printf("   %-24s %12.3f -> %12.3f\n", n, logdensityof(l, p), logdensityof(l, seed))
end
JLD2.jldsave(joinpath(OUT, "seed.jld2"); seed)
DRY && (logmsg("dry run: stop"); exit(0))

T0 = time()
TL = Tracked(LIKE, g.priors)
r = (NaN, -Inf, seed)
for round in 1:20
    t = time()
    rn = N.find_mle(TL, prior, r[3]; adsel = ADSEL)
    gain = rn[2] - r[2]
    global r = rn
    logmsg(@sprintf("ROUND %d: log posterior %.4f  logL %.4f  gain %.4f  (%.1f min, %d gradients so far)",
                    round, r[2], r[1], gain, (time() - t) / 60, length(TL.seen)))
    JLD2.jldsave(joinpath(OUT, "result_round$(round).jld2"); llh = r[1], logpost = r[2], params = r[3])
    gain < 0.01 && break
end
bf = r[3]
logmsg(@sprintf("DONE: log posterior %.4f  logL %.4f  total %.1f min, %d gradients", r[2], r[1], (time() - T0) / 60, length(TL.seen)))
@printf("sin²θ₁₂ %.4f  sin²θ₁₃ %.5f  sin²θ₂₃ %.4f  δCP %.3f  Δm²₂₁ %.4e  Δm²₃₁ %.4e\n",
        sin(bf.θ₁₂)^2, sin(bf.θ₁₃)^2, sin(bf.θ₂₃)^2, bf.δCP, bf.Δm²₂₁, bf.Δm²₃₁)
for (n, x) in pairs(g.experiments)
    @printf("   %-24s %12.3f\n", n, logdensityof(N.generate_likelihood((; n => x)), bf))
end
JLD2.jldsave(joinpath(OUT, "result.jld2"); llh = r[1], logpost = r[2], params = bf)

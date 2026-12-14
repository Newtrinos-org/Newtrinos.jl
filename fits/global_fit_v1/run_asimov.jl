# Mass-ordering sensitivity (Asimov): data = the expectation of the forward models at one ordering's best fit ("truth"),
# then the log posterior maximised in both orderings. T = 2·(max log P, true ordering − max log P, other ordering) is the
# Asimov Δχ² of the Gaussian approximation of Blennow et al., JHEP 03 (2014) 028. One process: the Mooncake rules are
# built once on the Asimov data; the likelihood is the same for both orderings, only the Δm²₃₁ prior differs. The other
# ordering is fitted from both θ₂₃ octants.
#   julia -t 24 --project=fits/global_fit_v1 fits/global_fit_v1/run_asimov.jl <NO|IO> <outdir> --truth=<result.jld2>
#         --other=<result.jld2> [--ad=mooncake|forward] [--exps=...]
# --truth: best fit of the true ordering (run_fit.jl result); --other: best fit of the other ordering (start values).
# Poisson data are rounded to integers (generate_asimov_data). Result: <outdir>/asimov.jld2 and one fit_<name>.jld2 per fit.
include(joinpath(@__DIR__, "common.jl"))
using Accessors: @set
const ORD = Symbol(ARGS[1]); @assert ORD in (:NO, :IO)
const OTHER = ORD === :NO ? :IO : :NO
const OUT = ARGS[2]
const TRUTH = opt("truth", ""); @assert !isempty(TRUTH) "--truth=<result.jld2> required"
const OSEED = opt("other", ""); @assert !isempty(OSEED) "--other=<result.jld2> required"
const AD = Symbol(opt("ad", "mooncake")); @assert AD in (:forward, :mooncake)
mkpath(OUT)
logmsg("Asimov, true ordering $ORD from $TRUTH, other ordering $OTHER from $OSEED, AD $AD, threads $(Threads.nthreads())")

g0 = setup_fit(ORD)
truth = load_params(TRUTH, g0.params)
asimov = N.generate_asimov_data(g0.experiments, truth)
exps = map((e, a) -> @set(e.assets.observed = a), g0.experiments, asimov)
g = (; experiments = exps, params = g0.params, likelihood = N.generate_likelihood(exps))
pri = Dict(ORD => g0.priors, OTHER => merge(g0.priors, GlobalFitV1.osc_priors(OTHER)))
LIKE, ADSEL = fit_likelihood(g, truth, AD)
lp(o, p) = logdensityof(LIKE, p) + logdensityof(distprod(; pri[o]...), p)
logmsg(@sprintf("log posterior at the truth: %.4f", lp(ORD, truth)))

function fit(name, o, start)
    TL = Tracked(LIKE, pri[o]); prior = distprod(; pri[o]...)
    r = (NaN, lp(o, start), start); t0 = time()
    logmsg(@sprintf("FIT %s (%s): start log posterior %.4f, sin²θ₂₃ %.3f", name, o, r[2], sin(start.θ₂₃)^2))
    for round in 1:20
        rn = N.find_mle(TL, prior, r[3]; adsel = ADSEL)
        gain = rn[2] - r[2]; r = rn
        logmsg(@sprintf("  %s ROUND %d: log posterior %.4f  gain %.4f  (%d gradients)", name, round, r[2], gain, length(TL.seen)))
        gain < 0.01 && break
    end
    b = r[3]
    logmsg(@sprintf("FIT %s DONE: log posterior %.4f (%.1f min) | s12² %.4f s13² %.5f s23² %.4f δCP %.3f Δm²₂₁ %.4e Δm²₃₁ %.4e",
                    name, r[2], (time() - t0) / 60, sin(b.θ₁₂)^2, sin(b.θ₁₃)^2, sin(b.θ₂₃)^2, b.δCP, b.Δm²₂₁, b.Δm²₃₁))
    JLD2.jldsave(joinpath(OUT, "fit_$name.jld2"); llh = r[1], logpost = r[2], params = b, ordering = string(o))
    r
end

other = load_params(OSEED, g0.params)
s23(p, x) = merge(p, (θ₂₃ = asin(sqrt(x)),))
rt = fit("true", ORD, truth)
ro = [fit("other_$(oct)", OTHER, s23(other, x)) for (oct, x) in (("lower", 0.45), ("upper", 0.56))]
best_other = argmax(r -> r[2], ro)
T = 2 * (rt[2] - best_other[2])
logmsg(@sprintf("ASIMOV T = 2·(log P %s − log P %s) = %.3f   (√T = %.2f)", ORD, OTHER, T, sqrt(max(T, 0))))
JLD2.jldsave(joinpath(OUT, "asimov.jld2"); truth_ordering = string(ORD), T, logpost_true = rt[2],
             logpost_other = [r[2] for r in ro], params_true = rt[3], params_other = best_other[3],
             logpost_at_truth = lp(ORD, truth))

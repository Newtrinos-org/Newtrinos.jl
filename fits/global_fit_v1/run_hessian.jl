# Hessian of the log posterior at a best fit (Newtrinos.posterior_hessian): 2 gradients per parameter, ~70 min for the
# full fit with Mooncake, plus the rules (~25 min). Checkpointed: a rerun resumes.
#   julia -t 24 --project=fits/global_fit_v1 fits/global_fit_v1/run_hessian.jl <NO|IO> <outdir> --seed=<result.jld2>
#         [--ad=mooncake|forward] [--eps=1e-3] [--only=θ₁₂,θ₁₃]
# Result: <outdir>/hessian.jld2, the NamedTuple of posterior_hessian. --only is for tests.
include(joinpath(@__DIR__, "common.jl"))
const ORD = Symbol(ARGS[1]); @assert ORD in (:NO, :IO)
const OUT = ARGS[2]
const SEED = opt("seed", ""); @assert !isempty(SEED) "--seed=<result.jld2> required"
const AD = Symbol(opt("ad", "mooncake")); @assert AD in (:forward, :mooncake)
const EPS = parse(Float64, opt("eps", "1e-3"))
const ONLY = opt("only", "")
mkpath(OUT)
logmsg("Hessian, ordering $ORD, seed $SEED, AD $AD, eps $EPS, threads $(Threads.nthreads())")

g = setup_fit(ORD)
seed = load_params(SEED, g.params)
LIKE, _ = fit_likelihood(g, seed, AD)
t = @elapsed h = N.posterior_hessian(LIKE, g.priors, seed; eps = EPS, checkpoint = joinpath(OUT, "hessian_partial.jld2"),
                                     only = isempty(ONLY) ? nothing : Symbol.(split(ONLY, ",")))
JLD2.jldsave(joinpath(OUT, "hessian.jld2"); hessian = h, ordering = string(ORD), seed = SEED, eps = EPS)
logmsg(@sprintf("done in %.1f min; at a prior bound: %s", t / 60, join(h.names[h.at_bound], ", ")))
logmsg(@sprintf("|∇ log posterior| max off bounds %.3g; worst column asymmetry %.2g",
                maximum(abs, h.gradient[.!h.at_bound]; init = 0.0), maximum(filter(isfinite, h.asymmetry); init = 0.0)))
if all(isnan, h.cov)
    logmsg("−H is not positive definite on the parameters off their bounds (or not all columns computed): no covariance")
else
    logmsg("Laplace σ (posterior) of the oscillation parameters:")
    for k in (:θ₁₂, :θ₁₃, :θ₂₃, :δCP, :Δm²₂₁, :Δm²₃₁)
        i = findfirst(==(string(k)), h.names); (i === nothing || h.at_bound[i]) && continue
        s, x = sqrt(h.cov[i, i]), h.x[i]
        logmsg(@sprintf("  %-6s %.6g ± %.3g%s", k, x, s,
                        startswith(string(k), "θ") ? @sprintf("   sin² %.5f ± %.5f", sin(x)^2, abs(sin(2x)) * s) : ""))
    end
end

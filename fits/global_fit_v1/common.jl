# Shared by the global-fit drivers: options, logging, start values, the likelihood (ForwardDiff or Mooncake) and the
# progress log of a fit.
using Newtrinos, Distributions, DensityInterface, Printf, Dates, LinearAlgebra
using BAT: distprod
import ForwardDiff, JLD2, Mooncake
BLAS.set_num_threads(1)
const N = Newtrinos
include(joinpath(@__DIR__, "global_fit_v1.jl"))

opt(name, default) = (a = filter(startswith("--$name="), ARGS); isempty(a) ? default : split(a[end], "=", limit = 2)[2])
logmsg(s) = (println(Dates.format(now(), "HH:MM:SS "), s); flush(stdout))

"""The global fit for ordering `ord`; `--exps=a,b`: only those experiments; `--separate-xsec=t2k,nova,minos`: those
experiments with their own copy of the cross-section parameters (GlobalFitV1.setup)."""
function setup_fit(ord)
    e = opt("exps", ""); sx = Tuple(Symbol.(split(opt("separate-xsec", ""), ",", keepempty = false)))
    exps = isempty(e) ? GlobalFitV1.ALL : Tuple(Symbol.(split(e, ",")))
    GlobalFitV1.setup(ordering = ord, experiments = exps, separate_xsec = sx)
end

"""`--fix=θ₁₂,Δm²₂₁`: those parameters held at their values in `p` (a number as prior is fixed in the fits), e.g. the
solar parameters in the accelerator or atmospheric groups, which do not constrain them: free, they run to their prior
bounds and shift Δm²₃₁ (the data measure an effective Δm² that depends on them)."""
function fix_priors(g, p)
    f = Symbol.(split(opt("fix", ""), ",", keepempty = false))
    isempty(f) && return g
    logmsg("fixed: " * join(["$k = $(p[k])" for k in f], ", "))
    merge(g, (; priors = merge(g.priors, NamedTuple(k => p[k] for k in f))))
end

"Parameters of a result file (`result.jld2` of run_fit.jl, or a `seed.jld2`) in place of those of `p`."
function load_params(file, p)
    d = JLD2.load(file)
    prev = haskey(d, "params") ? d["params"] : d["seed"]
    merge(p, NamedTuple(k => convert(typeof(p[k]), prev[k]) for k in keys(p) if haskey(prev, k)))
end

# Experiments whose Earth-crossing oscillation probabilities are differentiated in mixed mode (ForwardDiff inside a
# Mooncake rule): whole-model reverse mode keeps every path's intermediates (Super-K: ~40000 Spray paths, out of
# memory; solar night paths: several GB per experiment). Not ORCA: mixed mode gives a wrong gradient there (2.5e-3,
# unexplained) and saves no memory.
const MIXED = (:super_k, :deepcore_8y, GlobalFitV1.SOLAR...)

"""
Likelihood and AD backend for the fit: `:forward` (ForwardDiff, threaded chunks) or `:mooncake` (reverse mode per
experiment; rules built at `params`, ~25 min for all experiments; ENV MOONCAKE_PAR evaluations at once, default 3).
"""
function fit_likelihood(g, params, ad)
    ad === :forward && return g.likelihood, N.AutoPolyesterForwardDiff()
    # tabulated χ² maps: cheap, and Mooncake cannot differentiate their interpolation (TwicePrecision ranges); ForwardDiff
    mc = Tuple(n for n in keys(g.experiments) if !(n in GlobalFitV1.MAPS))
    t = @elapsed L = N.reverse_likelihood(g.experiments, params; mixed = MIXED, mooncake = mc, release_memory = true,
                                          par = parse(Int, get(ENV, "MOONCAKE_PAR", "3")))
    logmsg(@sprintf("Mooncake rules for %d experiments: %.1f min", length(g.experiments), t / 60))
    L, N.AutoForwardDiff()
end

# Progress of a fit: the likelihood, logging the log posterior at the 1st and every 10th new gradient point. With
# `scanned`, the count restarts whenever that parameter changes (a new profile point).
struct Tracked{L, P}
    l::L
    priors::P                  # NamedTuple of the priors
    scanned::Symbol            # :none, or the profiled parameter
    seen::Set{UInt}
    lock::ReentrantLock
    state::Base.RefValue{Any}  # (value of the scanned parameter, start time, best log posterior, prior at this point)
end
Tracked(l, priors; scanned = :none) =
    Tracked(l, priors, scanned, Set{UInt}(), ReentrantLock(), Ref{Any}((NaN, time(), -Inf, distprod(; priors...))))
DensityInterface.DensityKind(::Tracked) = IsDensity()
_plain(x) = x isa AbstractArray ? ForwardDiff.value.(x) : ForwardDiff.value(x)
function DensityInterface.logdensityof(c::Tracked, x)
    r = logdensityof(c.l, x)
    any(v -> v isa ForwardDiff.Dual || (v isa AbstractArray && eltype(v) <: ForwardDiff.Dual), values(x)) || return r
    xv = map(_plain, x)
    lock(c.lock) do
        s = c.scanned === :none ? NaN : Float64(xv[c.scanned])
        if !isequal(s, c.state[][1])           # a new profile point: its prior has the scanned parameter fixed
            empty!(c.seen)
            c.state[] = (s, time(), -Inf, distprod(; merge(c.priors, NamedTuple{(c.scanned,)}((s,)))...))
        end
        h = hash(values(xv))
        h in c.seen && return
        push!(c.seen, h)
        s0, t0, best, prior = c.state[]
        lp = Float64(ForwardDiff.value(r)) + logdensityof(prior, xv)
        c.state[] = (s0, t0, max(best, lp), prior)
        n = length(c.seen)
        (n == 1 || n % 10 == 0) || return
        tag = c.scanned === :none ? "" : @sprintf("%s = %.6g  ", c.scanned, s)
        logmsg(@sprintf("%sgradient %4d  %6.1f min  logP %.4f  best %.4f | s12² %.4f s13² %.5f s23² %.4f δCP %.3f Δm²₂₁ %.4e Δm²₃₁ %.4e",
                        tag, n, (time() - t0) / 60, lp, max(best, lp), sin(xv.θ₁₂)^2, sin(xv.θ₁₃)^2, sin(xv.θ₂₃)^2,
                        xv.δCP, xv.Δm²₂₁, xv.Δm²₃₁))
    end
    r
end

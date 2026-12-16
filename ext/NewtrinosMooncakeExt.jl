# Reverse-mode (Mooncake) gradients handed to the caller's ForwardDiff: see `Newtrinos.reverse_likelihood`.
# BAT keeps differentiating with ForwardDiff; it never runs Mooncake on its own code (bat/BAT.jl#505).
module NewtrinosMooncakeExt

using Newtrinos, DensityInterface
import Mooncake, ForwardDiff, DifferentiationInterface as DI
const N = Newtrinos

# flat vector of a subset of parameters <-> NamedTuple (scalars and vectors)
struct FlatMap{K, R}
    ranges::NamedTuple{K, R}
end
function FlatMap(params::NamedTuple, ks)
    i = 1; rs = []
    for k in ks
        l = length(params[k]); push!(rs, params[k] isa Number ? i : (i:i+l-1)); i += l
    end
    FlatMap(NamedTuple{Tuple(ks)}(Tuple(rs)))
end
nflat(m::FlatMap) = sum(length, values(m.ranges))
_val(x::ForwardDiff.Dual) = ForwardDiff.value(x)
_val(x::Real) = x
function flatvalues(m::FlatMap{K}, p::NamedTuple) where {K}
    v = Vector{Float64}(undef, nflat(m))
    for k in K
        r = m.ranges[k]; x = p[k]
        r isa Int ? (v[r] = _val(x)) : (v[r] .= _val.(vec(x)))
    end
    v
end
# only the experiment's own parameters (no merge into the full parameter set: Mooncake cannot compile `merge` of
# large NamedTuples, the same failure as bat/BAT.jl#505); exact as experiments read only `get_params(x)`
(m::FlatMap{K})(v::AbstractVector) where {K} = NamedTuple{K}(map(r -> v[r], values(m.ranges)))

struct ExpGrad
    f                          # flat vector of the experiment's parameters -> its log-likelihood
    map::FlatMap
    backend
    prep
    lock::ReentrantLock
    cache::Base.RefValue{Any}  # (flat values, value, gradient)
end

struct ReverseLikelihood
    plain                      # usual joint likelihood (all experiments)
    exps::Vector{ExpGrad}      # experiments differentiated by Mooncake
    fd                         # likelihood of the other experiments, differentiated by the caller's ForwardDiff (or nothing)
    spawn::Bool
    sem::Base.Semaphore        # at most this many Mooncake evaluations at once
    release_memory::Bool
    fresh::Threads.Atomic{Int} # Mooncake evaluations so far (not cache hits)
end
DensityInterface.DensityKind(::ReverseLikelihood) = DensityInterface.IsDensity()

function N.reverse_likelihood(experiments::NamedTuple, params::NamedTuple; mixed = (), mooncake = keys(experiments),
                              par::Int = 6, release_memory::Bool = false, spawn::Bool = true,
                              backend = DI.AutoMooncake(; config = nothing))
    # reverse mode runs the forward models on plain numbers: no memoised solar probabilities (no derivatives on a hit)
    N.osc.SOLAR_CACHE[] = false
    experiments = map(n -> n in mixed ? forward_osc(n, experiments[n]) : experiments[n],
                      NamedTuple{keys(experiments)}(keys(experiments)))
    exps = ExpGrad[]
    for (name, x) in pairs(experiments)
        name in mooncake || continue
        ks = [k for k in keys(N.get_params(x)) if haskey(params, k)]
        m = FlatMap(params, ks)
        llh = N.generate_likelihood((; name => x))
        f = v -> logdensityof(llh, m(v))
        v0 = flatvalues(m, params)
        t = @elapsed prep = DI.prepare_gradient(f, backend, v0)
        GC.gc()
        @info "Mooncake rule for $name ($(length(v0)) parameters): $(round(t, digits = 1)) s, maxrss $(round(Sys.maxrss() / 2^30, digits = 1)) GB"
        push!(exps, ExpGrad(f, m, backend, prep, ReentrantLock(), Ref{Any}(nothing)))
    end
    rest = Tuple(n for n in keys(experiments) if !(n in mooncake))
    fd = isempty(rest) ? nothing : N.generate_likelihood(NamedTuple{rest}(map(n -> experiments[n], rest)))
    ReverseLikelihood(N.generate_likelihood(experiments), exps, fd, spawn, Base.Semaphore(par), release_memory,
                      Threads.Atomic{Int}(0))
end

# Value and gradient at `base`, cached per point. The experiment's lock is held during the evaluation, so concurrent
# callers at the same point (parallel ForwardDiff chunks) wait for it instead of evaluating it again.
function value_and_grad(L::ReverseLikelihood, e::ExpGrad, base::NamedTuple)
    v = flatvalues(e.map, base)
    @lock e.lock begin
        c = e.cache[]
        c !== nothing && c[1] == v && return c[2], c[3]
        val, g = Base.acquire(() -> DI.value_and_gradient(e.f, e.prep, e.backend, v), L.sem)
        Threads.atomic_add!(L.fresh, 1)
        e.cache[] = (v, val, g)
        return val, g
    end
end

_dualtype(p::NamedTuple) = _dualtype(values(p)...)
_dualtype(x, rest...) = (T = _dualtype(x); T === nothing ? _dualtype(rest...) : T)
_dualtype() = nothing
_dualtype(x::ForwardDiff.Dual) = typeof(x)
_dualtype(x::AbstractArray) = eltype(x) <: ForwardDiff.Dual ? eltype(x) : nothing
_dualtype(x) = nothing

function DensityInterface.logdensityof(L::ReverseLikelihood, p::NamedTuple)
    D = _dualtype(p)
    D === nothing && return logdensityof(L.plain, p)
    base = map(x -> x isa AbstractArray ? _val.(x) : _val(x), p)   # plain values of all parameters
    n = length(L.exps)
    res = Vector{Tuple{Float64, Vector{Float64}}}(undef, n)
    n0 = L.fresh[]
    if L.spawn
        @sync for (i, e) in enumerate(L.exps)
            Threads.@spawn res[i] = value_and_grad(L, e, base)
        end
    else
        # each caller walks all experiments from its own offset: concurrent chunk calls evaluate different experiments
        # in parallel (per-experiment locks), and later ones find them cached
        off = Threads.threadid()
        for j in 0:n-1
            i = mod1(off + j, n)
            res[i] = value_and_grad(L, L.exps[i], base)
        end
    end
    # release the reverse passes' working memory once per new point (not on the cached chunk calls), and hand it back
    # to the system (glibc keeps it in its arenas otherwise: a long fit grows by GBs per hour)
    if L.release_memory && L.fresh[] > n0
        GC.gc()
        Sys.islinux() && ccall(:malloc_trim, Cint, (Csize_t,), 0)
    end
    total = 0.0
    parts = zero(ForwardDiff.partials(zero(D)))
    for (e, (val, g)) in zip(L.exps, res)
        total += val
        for (k, r) in pairs(e.map.ranges)
            x = p[k]
            if r isa Int
                x isa ForwardDiff.Dual && (parts += g[r] * ForwardDiff.partials(x))
            else
                eltype(x) <: ForwardDiff.Dual || continue
                for (j, i) in enumerate(r)
                    parts += g[i] * ForwardDiff.partials(x[j])
                end
            end
        end
    end
    mc = D(total, parts)
    L.fd === nothing ? mc : mc + logdensityof(L.fd, p)
end

# ─────────────────────────────────────────────────────────────────────────────────────────────────────────────────────
# Mixed mode for Earth-crossing oscillation probabilities (Super-K): few inputs (oscillation parameters, layer
# densities), a large output (n_E × n_paths × 3 × 3). Reverse mode would record every path; instead a Mooncake rule
# computes the Jacobian by ForwardDiff (chunked) and returns Jᵀȳ in the pullback.
struct OscOfFlat{K, F, TE, TP, TR}
    op::F
    E::TE
    paths::TP
    radius::TR
    nl::Int
    anti::Bool
end
OscOfFlat{K}(op::F, E::TE, paths::TP, radius::TR, nl, anti) where {K, F, TE, TP, TR} =
    OscOfFlat{K, F, TE, TP, TR}(op, E, paths, radius, nl, anti)
function (o::OscOfFlat{K})(v::AbstractVector) where {K}
    n = length(K)
    p = NamedTuple{K}(ntuple(i -> v[i], Val(n)))
    layers = N.osc.StructArray{N.Layer}((o.radius, v[n+1:n+o.nl], v[n+o.nl+1:n+2o.nl]))
    o.op(o.E, o.paths, layers, p; anti = o.anti)
end
oscflat(o::OscOfFlat, v::Vector{Float64}) = o(v)

Mooncake.@is_primitive Mooncake.DefaultCtx Tuple{typeof(oscflat), OscOfFlat, Vector{Float64}}
function Mooncake.rrule!!(::Mooncake.CoDual{typeof(oscflat)}, o::Mooncake.CoDual{<:OscOfFlat}, v::Mooncake.CoDual{Vector{Float64}})
    ov, vv, dv = Mooncake.primal(o), Mooncake.primal(v), Mooncake.tangent(v)
    y, J = DI.value_and_jacobian(ov, DI.AutoForwardDiff(), vv)
    yc = Mooncake.zero_fcodual(y)
    function oscflat_pullback(::Mooncake.NoRData)
        dv .+= J' * vec(yc.dx)
        return Mooncake.NoRData(), Mooncake.zero_rdata(ov), Mooncake.NoRData()
    end
    return yc, oscflat_pullback
end

"`osc_prob` replacement: same values, Mooncake differentiates it with the rule above."
struct FwdOscProb{K, F} <: Function
    op::F
end
FwdOscProb(op, keys) = FwdOscProb{Tuple(keys), typeof(op)}(op)
function (w::FwdOscProb{K})(E, paths, layers, params; anti = false) where {K}
    v = vcat([params[k] for k in K], layers.p_density, layers.n_density)
    v isa Vector{Float64} || return w.op(E, paths, layers, params; anti)   # e.g. ForwardDiff duals: unchanged
    oscflat(OscOfFlat{K}(w.op, E, paths, layers.radius, length(layers), anti), v)
end
(w::FwdOscProb)(args...; kwargs...) = w.op(args...; kwargs...)   # other signatures (vacuum, solar): unchanged

# Solar Earth regeneration (night): hundreds of chord layers, so no Jacobian over all densities. The densities depend
# on the parameters through one scalar (VariableDensity: p = p₀·s, n = n₀ + p₀ − p, or not at all): the rule takes
# the direction t of that family at the current point, layers (p·(1+t), n − p·t), whose derivative is g_t = s·∂L/∂s,
# and returns the density tangent dp = g_t/Σp² · p, dn = 0, which gives the upstream ∂L/∂s exactly
# (Σ dpᵢ·∂pᵢ/∂s + dnᵢ·∂nᵢ/∂s = g_t/s). Wrong for density models with more than this one degree of freedom.
struct SolarOfFlat{K, F, TE, TPr, TP, TR}
    op::F
    E::TE
    production::TPr
    paths::TP
    radius::TR
end
SolarOfFlat{K}(op::F, E::TE, pr::TPr, paths::TP, radius::TR) where {K, F, TE, TPr, TP, TR} =
    SolarOfFlat{K, F, TE, TPr, TP, TR}(op, E, pr, paths, radius)
function (o::SolarOfFlat{K})(v::AbstractVector, pd::AbstractVector, nd::AbstractVector) where {K}
    n = length(K); t = v[n+1]
    p = NamedTuple{K}(ntuple(i -> v[i], Val(n)))
    layers = N.osc.StructArray{N.Layer}((o.radius, pd .* (1 + t), nd .- pd .* t))
    o.op(o.E, o.production, o.paths, layers, p)
end
solarflat(o::SolarOfFlat, v::Vector{Float64}, pd::Vector{Float64}, nd::Vector{Float64}) = o(v, pd, nd)

Mooncake.@is_primitive Mooncake.DefaultCtx Tuple{typeof(solarflat), SolarOfFlat, Vector{Float64}, Vector{Float64}, Vector{Float64}}
function Mooncake.rrule!!(::Mooncake.CoDual{typeof(solarflat)}, o::Mooncake.CoDual{<:SolarOfFlat}, v::Mooncake.CoDual{Vector{Float64}},
                          pd::Mooncake.CoDual{Vector{Float64}}, nd::Mooncake.CoDual{Vector{Float64}})
    ov, vv, pv, nv = Mooncake.primal(o), Mooncake.primal(v), Mooncake.primal(pd), Mooncake.primal(nd)
    dv, dpd = Mooncake.tangent(v), Mooncake.tangent(pd)
    y, J = DI.value_and_jacobian(w -> ov(w, pv, nv), DI.AutoForwardDiff(), vv)
    yc = Mooncake.zero_fcodual(y)
    function solarflat_pullback(::Mooncake.NoRData)
        g = J' * vec(yc.dx)
        nk = length(g) - 1
        dv[1:nk] .+= g[1:nk]
        dpd .+= (g[end] / sum(abs2, pv)) .* pv
        return Mooncake.NoRData(), Mooncake.zero_rdata(ov), Mooncake.NoRData(), Mooncake.NoRData(), Mooncake.NoRData()
    end
    return yc, solarflat_pullback
end

"`solar_prob` replacement: the Earth-regeneration signature through the rule above, the day signature unchanged."
struct FwdSolarProb{K, F} <: Function
    op::F
end
FwdSolarProb(op, keys) = FwdSolarProb{Tuple(keys), typeof(op)}(op)
function (w::FwdSolarProb{K})(E, production, paths, layers, params) where {K}
    v = vcat([params[k] for k in K], 0.0)
    (v isa Vector{Float64} && layers.p_density isa Vector{Float64} && layers.n_density isa Vector{Float64}) ||
        return w.op(E, production, paths, layers, params)
    solarflat(SolarOfFlat{K}(w.op, E, production, paths, layers.radius), v, layers.p_density, layers.n_density)
end
(w::FwdSolarProb)(args...; kwargs...) = w.op(args...; kwargs...)

"Experiment `name` reconfigured with its Earth-crossing oscillation probabilities in mixed mode."
function forward_osc(name::Symbol, x)
    osc = x.physics.osc
    wrapped = N.osc.Osc(osc.cfg, osc.params, osc.priors, osc.matrices, FwdOscProb(osc.osc_prob, keys(osc.params)),
                        FwdSolarProb(osc.solar_prob, keys(osc.params)))
    ph = merge(x.physics, (; osc = wrapped))
    if name === :super_k   # same assets (no second copy of the response matrices), new forward model
        return N.super_k.SuperKAtm(physics = ph, params = x.params, priors = x.priors, assets = x.assets,
                                   forward_model = N.super_k.get_forward_model(ph, x.assets), plot = x.plot, plot_bins = x.plot_bins)
    end
    getproperty(N, name).configure(ph)
end

end

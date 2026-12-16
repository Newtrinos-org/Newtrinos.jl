using LinearAlgebra
using TOML
using Distributions
using DensityInterface
using InverseFunctions
import ForwardDiff
import PolyesterForwardDiff
using BAT
using Optimization
using OptimizationLBFGSB
using IterTools
using DataStructures
using ADTypes
using AutoDiffOperators
using ContentHashes
using ValueShapes
using FileIO
using FillArrays
import JLD2
using MeasureBase
using FunctionChains
using Accessors
using Logging
using ProgressMeter
using Dates
using LibGit2
using ..Newtrinos

adsel = AutoForwardDiff()
set_batcontext(ad = adsel)

# ── Core Types ──────────────────────────────────────────────────────

"""
    NewtrinosResult(; axes, values, meta=Dict())

Container for the results of a [`scan`](@ref) or [`profile`](@ref) run.

# Fields
- `axes::NamedTuple`: scan grid coordinates, one entry per scanned parameter.
  Each entry is a vector of grid-point values.
- `values::NamedTuple`: per-grid-point outputs — likelihood values (`llh`,
  `log_posterior`) and optimized nuisance parameter arrays.
- `meta::Dict`: execution metadata (hostname, date, git commit, timing).
  Populated by [`add_meta!`](@ref).
"""
@kwdef struct NewtrinosResult
    axes::NamedTuple
    values::NamedTuple
    meta::Dict = Dict()
end

# ── Utility Functions ───────────────────────────────────────────────

"""
    sort_nt(nt::NamedTuple) -> NamedTuple

Return a copy of a named tuple `nt` with keys sorted alphabetically.

Used internally by [`safe_merge`](@ref), [`get_params`](@ref), and
[`get_priors`](@ref) to ensure a canonical key ordering across modules.

# Arguments
- `nt::NamedTuple`: input NamedTuple.

# Returns
A NamedTuple with the same entries as `nt`, sorted alphabetically by key name.
"""
function sort_nt(nt::NamedTuple)
    keys_sorted = sort(collect(keys(nt)))
    values_sorted = getindex.(Ref(nt), keys_sorted)
    return NamedTuple{Tuple(keys_sorted)}(values_sorted)
end

"""
    safe_merge(nt_list::NamedTuple...) -> NamedTuple

Merge NamedTuples, asserting that any key shared by two or more inputs has the
same value in all of them.

Raises an `error` if a key conflict is detected. The result is sorted
alphabetically by key.

# Arguments
- `nt_list::NamedTuple...`: one or more NamedTuples to merge.

# Returns
A sorted NamedTuple containing all key-value pairs from the inputs.

# Examples
```julia
a = (x = 1.0, y = 2.0)
b = (y = 2.0, z = 3.0)
safe_merge(a, b)   # (x = 1.0, y = 2.0, z = 3.0)
```
"""
function safe_merge(nt_list::NamedTuple...)
    merged = NamedTuple()
    for nt in nt_list
        for (k, v) in pairs(nt)
            if haskey(merged, k)
                if merged[k] != v
                    error("Conflict on key '$k': $(merged[k]) ≠ $v")
                end
            end
        end
        merged = merge(merged, nt)
    end
    sort_nt(merged)
end

# ── Wrapper Type ─────────────────────────────────────────────────────
# Defined before accessors since get_params/get_priors dispatch on it

"""
    Wrapper <: Newtrinos.Experiment

Wraps a [`Newtrinos.Experiment`](@ref) with parameter name aliases.

When two experiments share a physics parameter under different names (e.g.
`theta13` vs `sin2theta13`), a `Wrapper` renames parameters seen by the
outer analysis while transparently translating back to the original names
before calling the inner experiment's `forward_model` and `plot` functions.

Construct with `Wrapper(experiment, aliases)` where `aliases` is a
`Dict{Symbol,Symbol}` mapping original parameter names to their aliases.

# Fields
- `x::Newtrinos.Experiment`: the wrapped experiment.
- `aliases::Dict{Symbol,Symbol}`: map from original name → alias.
- `translated_keys::Vector{Symbol}`: all parameter keys after alias substitution.
- `reverse_lookup::Dict{Symbol,Symbol}`: map from alias → original name.

# Examples
```julia
aliases = Dict(:dm21_sq => :Dm21)
wrapped = Wrapper(dayabay_experiment, aliases)
```
"""
struct Wrapper <: Newtrinos.Experiment
    x::Newtrinos.Experiment
    aliases::Dict{Symbol, Symbol}  # actual -> alias
    translated_keys::Vector{Symbol}
    reverse_lookup::Dict{Symbol, Symbol} # alias -> actual
end

"""
    Base.getproperty(wrapper::Wrapper, name::Symbol)

Property accessor for [`Wrapper`](@ref) that intercepts `forward_model` and
`plot` to inject parameter name translation.

When `name` is `:forward_model` or `:plot`, returns a closure that translates
aliased parameter names back to their original names before delegating to the
inner experiment. All other property accesses are forwarded directly to the
wrapped experiment `wrapper.x`.

# Arguments
- `wrapper::Wrapper`: the wrapping experiment.
- `name::Symbol`: the property name to access.

# Returns
The requested property value of `name`, with translation logic applied for
`:forward_model` and `:plot`.
"""
function Base.getproperty(wrapper::Wrapper, name::Symbol)
    if name ∈ (:x, :aliases, :translated_keys, :reverse_lookup)
        return getfield(wrapper, name)
    end
    if name == :forward_model
        function forward_model(params)
            own_params = NamedTuple{Tuple(wrapper.translated_keys)}(params)
            orig_param_names = Tuple([get(wrapper.reverse_lookup, k, k) for k in keys(own_params)])
            orig_params = NamedTuple{orig_param_names}(values(own_params))
            return wrapper.x.forward_model(orig_params)
        end
        return forward_model
    end
    if name == :plot
        function plot(params, data=wrapper.x.assets.observed)
            own_params = NamedTuple{Tuple(wrapper.translated_keys)}(params)
            orig_param_names = Tuple([get(wrapper.reverse_lookup, k, k) for k in keys(own_params)])
            orig_params = NamedTuple{orig_param_names}(values(own_params))
            return wrapper.x.plot(orig_params, data)
        end
        return plot
    end
    return getfield(wrapper.x, name)
end

# ── Parameter & Prior Accessors ─────────────────────────────────────

"""
    get_params(x; start = :nominal) -> NamedTuple

Extract parameter values as a sorted NamedTuple.

Dispatches on the type of `x`:
- `Physics`: returns `x.params` sorted by key.
- `Experiment`: merges `x.params` with the parameters of its `physics` module.
- `Wrapper`: applies the alias translation from [`Wrapper`](@ref) to the keys.
- `NamedTuple` of modules: merges parameters from all modules via
  [`safe_merge`](@ref), raising an error on conflicts.

# Arguments
- `x`: a [`Newtrinos.Physics`](@ref), [`Newtrinos.Experiment`](@ref),
  [`Wrapper`](@ref), or `NamedTuple` of such objects.
- `start`: `:nominal` (default) for the nominal values, or `:best_fit` to replace each experiment's own parameters
  (`x.params`, never those of its physics modules, e.g. the oscillation parameters) by the values stored for the
  experiment's best fit in its default setup (see [`stored_best_fit`](@ref)). A good start point for joint fits;
  parameters without a stored value keep their nominal value.

# Returns
A sorted `NamedTuple` of parameter name → value.
"""
function get_params(x::Newtrinos.Physics; start::Symbol = :nominal)
    sort_nt(x.params)
end

function get_params(x::Newtrinos.Experiment; start::Symbol = :nominal)
    own = x.params
    if start === :best_fit
        bf = stored_best_fit(x)
        own = merge(own, NamedTuple(k => convert_like(own[k], bf[k]) for k in keys(own) if haskey(bf, k)))
    elseif start !== :nominal
        throw(ArgumentError("start must be :nominal or :best_fit, got :$start"))
    end
    safe_merge(own, get_params(x.physics))
end

function get_params(w::Newtrinos.Wrapper; start::Symbol = :nominal)
    NamedTuple{Tuple(w.translated_keys)}(values(get_params(w.x; start)))
end

function get_params(modules::NamedTuple; start::Symbol = :nominal)
    all_params = [get_params(m; start) for m in modules]
    safe_merge(all_params...)
end

convert_like(nominal::Number, v) = convert(typeof(nominal), v)
convert_like(nominal::AbstractArray, v) = convert(typeof(nominal), reshape(collect(v), size(nominal)))

"""
    module_dir(m::Module) -> String

Source directory of the experiment module `m` (the directory of the file defining its `configure`), resolved
relative to the installed Newtrinos package; `nothing` if `m` has no `configure`.
"""
function module_dir(m::Module)
    isdefined(m, :configure) || return nothing
    file = replace(string(first(methods(getproperty(m, :configure))).file), '\\' => '/')
    i = findlast("/src/", file)
    isnothing(i) && return dirname(file)
    dirname(joinpath(pkgdir(Newtrinos), file[first(i)+1:end]))
end

"""
    stored_best_fit(x::Experiment) -> NamedTuple

Best-fit values of the experiment's own parameters in its default setup, read from `bestfit.toml` next to the module
defining the experiment type (see [`module_dir`](@ref)); empty if there is no such file. The files are written by
`scripts/generate_bestfit.jl`.
"""
function stored_best_fit(x::Newtrinos.Experiment)
    m = parentmodule(typeof(x))
    dir = module_dir(m)
    isnothing(dir) && return NamedTuple()
    f = joinpath(dir, "bestfit.toml")
    isfile(f) || return NamedTuple()
    toml = TOML.parsefile(f)
    name = get(get(toml, "meta", Dict()), "experiment", string(nameof(m)))
    name == string(nameof(m)) || error("$f was written for experiment `$name`, not `$(nameof(m))`")
    d = toml["params"]
    NamedTuple(Symbol(k) => v for (k, v) in d)
end

"""
    get_priors(x) -> NamedTuple

Extract prior distributions as a sorted NamedTuple.

Dispatches on the type of `x`:
- `Physics`: returns `x.priors` sorted by key.
- `Experiment`: merges `x.priors` with priors from its `physics` module.
- `Wrapper`: applies the alias translation from [`Wrapper`](@ref) to the keys.
- `NamedTuple` of modules: merges priors from all modules via
  [`safe_merge`](@ref), raising an error on conflicts.

# Arguments
- `x`: a [`Newtrinos.Physics`](@ref), [`Newtrinos.Experiment`](@ref),
  [`Wrapper`](@ref), or `NamedTuple` of such objects.

# Returns
A sorted `NamedTuple` of parameter name → prior distribution.
"""
function get_priors(x::Newtrinos.Physics)
    sort_nt(x.priors)
end

function get_priors(x::Newtrinos.Experiment)
    safe_merge(x.priors, get_priors(x.physics))
end

function get_priors(w::Newtrinos.Wrapper)
    NamedTuple{Tuple(w.translated_keys)}(values(get_priors(w.x)))
end

function get_priors(modules::NamedTuple)
    all_priors = [get_priors(m) for m in modules]
    safe_merge(all_priors...)
end

"""
    condition(priors, conditional_vars, params) -> NamedTuple

Fix a subset of parameters to specific values by replacing their prior
distributions with constants (`ConstValueDist`).

Two dispatch methods:

**Array form** (conditional_vars is an array) — fixes each symbol in `conditional_vars` to its value in `params`:
```julia
condition(priors, [:theta23, :dm31_sq], params)
```

**Dict form** (conditional_vars is a dict) — fixes each key to the paired value, or to `params[key]` when the
value is `nothing`:
```julia
condition(priors, Dict(:theta23 => pi/4, :dm31_sq => nothing), params)
```

# Arguments
- `priors::NamedTuple`: prior distributions to modify.
- `conditional_vars`: `AbstractArray{Symbol}` or `AbstractDict{Symbol}` of
  parameters to fix.
- `params::NamedTuple`: fallback parameter values used when a dict entry is
  `nothing` or when using the array form.

# Returns
The modified `priors` NamedTuple with the specified parameters frozen.
"""
function condition(priors::NamedTuple, conditional_vars::AbstractArray, p)
    for var in conditional_vars
        @reset priors[var] = p[var]
    end
    priors
end

function condition(priors::NamedTuple, conditional_vars::AbstractDict, p)
    for var in keys(conditional_vars)
        if isnothing(conditional_vars[var])
            @reset priors[var] = p[var]
        else
            @reset priors[var] = conditional_vars[var]
        end
    end
    priors
end

"""
    Wrapper(x::Newtrinos.Experiment, aliases::Dict{Symbol,Symbol}) -> Wrapper

Construct a [`Wrapper`](@ref) around `x` with the given parameter name aliases.

Derives `translated_keys` by applying `aliases` to the full key list returned
by `get_params(x)`, and builds the `reverse_lookup` for inverse translation.

# Arguments
- `x::Newtrinos.Experiment`: experiment to wrap.
- `aliases::Dict{Symbol,Symbol}`: map from original parameter name → alias.

# Returns
A [`Wrapper`](@ref) instance.
"""
function Wrapper(x::Newtrinos.Experiment, aliases::Dict{Symbol, Symbol})
    original_keys = keys(get_params(x))
    translated_keys = [get(aliases, k, k) for k in original_keys]
    reverse_lookup = Dict(value => key for (key, value) in aliases)
    return Wrapper(x, aliases, translated_keys, reverse_lookup)
end

# ── Experiment Utilities ────────────────────────────────────────────

"""
    get_observed(experiments::NamedTuple) -> NamedTuple

Extract the observed data from each experiment in a NamedTuple of experiments.

# Arguments
- `experiments::NamedTuple`: named collection of [`Newtrinos.Experiment`](@ref) objects.

# Returns
A NamedTuple with the same keys as `experiments`, each entry holding the
corresponding `experiment.assets.observed` data.
"""
function get_observed(experiments::NamedTuple)
    NamedTuple{keys(experiments)}(e.assets.observed for e in experiments)
end

"""
    get_fwd_model(experiments::NamedTuple) -> Function

Compose the forward models of all experiments into a single joint model.

Builds a `NamedTuple` of per-experiment forward models and composes them
with `ffanout` and `distprod` so that calling the result with a parameter
NamedTuple returns a joint product distribution over all experiments.

# Arguments
- `experiments::NamedTuple`: named collection of [`Newtrinos.Experiment`](@ref) objects.

# Returns
A callable `params -> joint_distribution`.
"""
function get_fwd_model(experiments::NamedTuple)
    fwd_models = NamedTuple{keys(experiments)}(sparse_dual_forward_model(e) for e in experiments)
    distprod ∘ ffanout(fwd_models)
end

# ── Sparse ForwardDiff ──────────────────────────────────────────────────────
# ForwardDiff evaluates the joint likelihood once per chunk of (by default 12) parameters, with dual numbers on
# everything. An experiment depends only on its own parameters and those of its physics modules, so in most chunks
# its partials are all zero: it is then evaluated on the plain values instead, and that result is reused across the
# chunks of one gradient (same values). Exact: an experiment's partials in a chunk without its parameters are zero.

_has_dual(x::ForwardDiff.Dual) = true
_has_dual(x::Number) = false
_has_dual(x::AbstractArray{<:Number}) = eltype(x) <: ForwardDiff.Dual || (!isconcretetype(eltype(x)) && any(_has_dual, x))
_has_dual(x::AbstractArray) = any(_has_dual, x)
_has_dual(x::NamedTuple) = any(_has_dual, values(x))
_has_dual(x) = false

_has_partials(x::ForwardDiff.Dual) = !iszero(ForwardDiff.partials(x))
_has_partials(x::Number) = false
_has_partials(x::AbstractArray) = any(_has_partials, x)
_has_partials(x::NamedTuple) = any(_has_partials, values(x))
_has_partials(x) = false

# one level of dual numbers stripped (nested duals, e.g. Hessians, keep their inner level)
_strip_dual(x::ForwardDiff.Dual) = ForwardDiff.value(x)
_strip_dual(x::Number) = x
_strip_dual(x::AbstractArray) = _has_dual(x) ? map(_strip_dual, x) : x
_strip_dual(x::NamedTuple) = map(_strip_dual, x)
_strip_dual(x) = x

"""
    sparse_dual_forward_model(experiment) -> Function

The experiment's forward model, evaluated without dual numbers when called inside a ForwardDiff evaluation whose
partials are all zero in the experiment's parameters (its own and those of its physics modules, `get_params`); that
result is cached and reused while the parameter values stay the same (the chunks of one gradient). Calls without
dual numbers (plain evaluation, reverse-mode AD) go to the forward model unchanged.

Exact only if the forward model reads no parameter outside `get_params(x)`. An experiment that declares no parameters
at all (e.g. a `Chi2Map`, which reads the oscillation parameters through its own mapping functions) is therefore
always evaluated with dual numbers.
"""
function sparse_dual_forward_model(x)
    fm = x.forward_model
    deps = Tuple(keys(get_params(x)))
    isempty(deps) && return fm
    lock = ReentrantLock()
    cache = Ref{Any}(nothing)  # (values of the experiment's parameters, plain result)
    function forward_model(params)
        _has_dual(params) || return fm(params)
        own = NamedTuple{deps}(params)
        _has_partials(own) && return fm(params)
        v = _strip_dual(own)
        @lock lock begin
            c = cache[]
            !isnothing(c) && isequal(c[1], v) && return c[2]
        end
        d = fm(_strip_dual(params))
        @lock lock cache[] = (v, d)
        d
    end
end

"""
    generate_likelihood(experiments[, observed]) -> likelihood

Construct a joint likelihood from a NamedTuple of configured experiments.

Combines all experiment forward models into a product distribution and
pairs it with the observed data. The returned object supports
`DensityInterface.logdensityof(likelihood, params)`.

# Arguments
- `experiments::NamedTuple`: named collection of configured
  [`Newtrinos.Experiment`](@ref) objects.
- `observed` (optional): NamedTuple of observed data arrays matching
  `experiments`. Defaults to the observed data stored in each experiment's
  `assets.observed` field.

# Returns
A likelihood object compatible with `DensityInterface.logdensityof`.

# Examples
```julia
experiments = (deepcore = Newtrinos.deepcore.configure(),
               dayabay  = Newtrinos.dayabay.configure())
llh     = generate_likelihood(experiments)
logdensityof(llh, params)
```
"""
function generate_likelihood(experiments::NamedTuple, observed=get_observed(experiments))
    likelihoodof(get_fwd_model(experiments), observed)
end

"""
    correlated_priors_vars(priors, vars, dist) -> (corr_prior, other_prior)

Replace the independent priors for `vars` with a single correlated
multivariate distribution, splitting the prior NamedTuple into two parts.

Useful when a set of parameters has a known covariance structure (e.g. from
an external fit) that cannot be captured by independent marginals.

# Arguments
- `priors::NamedTuple`: the full prior NamedTuple.
- `vars::Union{AbstractArray, Tuple}`: parameter names to correlate.
- `dist::Distributions.Distribution`: a multivariate distribution over `vars`
  (must match the length of `vars`).

# Returns
A 2-tuple `(corr_prior, other_prior)` where:
- `corr_prior`: a callable returning a `ReshapedDist` over `vars`.
- `other_prior`: a `distprod` of the remaining (uncorrelated) priors.
"""
function correlated_priors_vars(priors::NamedTuple, vars::Union{AbstractArray, Tuple}, dist::Distribution)
    named_shapes = NamedTuple(var => ValueShapes.ScalarShape{Real}() for var in vars)
    corr_prior = Returns(ValueShapes.ReshapedDist(dist, ValueShapes.NamedTupleShape(named_shapes)))
    keys_to_keep = Tuple(k for k in keys(priors) if k ∉ vars)
    other_prior = distprod(;NamedTuple{keys_to_keep}(priors)...)
    return corr_prior, other_prior
end

"""
    generate_toy_data(experiment, params) -> data
    generate_toy_data(experiments::NamedTuple, params) -> NamedTuple

Generate random toy data by sampling from the experiment forward model.

Calls `experiment.forward_model(params)` to obtain the predictive
distribution and draws one sample from it.

# Arguments
- `experiment`: a single [`Newtrinos.Experiment`](@ref) or a NamedTuple of them.
- `params::NamedTuple`: parameter values at which to evaluate the forward model.

# Returns
- Single-experiment form: one sample from the forward model distribution.
- Multi-experiment form: a NamedTuple with the same keys as `experiments`,
  each entry holding one sample.
"""
function generate_toy_data(experiment::Newtrinos.Experiment, params::NamedTuple)
    dist_obj = experiment.forward_model(params)
    rand(dist_obj)
end

function generate_toy_data(experiments::NamedTuple, params::NamedTuple)
    map(experiments) do experiment
        dist_obj = experiment.forward_model(params)
        rand(dist_obj)
    end
end

"""
    generate_asimov_data(experiment, params) -> data
    generate_asimov_data(experiments::NamedTuple, params) -> NamedTuple

Generate Asimov (expected-value) data from the experiment forward model.

Evaluates `mean(forward_model(params))`. For Poisson-distributed observables
the mean is rounded to the nearest integer so that the data type matches what
a real run would produce.

# Arguments
- `experiment`: a single [`Newtrinos.Experiment`](@ref) or a NamedTuple of them.
- `params::NamedTuple`: parameter values at which to evaluate the forward model.

# Returns
- Single-experiment form: the expected-value data array (or NamedTuple of arrays).
- Multi-experiment form: a NamedTuple with the same keys as `experiments`.
"""
function generate_asimov_data(experiment::Newtrinos.Experiment, params::NamedTuple)
    dist_obj = experiment.forward_model(params)
    asimov_data_flt = mean(dist_obj)
    check_dist(d) = (d isa Distributions.Poisson) |
        (d isa Distributions.ProductDistribution && !isempty(d.dists) && first(d.dists) isa Distributions.Poisson) |
        (d isa Distributions.Product && !isempty(d.v) && first(d.v) isa Distributions.Poisson)

    if dist_obj isa ValueShapes.NamedTupleDist
        for key in keys(dist_obj)
            if check_dist(dist_obj[key])
                @info "Poisson-based model for $(key). Rounding Asimov data to nearest integer."
                @reset asimov_data_flt[key] = round.(Int, asimov_data_flt[key])
            end
        end
        return asimov_data_flt
    end
    if check_dist(dist_obj)
        @info "Poisson-based model. Rounding Asimov data to nearest integer."
        return round.(Int, asimov_data_flt)
    end

    @info "Not Poisson-based model. Returning std floating-point Asimov data."
    return asimov_data_flt
end

function generate_asimov_data(experiments::NamedTuple, params::NamedTuple)
    map(experiments) do experiment
        generate_asimov_data(experiment, params)
    end
end

# ── Optimization ────────────────────────────────────────────────────

"""
    find_mle(likelihood, prior, params; adsel=AutoPolyesterForwardDiff())
        -> (llh, log_posterior, result)

Find the Maximum Likelihood Estimator (MLE) using L-BFGS optimization via BAT.jl.

Parameters whose prior is a `ConstValueDist` are held fixed during optimization.
If the optimizer raises an `ArgumentError` (e.g. due to a degenerate starting
point), returns `(NaN, NaN, NaN-filled NamedTuple)` instead of propagating the
error.

# Arguments
- `likelihood`: a likelihood object supporting `DensityInterface.logdensityof`.
- `prior`: a `distprod`-style prior NamedTuple or distribution.
- `params::NamedTuple`: starting parameter values for the optimizer.
- `adsel`: AD backend selector (default: `AutoPolyesterForwardDiff()`).

# Returns
A 3-tuple `(llh, log_posterior, result)` where:
- `llh::Float64`: log-likelihood at the optimum.
- `log_posterior::Float64`: log-posterior at the optimum.
- `result::NamedTuple`: optimized parameter values.
"""
function find_mle(likelihood, prior, params; adsel = AutoPolyesterForwardDiff())
    try
        set_batcontext(ad = adsel)
        posterior = PosteriorMeasure(likelihood, prior)

        msg = "Running Optimization for point "
        for key in keys(prior)
            if prior[key] isa ValueShapes.ConstValueDist
                value = prior[key].value
                @reset params[key] = value
                msg *= " $(key): $(value)"
            end
        end

        @info msg
        res = bat_findmode(posterior, TransformedMaxDensity(optalg=OptimizationAlg(optalg=OptimizationLBFGSB.LBFGSB(), kwargs = (reltol=1e-7, maxiters=1000)), init = ExplicitInit([params])))

        return logdensityof(likelihood, res.result), logdensityof(posterior, res.result), res.result
    catch e
        # BAT v5's checked_logdensityof wraps a caught error in BAT.EvalException,
        # whose constructor requires an `AbstractMeasure` target; a plain `Likelihood`
        # (as produced by `likelihoodof`) doesn't qualify, so the wrapping itself
        # throws a MethodError instead of propagating the original ArgumentError
        # (see https://github.com/bat/BAT.jl, BAT.EvalException in v5.1.0).
        is_wrapped_argerror = e isa MethodError && e.f === BAT.EvalException &&
            length(e.args) >= 4 && e.args[4] isa ArgumentError
        if e isa ArgumentError || is_wrapped_argerror
            return NaN, NaN, (; (k => NaN for k in keys(params))... )
        else
            rethrow(e)
        end
    end
end

# Cache key of a fit. ContentHashes cannot serialise `Char`, which every `MvNormal` prior contains (the `uplo` field of its
# Cholesky factor, e.g. in the correlated solar-flux prior `solar_norms`): such priors are hashed with their multivariate
# normals replaced by mean and covariance. Priors without them keep their previous keys.
_hash_key(prior) = prior
function _hash_key(prior::ValueShapes.NamedTupleDist)
    any(d -> d isa Distributions.AbstractMvNormal, values(prior)) || return prior
    NamedTuple{keys(prior)}(map(d -> d isa Distributions.AbstractMvNormal ? (:MvNormal, collect(mean(d)), Matrix(cov(d))) : d, values(prior)))
end

"""
    find_mle_cached(likelihood, prior, params, cache_dir)
        -> (llh, log_posterior, result)

Like [`find_mle`](@ref) but caches results to disk using content hashing.

A hash of `(prior, params)` is computed with `ContentHashes.hash`; if a
matching `.jld2` file exists in `cache_dir` the optimization is skipped and
the cached result is returned. Otherwise the result is computed and saved.

# Arguments
- `likelihood`: a likelihood object supporting `DensityInterface.logdensityof`.
- `prior`: prior distribution (same as [`find_mle`](@ref)).
- `params::NamedTuple`: starting parameter values.
- `cache_dir::Union{String,Nothing}`: directory for cached `.jld2` files.
  Pass `nothing` to disable caching.

# Returns
A 3-tuple `(llh, log_posterior, result)` — see [`find_mle`](@ref).
"""
function find_mle_cached(likelihood, prior, params, cache_dir; adsel = AutoPolyesterForwardDiff())
    opt_result = nothing

    h = ContentHashes.hash([_hash_key(prior), params])

    if !isnothing(cache_dir)
        fname = joinpath(cache_dir, "$h.jld2")
        if isfile(fname)
            @info "using cached file $fname"
            cached = FileIO.load(fname)
            opt_result = (cached["llh"], cached["log_posterior"], cached["result"])
        end
    end

    if isnothing(opt_result)
        opt_result = find_mle(likelihood, prior, params; adsel = adsel)
    end

    if !isnothing(cache_dir)
        fname = joinpath(cache_dir, "$h.jld2")
        FileIO.save(fname, OrderedDict("llh"=>opt_result[1], "log_posterior"=>opt_result[2], "result"=>opt_result[3]))
    end

    opt_result
end

# ── Scanning & Profiling ────────────────────────────────────────────

"""
    _generate_grid(vars_to_scan, priors) -> (vars, values, mesh)

Construct the Cartesian grid used by [`generate_scanpoints`](@ref) and
[`scan`](@ref).

Grid points for each variable are placed at evenly-spaced quantiles of its
prior distribution. All combinations are formed via `IterTools.product`.

# Arguments
- `vars_to_scan::OrderedDict`: maps parameter names to grid sizes (points at evenly spaced prior quantiles) or to
  explicit vectors of grid values.
- `priors::NamedTuple`: prior distributions used to compute quantiles.

# Returns
A 3-tuple `(vars, values, mesh)` where:
- `vars`: `Vector{Symbol}` of scanned parameter names.
- `values`: vector of grid-point vectors (one per variable).
- `mesh`: Cartesian product array of grid-point tuples.

# Examples
```julia
    priors = (a=Uniform(0.0, 2.0), b=Uniform(-1.0, 1.0))
    vars_to_scan = OrderedDict(:a => 3, :b => 4)
    vars, values, mesh = Newtrinos._generate_grid(vars_to_scan, priors)
    # => mesh is a 3x4 grid of evenly spaced points from within the prior range of a and b 
```
"""
# grid of one variable: `n::Integer` points at evenly spaced quantiles of its prior, or the given values
_grid_values(n::Integer, prior) = quantile(prior, collect(range(0, 1, n)))
_grid_values(values::AbstractVector, prior) = collect(float.(values))

function _generate_grid(vars_to_scan, priors)
    vars = collect(keys(vars_to_scan))
    values = [_grid_values(vars_to_scan[var], priors[var]) for var in vars]
    mesh = collect(IterTools.product(values...))
    vars, values, mesh
end

"""
    generate_scanpoints(vars_to_scan, priors) -> (values, scanpoints)

Build a grid of fixed-parameter priors for a profile likelihood scan.

For each variable in `vars_to_scan`, grid points are placed at evenly-spaced
quantiles of its prior distribution. All combinations are formed via a
Cartesian product. At each grid point, the prior for the scanned variables
is replaced with a `ConstValueDist` fixing them to the grid values.

# Arguments
- `vars_to_scan::OrderedDict`: maps each parameter name to the desired number of
  grid points at evenly spaced prior quantiles, or to a vector of grid values.
- `priors::NamedTuple`: prior distributions for all parameters.

# Returns
A 2-tuple `(values, scanpoints)` where:
- `values`: vector of grid-point vectors (one per scanned parameter).
- `scanpoints`: array of `distprod` priors, one per grid point.
"""
function generate_scanpoints(vars_to_scan, priors)
    vars, values, mesh = _generate_grid(vars_to_scan, priors)
    scanpoints = Array{Any}(undef, size(mesh))

    function make_prior(vals)
        p = deepcopy(priors)
        for i in 1:length(vars)
            @reset p[vars[i]] = vals[i]
        end
        distprod(;p...)
    end

    for i in eachindex(mesh)
        scanpoints[i] = make_prior(mesh[i])
    end

    values, scanpoints
end

"""
    assemble_profile_results(opt_results, result_size) -> NamedTuple

Collect the 'raw' per-grid-point optimization results and structure them into flat arrays within a NamedTuple.

Stacks the `(llh, log_posterior, params)` 3-tuples returned by
[`find_mle_cached`](@ref) into a NamedTuple of arrays with shape
`result_size`.

# Arguments
- `opt_results`: iterable of `(llh, log_posterior, NamedTuple)` 3-tuples.
- `result_size`: shape of the output arrays (matching the scan grid).

# Returns
A `NamedTuple` with one array-entry per parameter (values across the grid) plus
`:llh` and `:log_posterior` arrays.

# Example
```julia
opt_results = [
    (-10.0, -12.0, (a=1.0, b=2.0)), # llh, log_posterior, params output of find_mle
    (-5.0,  -7.0,  (a=3.0, b=4.0))
]
res = Newtrinos.assemble_profile_results(opt_results, (2,))
# returns res = (a = [1.0, 3.0], b = [2.0, 4.0], llh = [-10.0, -5.0], log_posterior = [-12.0, -7.0])
```
"""
function assemble_profile_results(opt_results, result_size)
    results = Array{Any}(undef, result_size)
    llhs = Array{Float64}(undef, result_size)
    log_posteriors = Array{Float64}(undef, result_size)
    for (i, opt_result) in enumerate(opt_results)
        llhs[i] = opt_result[1]
        log_posteriors[i] = opt_result[2]
        results[i] = opt_result[3]
    end
    s = OrderedDict(key=>[x[key] for x in results] for key in keys(first(results)))
    s[:llh] = llhs
    s[:log_posterior] = log_posteriors
    NamedTuple(s)
end

# AD backend for the per-point fits of a profile scan. With the default threaded loop the threads
# are already busy with scan points, so a threaded AD backend (Polyester) inside each fit only adds
# contention; use plain ForwardDiff there. Otherwise (one thread, or a custom map_func such as pmap
# whose workers have their own threads) keep the find_mle default.
_profile_adsel(map_func) = isnothing(map_func) && Threads.nthreads() > 1 ? AutoForwardDiff() : AutoPolyesterForwardDiff()

"""
    _profile(likelihood, scanpoints, params, cache_dir; map_func=nothing, adsel=...)
        -> NamedTuple

Execute [`find_mle_cached`](@ref) at every point in `scanpoints`, collect
the results, and assemble them into a NamedTuple of result arrays with [`assemble_profile_results`](@ref).

Uses `Threads.@threads` by default. Pass a custom `map_func` (e.g. `pmap`)
to override the parallelism strategy.

# Arguments
- `likelihood`: a likelihood object supporting `DensityInterface.logdensityof`.
- `scanpoints`: array of prior objects, one per grid point.
- `params::NamedTuple`: starting values for nuisance optimization.
- `cache_dir::Union{String,Nothing}`: passed to [`find_mle_cached`](@ref).
- `map_func`: optional custom mapping function; default=`nothing` uses threaded loops.
- `adsel`: AD backend for the per-point fits; plain `AutoForwardDiff()` for the threaded loop,
  `AutoPolyesterForwardDiff()` otherwise.

# Returns
A NamedTuple of result arrays as produced by [`assemble_profile_results`](@ref).
"""
function _profile(likelihood, scanpoints, params, cache_dir; map_func=nothing, adsel=_profile_adsel(map_func), starts=[(;)])
    # one fit per start (start values override `params`), keep the one with the largest log posterior
    function do_work(i)
        # start values of parameters that are fixed at this grid point (scanned) do not matter: drop them
        free(st) = NamedTuple(k => v for (k, v) in pairs(st) if !(scanpoints[i][k] isa ValueShapes.ConstValueDist))
        sts = unique(free.(starts))
        fits = [find_mle_cached(likelihood, scanpoints[i], merge(deepcopy(params), s), cache_dir; adsel = adsel) for s in sts]
        lp = [isnan(f[2]) ? -Inf : f[2] for f in fits]
        fits[argmax(lp)]
    end

    if isnothing(map_func)
        # Default: threaded execution
        opt_results = Array{Any}(undef, size(scanpoints))
        @showprogress Threads.@threads for i in eachindex(scanpoints)
            opt_results[i] = do_work(i)
        end
    else
        # Custom map (e.g., pmap for distributed)
        work = collect(eachindex(scanpoints))
        opt_results_flat = map_func(do_work, work)
        opt_results = reshape(opt_results_flat, size(scanpoints))
    end
    assemble_profile_results(opt_results, size(scanpoints))
end

# a + f (b − a), field by field (scalars and arrays)
_lerp(a::NamedTuple, b::NamedTuple, f) = map((u, w) -> u .+ f .* (w .- u), a, b)

# An extrapolated start with every parameter outside its prior's support (e.g. a rate pushed below zero) put back to
# its value in `fallback`, so one such parameter does not discard the extrapolation of all others.
function _within_support(prior, q::NamedTuple, fallback::NamedTuple)
    NamedTuple{keys(q)}(map(keys(q)) do k
        d = prior[k]
        d isa ValueShapes.ConstValueDist && return q[k]
        isfinite(logdensityof(d, q[k])) ? q[k] : fallback[k]
    end)
end

"""
    _profile_path(likelihood, scanpoints, var, grid, params, cache_dir; adsel) -> Vector

Fit the points of a 1-D profile in `var` one after another, outward from the best fit `params` (itself the profile
point at its own value `params[var]`): first the points above it in increasing order, then those below in decreasing
order. Each fit starts from the better (in log posterior) of the previous point's result and the linear extrapolation
of the last two results along the profile path, a finite-difference estimate of dν̂/dx (implicit function theorem). The
path below the best fit continues the one above it through the best fit. Returns the `(llh, log_posterior, params)`
results in grid order. Fits that fail (NaN) are kept out of the path.
"""
function _profile_path(likelihood, scanpoints, var, grid, params, cache_dir; adsel = AutoPolyesterForwardDiff())
    x0 = params[var]
    up = sort(findall(>(x0), grid); by = i -> grid[i])
    down = sort(findall(<=(x0), grid); by = i -> -grid[i])
    logpost(x, prior) = (l = logdensityof(likelihood, x) + logdensityof(prior, x); isnan(l) ? -Inf : l)
    results = Vector{Any}(undef, length(grid))
    for branch in (up, down)
        px = [x0]; pp = Any[params]                                     # the path so far, from the best fit
        if branch === down && !isempty(up) && isfinite(results[up[1]][2])
            pushfirst!(px, grid[up[1]]); pushfirst!(pp, results[up[1]][3])
        end
        for i in branch
            x = grid[i]
            set(q) = merge(q, NamedTuple{(var,)}((x,)))
            starts = Any[("previous", set(pp[end]))]
            if length(px) >= 2
                lin = set(_lerp(pp[end-1], pp[end], (x - px[end-1]) / (px[end] - px[end-1])))
                push!(starts, ("linear", _within_support(scanpoints[i], lin, starts[1][2])))
            end
            lps = [logpost(st, scanpoints[i]) for (_, st) in starts]
            k = argmax(lps)
            @info "profile $var = $x: start from $(starts[k][1]), log posterior $(lps[k])"
            results[i] = find_mle_cached(likelihood, scanpoints[i], starts[k][2], cache_dir; adsel = adsel)
            @info "profile $var = $x: log posterior $(results[i][2]) (gain $(results[i][2] - lps[k]) from the start)"
            isfinite(results[i][2]) || continue
            push!(px, x); push!(pp, results[i][3])
        end
    end
    results
end

"""
    profile(likelihood, priors, vars_to_scan, params;
            cache_dir=nothing, map_func=nothing, adsel=...) -> NewtrinosResult

Run a profile likelihood scan over a parameter grid.

Creates grid points defined by `vars_to_scan` with [`generate_scanpoints`](@ref).
At each grid point, all nuisance parameters are optimized with [`_profile`](@ref) , i.e. via [`find_mle_cached`](@ref). 
If all non-scanned parameters have fixed (`Number`) priors, falls back to [`scan`](@ref) automatically.
Also collects meta data of the profile process and attaches it the returned object.

# Arguments
- `likelihood`: a likelihood object supporting `DensityInterface.logdensityof`.
- `priors::NamedTuple`: prior distributions for all parameters.
- `vars_to_scan::OrderedDict`: parameters to scan and grid sizes or explicit grid values.
- `params::NamedTuple`: starting values for nuisance parameter optimization.
- `cache_dir::Union{String,Nothing}`: directory for caching MLE results
  (created if absent). Pass `nothing` to disable (this is the default).
- `map_func`: custom mapping function for parallelism (e.g. `pmap` for
  distributed workers). Defaults to `Threads.@threads`.
- `adsel`: AD backend for the per-point fits. Defaults to `AutoForwardDiff()` for the threaded
  loop (the threads are busy with scan points, so a threaded AD backend would only contend), and
  to `AutoPolyesterForwardDiff()` otherwise (also for `seeding = :path`).
- `seeding`: `:independent` (default): every grid point is fitted from `params`, in parallel. `:path` (one scanned
  parameter; `params` must be the best fit): the points are fitted one after another outward from the best fit, each
  started from the linear extrapolation of the previous results along the profile (parameters it would push out of
  their prior's support keep their previous value; see [`_profile_path`](@ref)). Much
  faster for fits with many nuisance parameters, where a start far from the profile point costs hundreds of gradients.
  Not with `starts` or `map_func`.
- `starts`: start-value overrides for multi-start fits, e.g.
  `[(δCP = π/4,), (δCP = 3π/4,), (δCP = 5π/4,), (δCP = 7π/4,)]`: each grid point is fitted from every
  start (merged into `params`) and the fit with the largest log posterior is kept. Needed when a
  profiled parameter has several local optima (δCP, the θ₂₃ octant). Default: one start, `params`.

# Returns
A [`NewtrinosResult`](@ref) NewtrinosResult(axes, values, meta) 
with the scan grid axes, per-point profiling results, and meta data.
"""
function profile(likelihood, priors, vars_to_scan, params; cache_dir=nothing, map_func=nothing, adsel=nothing, starts=[(;)], seeding=:independent)
    t1 = time()
    # path seeding fits one point at a time: a threaded AD backend is free to use the threads
    adsel = something(adsel, seeding === :path ? AutoPolyesterForwardDiff() : _profile_adsel(map_func))
    # check if there is actually any variable to be profiled over, or if they are all just Numbers
    if all([isa(priors[var], Number) for var in setdiff(keys(priors), keys(vars_to_scan))])
        return scan(likelihood, priors, vars_to_scan, params)
    end

    values, scanpoints = generate_scanpoints(vars_to_scan, priors)
    if !isnothing(cache_dir)
        if isdir(cache_dir)
            @info "Reusing cache dir `$(cache_dir)`"
        else
            mkdir(cache_dir)
        end
    end
    if seeding === :path
        length(vars_to_scan) == 1 || throw(ArgumentError("seeding = :path profiles one parameter"))
        (starts == [(;)] && isnothing(map_func)) || throw(ArgumentError("seeding = :path takes no starts or map_func"))
        var = only(keys(vars_to_scan))
        res = assemble_profile_results(_profile_path(likelihood, scanpoints, var, values[1], params, cache_dir; adsel = adsel), size(scanpoints))
    elseif seeding === :independent
        res = _profile(likelihood, scanpoints, params, cache_dir; map_func=map_func, adsel=adsel, starts=starts)
    else
        throw(ArgumentError("seeding must be :independent or :path, got $seeding"))
    end
    t2 = time()
    meta = Dict("task"=> "profile", "priors"=>priors, "vars_to_scan"=>vars_to_scan, "params"=>params, "starts"=>starts, "seeding"=>seeding, "exec_time"=>t2-t1, "cache_dir"=>cache_dir)
    add_meta!(meta)
    axes = NamedTuple{tuple(keys(vars_to_scan)...)}(values)
    result = NewtrinosResult(axes=axes, values=res, meta=meta)
end

"""
    scan(likelihood, priors, vars_to_scan, params;
         gradient_map=false) -> NewtrinosResult

Run a simple likelihood scan on a parameter grid (NO nuisance optimization).

Generates grid with [`_generate_grid`](@ref) via `vars_to_scan` and then 
evaluates `logdensityof(likelihood, params)` at each grid point without
optimizing over nuisance parameters. Faster than [`profile`](@ref) but
does not account for nuisance parameter variations. 
Also collects meta data of the scan process and attaches it the returned object.

# Arguments
- `likelihood`: a likelihood object supporting `DensityInterface.logdensityof`.
- `priors::NamedTuple`: prior distributions used to place grid points at
  quantiles.
- `vars_to_scan::OrderedDict`: parameters to scan and grid sizes or explicit grid values.
- `params::NamedTuple`: nominal values; non-scanned parameters are held fixed.
- `gradient_map::Bool`: default=`false`; if `true`, also evaluates `ForwardDiff.gradient` at
  each grid point and includes per-parameter gradient arrays in the result.

# Returns
A [`NewtrinosResult`](@ref) NewtrinosResult(axes, values, meta) 
with the scan grid axes, per-point scan results, and meta data.
"""
function scan(likelihood, priors, vars_to_scan, params; gradient_map=false)
    t1 = time()
    vars, values, mesh = _generate_grid(vars_to_scan, priors)
    scanpoints = Array{Any}(undef, size(mesh))

    function make_params(vals)
        p = deepcopy(params)
        for i in 1:length(vars)
            @reset p[vars[i]] = vals[i]
        end
        return p
    end

    for i in eachindex(mesh)
        scanpoints[i] = make_params(mesh[i])
    end

    llhs = Array{Float64}(undef, size(scanpoints))
    if gradient_map
        grads = Array{Any}(undef, size(scanpoints))
    end

    @showprogress Threads.@threads for i in eachindex(scanpoints)
        p = scanpoints[i]
        llhs[i] = logdensityof(likelihood, p)
        if gradient_map
            grads[i] = ForwardDiff.gradient(x -> logdensityof(likelihood, x), p)
        end
    end

    s = OrderedDict{Symbol, Array}(key=>Fill(params[key], size(mesh)) for key in setdiff(keys(params), keys(vars_to_scan)))
    if gradient_map
        g = OrderedDict(Symbol(key, "_grad")=>[x[key] for x in grads] for key in keys(first(grads)))
        s = merge(s, g)
    end
    s[:llh] = llhs
    s[:log_posterior] = llhs
    res = NamedTuple(s)
    t2 = time()
    meta = Dict("task"=>"scan", "priors"=>priors, "vars_to_scan"=>vars_to_scan, "params"=>params, "exec_time"=>t2-t1,)
    add_meta!(meta)
    axes = NamedTuple{tuple(keys(vars_to_scan)...)}(values)
    result = NewtrinosResult(axes=axes, values=res, meta=meta)
end

# ── Results ─────────────────────────────────────────────────────────

"""
    bestfit(result::NewtrinosResult) -> NamedTuple

Extract the best-fit parameter values from a scan or profile result.

Finds the grid point with the highest `log_posterior` and returns both
the scanned parameter values (from `result.axes`) and all optimized
nuisance parameter values at that point.

# Arguments
- `result::NewtrinosResult`: output of [`scan`](@ref) or [`profile`](@ref).

# Returns
A `NamedTuple` containing all parameter values at the best-fit point,
including the scanned axis values, nuisance parameters, `llh`, and
`log_posterior`.
"""
function bestfit(result::NewtrinosResult)
    idx = argmax(result.values.log_posterior)
    bf = OrderedDict(var=>result.values[var][idx] for var in keys(result.values))
    for i in 1:length(result.axes)
        bf[keys(result.axes)[i]] = result.axes[i][idx[i]]
    end
    NamedTuple(bf)
end

"""
    add_meta!(meta::Dict)

Populate a metadata dictionary with execution environment information. When Newtrinos 
is loaded from the julia package index, it marks the git-repo information as missing.

Adds the following keys in-place:
- `"hostname"`: result of `gethostname()`.
- `"username"`: from `ENV["USER"]` or `ENV["USERNAME"]`.
- `"date"`: current date-time formatted as `"yyyy-mm-dd HH:MM:SS"`.
- `"repo"`: path to the Newtrinos.jl root.
- `"package_version"`: loaded version of the Newtrinos.jl package.
- `"commit_hash"`: current HEAD commit hash.
- `"repo_clean"`: `true` if the repository has no uncommitted changes.

Called automatically by [`profile`](@ref) and [`scan`](@ref) before
returning their [`NewtrinosResult`](@ref). 

# Arguments
- `meta::Dict`: dictionary to populate in-place.

# Returns
`nothing` (mutates `meta`).
"""
function add_meta!(meta)
    meta["hostname"] = gethostname()
    meta["username"] = get(ENV, "USER", get(ENV, "USERNAME", "unknown"))
    meta["date"] = Dates.format(now(), "yyyy-mm-dd HH:MM:SS")
    repo = dirname(dirname(pathof(Newtrinos)))
    meta["repo"] = repo
    meta["package_version"] = pkgversion(Newtrinos)
    try
        meta["commit_hash"] = LibGit2.head(repo)
        meta["repo_clean"] = !LibGit2.isdirty(LibGit2.GitRepo(repo))
    catch e    
        meta["commit_hash"] = missing
        meta["repo_clean"] = missing
    end
end

# ── Curvature ───────────────────────────────────────────────────────

# flat vector <-> NamedTuple of scalars and arrays, in the order of `p`
function _flat_layout(p::NamedTuple)
    i = 1
    ranges = map(values(p)) do x
        r = x isa Number ? i : (i:i+length(x)-1)
        i += length(x)
        r
    end
    NamedTuple{keys(p)}(ranges)
end
_unflat(v::AbstractVector, p::NamedTuple, ranges) =
    NamedTuple{keys(p)}(map((x, r) -> x isa Number ? v[r] : reshape(v[r], size(x)), values(p), values(ranges)))
_flat(p::NamedTuple) = reduce(vcat, [x isa Number ? [Float64(x)] : Float64.(vec(x)) for x in values(p)])
_flat_names(p::NamedTuple) = reduce(vcat, [x isa Number ? [string(k)] : ["$k[$j]" for j in eachindex(x)] for (k, x) in pairs(p)])

# standard deviation of each component of a prior (NaN where it has none)
function _prior_std(d, n)
    s = try sqrt.(var(d)) catch; fill(NaN, n) end
    s = s isa Number ? [s] : vec(collect(s))
    length(s) == n ? Float64.(s) : fill(NaN, n)
end

"""
    posterior_hessian(likelihood, priors, params; eps=1e-3, only=nothing, checkpoint=nothing) -> NamedTuple

Hessian of the log posterior at `params` (typically a best fit), in the parameters themselves (all scalars of all
arrays, flattened in the order of `params`). Columns are central differences of gradients: the likelihood's by
ForwardDiff (so a likelihood that supplies its own gradients through dual numbers, such as
[`reverse_likelihood`](@ref), is used as is), the prior's by ForwardDiff. The step of parameter j is
hⱼ = `eps` · (prior standard deviation), or `eps` · max(|xⱼ|, 10⁻³) without one; at a prior bound the difference is
one-sided, into the support. 2n gradients for n parameters.

`only`: names of the parameters whose columns are computed (others NaN). `checkpoint`: a JLD2 file written every ten
columns; a run with the same point and steps resumes from it.

# Returns
A NamedTuple with `names`, `x` (the point, flat), `h` (steps), `H = H_like + H_prior` (symmetrised over the computed
columns), `H_like`, `H_prior`, `gradient` (of the log posterior at `x`), `at_bound`, `asymmetry` (per column j,
maxᵢ |Hᵢⱼ − Hⱼᵢ| / √|HᵢᵢHⱼⱼ| before symmetrising: a check of the steps), and `cov`: the inverse of −H restricted to the
parameters off their bounds when it is positive definite and all columns were computed, else NaN.
"""
function posterior_hessian(likelihood, priors, params; eps = 1e-3, only = nothing, checkpoint = nothing)
    prior = distprod(; priors...)
    p = NamedTuple{keys(params)}(map(x -> x isa Number ? Float64(x) : Float64.(x), values(params)))
    ranges = _flat_layout(p)
    x0 = _flat(p); n = length(x0); names = _flat_names(p)
    unflat(v) = _unflat(v, p, ranges)
    lpri(v) = logdensityof(prior, unflat(v))
    isfinite(lpri(x0)) || throw(ArgumentError("params outside the prior support"))
    sd = reduce(vcat, [_prior_std(priors[k], length(p[k])) for k in keys(p)])
    h = [isfinite(s) && s > 0 ? eps * s : eps * max(abs(x), 1e-3) for (s, x) in zip(sd, x0)]
    e(j) = h[j] .* (1:n .== j)
    inside(v) = isfinite(lpri(v))
    at_bound = [!(inside(x0 .+ e(j)) && inside(x0 .- e(j))) for j in 1:n]

    glike(v) = ForwardDiff.gradient(u -> logdensityof(likelihood, unflat(u)), v)
    gpri(v) = ForwardDiff.gradient(lpri, v)
    g0 = glike(x0)
    cols = isnothing(only) ? collect(1:n) :
           findall(nm -> any(k -> nm == string(k) || startswith(nm, string(k) * "["), only), names)

    H_like = fill(NaN, n, n); H_prior = fill(NaN, n, n); done = falses(n)
    if !isnothing(checkpoint) && isfile(checkpoint)
        c = JLD2.load(checkpoint)
        if c["x"] == x0 && c["h"] == h
            H_like .= c["H_like"]; H_prior .= c["H_prior"]; done .= c["done"]
            @info "posterior_hessian: $(count(done)) columns from $checkpoint"
        end
    end
    todo = filter(j -> !done[j], cols)
    for (m, j) in enumerate(todo)
        a, b, w = !at_bound[j] ? (x0 .+ e(j), x0 .- e(j), 2h[j]) :
                  inside(x0 .+ e(j)) ? (x0 .+ e(j), x0, h[j]) : (x0, x0 .- e(j), h[j])
        H_like[:, j] .= ((a === x0 ? g0 : glike(a)) .- (b === x0 ? g0 : glike(b))) ./ w
        H_prior[:, j] .= (gpri(a) .- gpri(b)) ./ w
        done[j] = true
        @info "posterior_hessian: column $m/$(length(todo)) ($(names[j]))"
        !isnothing(checkpoint) && (m % 10 == 0 || m == length(todo)) &&
            JLD2.jldsave(checkpoint; x = x0, h, H_like, H_prior, done)
    end

    c = findall(done)
    H = H_like .+ H_prior
    asymmetry = fill(NaN, n)
    for j in c
        asymmetry[j] = maximum((abs(H[i, j] - H[j, i]) / sqrt(abs(H[i, i] * H[j, j])) for i in c if i != j); init = 0.0)
    end
    H[c, c] .= (H[c, c] .+ H[c, c]') ./ 2
    cov = fill(NaN, n, n)
    if all(done)
        fr = findall(.!at_bound)
        F = Symmetric(-H[fr, fr])
        isposdef(F) && (cov[fr, fr] .= inv(F))
    end
    (; names, x = x0, h, H, H_like, H_prior, gradient = g0 .+ gpri(x0), at_bound, asymmetry, cov)
end

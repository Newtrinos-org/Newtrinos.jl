# Best fit of each experiment alone, in its default setup (`configure()`, default priors), stored as
# `bestfit.toml` next to the experiment's module (`Newtrinos.module_dir`). [params] holds every parameter of the fit (the
# experiment's own, its physics modules' and the oscillation parameters); only the experiment's own parameters are read back,
# as start values by `Newtrinos.get_params(...; start = :best_fit)`.
#
# Oscillation parameters an experiment alone is not sensitive to are fixed at `FIXED_OSC` (the start values of the
# global fit, near NuFIT 6.0, normal ordering); `FREE_OSC` lists the free ones per experiment (experiments not listed:
# all free). Starts: both θ₂₃ octants if θ₂₃ is free, δCP = π/2 and 3π/2 if δCP is free, both mass orderings if Δm²₃₁ is
# free together with θ₂₃ or δCP (reactors: normal ordering only); the best fit is kept. Each fit is restarted from its
# result until the log posterior improves by less than `TOL` (find_mle stops after 1000 iterations).
#
#
# Option --dayabay-spectrum-constraint (off by default): experiments with `reactor_spectrum_pulls` other than Daya Bay
# get the Daya Bay constraint on the reactor spectrum (MvNormal from juno_207days/spectrum_pulls_cov[_25].jld2, as in
# the KamLAND and JUNO test.jl) instead of the free pulls, without which a reactor experiment alone cannot tell the
# spectrum shape from oscillations (KamLAND alone runs to tan²θ₁₂ = 1).
#
#
# Options for expensive experiments, to fit the starts in separate processes (each with threaded gradients):
#   --orderings=NO        only these mass orderings (comma-separated; default both where the ordering is fitted)
#   --start=k             fit only the k-th start and write the candidate bestfit.start<k>.toml instead of bestfit.toml
#   --merge               write bestfit.toml from the best candidate bestfit.start*.toml and remove the candidates (no fit)
#
#   julia -t N --project=<Newtrinos.jl> src/utils/generate_bestfit.jl [options] <experiment> [<experiment> ...]
using Newtrinos, Distributions, TOML, Dates, Printf, LinearAlgebra, Base.Threads, FileIO
using BAT: distprod
using ValueShapes: ConstValueDist
BLAS.set_num_threads(1)
const N = Newtrinos
const DYB_CONSTRAINT = "--dayabay-spectrum-constraint" in ARGS
const MERGE = "--merge" in ARGS
optval(name) = (i = findfirst(a -> startswith(a, "--$name="), ARGS); isnothing(i) ? nothing : split(ARGS[i], "=", limit = 2)[2])
const ORDERINGS = (o = optval("orderings"); isnothing(o) ? (:NO, :IO) : Tuple(Symbol.(split(o, ","))))
const START = (s = optval("start"); isnothing(s) ? nothing : parse(Int, s))
filter!(a -> !startswith(a, "--"), ARGS)
isempty(ARGS) && error("usage: generate.jl [options] <experiment> [<experiment> ...]")

if MERGE
    for name in ARGS
        dir = N.module_dir(getproperty(N, Symbol(name)))
        cands = filter(f -> occursin(r"^bestfit\.start\d+\.toml$", f), readdir(dir))
        isempty(cands) && (println("$name: no candidates in $dir"); continue)
        lps = [TOML.parsefile(joinpath(dir, f))["meta"]["log_posterior"] for f in cands]
        for (f, lp) in zip(cands, lps); println("$name: $f log posterior $lp"); end
        best = cands[argmax(lps)]
        cp(joinpath(dir, best), joinpath(dir, "bestfit.toml"); force = true)
        foreach(f -> rm(joinpath(dir, f)), cands)
        println("$name: bestfit.toml from $best (log posterior $(maximum(lps)))")
    end
    exit()
end

"Daya Bay constraint on the reactor spectrum pulls: (prior, start) for `n` pulls"
function dayabay_spectrum_constraint(n)
    dir = joinpath(pkgdir(N), "src/experiments/juno/juno_207days")
    f = joinpath(dir, n == 19 ? "spectrum_pulls_cov.jld2" : "spectrum_pulls_cov_$n.jld2")
    isfile(f) || error("no Daya Bay spectrum constraint for $n pulls ($f)")
    d = FileIO.load(f)
    c = UpperTriangular(d["cov"]); c += transpose(c) - Diagonal(diag(c))
    length(d["mle"]) == n || error("$f has $(length(d["mle"])) pulls, expected $n")
    MvNormal(d["mle"], Symmetric(Matrix(c))), d["mle"]
end
logmsg(s) = (println(Dates.format(now(), "HH:MM:SS "), s); flush(stdout))

const OSC_KEYS = (:θ₁₂, :θ₁₃, :θ₂₃, :δCP, :Δm²₂₁, :Δm²₃₁)
const FIXED_OSC = (θ₁₂ = asin(sqrt(0.307)), θ₁₃ = asin(sqrt(0.0220)), θ₂₃ = asin(sqrt(0.47)), δCP = 3.4,
                   Δm²₂₁ = 7.49e-5, Δm²₃₁ = 2.51e-3)
const FREE_OSC = Dict{String, Tuple}(
    # accelerator
    "t2k" => (:θ₁₃, :θ₂₃, :δCP, :Δm²₃₁), "nova" => (:θ₁₃, :θ₂₃, :δCP, :Δm²₃₁), "minos" => (:θ₂₃, :Δm²₃₁),
    # atmospheric
    "super_k" => (:θ₂₃, :δCP, :Δm²₃₁), "deepcore" => (:θ₂₃, :Δm²₃₁), "deepcore_8y" => (:θ₂₃, :Δm²₃₁),
    "ic_upgrade" => (:θ₂₃, :Δm²₃₁), "orca" => (:θ₂₃, :Δm²₃₁),
    # reactor
    "dayabay" => (:θ₁₃, :Δm²₃₁), "juno" => (:θ₁₂, :Δm²₂₁, :Δm²₃₁), "tao" => (), "kamland" => (:θ₁₂, :Δm²₂₁),
    # solar
    "sk_solar" => (:θ₁₂, :Δm²₂₁), "sno" => (:θ₁₂, :Δm²₂₁),
    "borexino_ph1_spectrum" => (:θ₁₂,), "borexino_ph2_spectrum" => (:θ₁₂,), "borexino_ph3" => (:θ₁₂,),
)
const TOL = 0.01
const MAX_ROUNDS = 10

setups = Dict(map(ARGS) do name
    x = getproperty(N, Symbol(name)).configure()
    exps = NamedTuple{(Symbol(name),)}((x,))
    pr, p = N.get_priors(exps), N.get_params(exps)
    free = get(FREE_OSC, name, OSC_KEYS)
    fixed = Tuple(k for k in OSC_KEYS if haskey(pr, k) && !(k in free))
    pr = merge(pr, NamedTuple{fixed}(map(k -> ConstValueDist(FIXED_OSC[k]), fixed)))
    p = merge(p, NamedTuple{fixed}(map(k -> FIXED_OSC[k], fixed)))
    dyb = DYB_CONSTRAINT && haskey(pr, :reactor_spectrum_pulls) && name != "dayabay"
    if dyb
        d, mle = dayabay_spectrum_constraint(length(p.reactor_spectrum_pulls))
        pr = merge(pr, (reactor_spectrum_pulls = d,)); p = merge(p, (reactor_spectrum_pulls = mle,))
    end
    name => (; x, p, pr, llh = N.generate_likelihood(exps), free = Tuple(k for k in free if haskey(pr, k)), fixed, dyb)
end)
const COMMIT = try strip(read(`git -C $(pkgdir(N)) rev-parse --short HEAD`, String)) catch; "unknown" end
"Write `<name>.toml` from the finished fits of `name`"
function write_best_fit(name, res)
    rs = filter(r -> r[1] == name && isfinite(r[3][2]), res)
    isempty(rs) && (logmsg("$name: no successful fit"); return)
    _, o, (llh, lp, bf), converged = rs[argmax([r[3][2] for r in rs])]
    own = setups[name].x.params
    isempty(own) && (logmsg("$name: no experiment parameters"); return)
    osc = Dict(string(k) => bf[k] for k in OSC_KEYS if haskey(bf, k))
    d = Dict("meta" => Dict("experiment" => name, "newtrinos_commit" => COMMIT, "date" => string(Dates.today()),
                            "log_likelihood" => llh, "log_posterior" => lp, "ordering" => string(o), "oscillation" => osc,
                            "oscillation_fixed" => string.(collect(setups[name].fixed)), "converged" => converged,
                            "dayabay_spectrum_constraint" => setups[name].dyb),
             # all parameters of the fit (own, physics and oscillation); get_params(...; start = :best_fit) reads back only the own ones
             "params" => Dict(string(k) => (bf[k] isa AbstractArray ? collect(Float64, vec(bf[k])) : Float64(bf[k])) for k in keys(bf)))
    logmsg("$name best fit: " * repr(d["params"]))          # also in the log, in case writing the file fails
    file = isnothing(START) ? "bestfit.toml" : "bestfit.start$START.toml"
    open(joinpath(N.module_dir(getproperty(N, Symbol(name))), file), "w") do io
        println(io, "# written by src/utils/generate_bestfit.jl: best fit of `$name` alone in its default setup; [params] are read by")
        println(io, "# Newtrinos.get_params(...; start = :best_fit) as start values, [meta] is for information only")
        TOML.print(io, d; sorted = true)
    end
    logmsg("$name: written $file ($(length(own)) own of $(length(keys(bf))) parameters, $o, log posterior $(round(lp, digits = 3)), converged = $converged)")
end

function starts_of(free)
    os = (:Δm²₃₁ in free && (:θ₂₃ in free || :δCP in free)) ? (:NO, :IO) : (:NO,)
    s23s = :θ₂₃ in free ? (0.45, 0.57) : (nothing,)
    ds = :δCP in free ? (π / 2, 3π / 2) : (nothing,)
    [(o, s23, d) for o in os for s23 in s23s for d in ds]
end

"Fit `name` from one start, restarted from its result until converged"
function fit(name, (o, s23, d), adsel)
    s = setups[name]
    pr, p = s.pr, s.p
    if :Δm²₃₁ in s.free
        pr = merge(pr, (Δm²₃₁ = o == :NO ? Uniform(2e-3, 3e-3) : Uniform(-3e-3, -2e-3),))
        p = merge(p, (Δm²₃₁ = o == :NO ? 2.5e-3 : -2.45e-3,))
    end
    isnothing(s23) || (p = merge(p, (θ₂₃ = asin(sqrt(s23)),)))
    isnothing(d) || (p = merge(p, (δCP = d,)))
    prior = distprod(; pr...)
    r = (NaN, -Inf, p); converged = false
    for round in 1:MAX_ROUNDS
        t = time()
        rn = N.find_mle(s.llh, prior, r[3]; adsel)
        isfinite(rn[2]) || (logmsg("$name $o: fit failed in round $round"); break)
        gain = rn[2] - r[2]
        r = rn
        logmsg(@sprintf("%s %s θ₂₃ %s δCP %s round %d: log posterior %.4f (gain %.4f, %.1f min)", name, o,
                        something(s23, "-"), isnothing(d) ? "-" : @sprintf("%.2f", d), round, r[2], gain, (time() - t) / 60))
        gain < TOL && (converged = true; break)
    end
    (name, o, r, converged)
end

for name in ARGS
    s = setups[name]
    starts = filter(st -> st[1] in ORDERINGS, starts_of(s.free))
    if !isnothing(START)
        1 <= START <= length(starts) || error("$name has $(length(starts)) starts, not $START")
        starts = starts[START:START]
        logmsg("$name: start $START only: $(starts[1])")
    end
    logmsg("$name: $(length(keys(s.x.params))) own parameters; oscillation free $(s.free), fixed $(s.fixed); $(length(starts)) start(s)" *
           (s.dyb ? "; Daya Bay spectrum constraint" : ""))
    if isempty(s.x.params)
        logmsg("$name: no experiment parameters, nothing to write"); continue
    end
    if 2 * length(starts) <= nthreads()
        # few starts: one after the other, each gradient threaded
        res = [fit(name, st, N.ADTypes.AutoPolyesterForwardDiff()) for st in starts]
    else
        res = Vector{Any}(undef, length(starts))
        @threads :greedy for i in eachindex(starts)
            res[i] = fit(name, starts[i], N.ADTypes.AutoForwardDiff())
        end
    end
    write_best_fit(name, res)
end

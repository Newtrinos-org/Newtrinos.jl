# Cross-section model exported by keystone (included by xsec.jl).
#
# keystone fits cross sections to measurements and exports the result as one HDF5 file (format
# "keystone-xsec-model", layout in keystone's docs/export.md): per cell (one atomic channel × one
# energy bin) the log cross section z = log(σ/E), σ/E in 10⁻³⁸ cm²/GeV per nucleon, with its mean,
# PCA modes and the ensemble members' values. Indices in the file are 0-based, and HDF5.jl reverses
# the dimensions, so the (K, n_cells) modes read as (n_cells, K).

using HDF5

const KEYSTONE_FORMAT = "keystone-xsec-model"
const KEYSTONE_FORMAT_VERSION = 1

"PDG codes (`100ZZZAAA0`) of the nuclei of `TARGETS`, as keystone stores them"
const NUCLEUS_PDG = Dict("n" => 2112, "H1" => 1000010010, "C12" => 1000060120, "O16" => 1000080160,
                         "Ar40" => 1000180400, "Fe56" => 1000260560)

const NU_PDG = Dict(:nue => 12, :numu => 14, :nutau => 16)

"keystone process of each process of `PROCESSES` (keystone's INEL is RES + DIS + all other inelastic)"
const KEYSTONE_PROCESS = (QE = "QES", MEC = "MEC", RES = "INEL", DIS = "INEL", COH = "INEL")

"""
    KeystoneModel

A keystone model read by [`load_keystone_model`](@ref), on an energy-only grid. Indices are 1-based.

# Fields
- `edges`: energy bin edges (GeV).
- `cells`: `(nu_pdg, target_pdg, current, process, energy_bin) => cell`, e.g.
  `(14, 1000080160, "CC", "QES", 3)`; `current` is `"CC"`/`"NC"`, `process` `"QES"`/`"MEC"`/`"INEL"`.
  Masked cells (outside a channel's energy range, or predicted by fewer than two members) are absent.
- `mean`: mean of `z = log(σ/E)` per cell (σ/E in 10⁻³⁸ cm²/GeV per nucleon).
- `modes`: `n_cells × K` PCA modes `L_k = √λ_k u_k` of the covariance of `z`.
- `eigenvalues`: all eigenvalues of that covariance, descending.
- `member_labels`, `member_z`: the ensemble members and their `z` (`n_cells × G`, NaN where a
  member does not predict a cell).
- `state`: `:posterior` or `:prior`, the state `mean`, `modes` and `eigenvalues` were read from.
- `metadata`: the file's root attributes.
"""
struct KeystoneModel
    edges::Vector{Float64}
    cells::Dict{Tuple{Int, Int, String, String, Int}, Int}
    mean::Vector{Float64}
    modes::Matrix{Float64}
    eigenvalues::Vector{Float64}
    member_labels::Vector{String}
    member_z::Matrix{Float64}
    state::Symbol
    metadata::Dict{String, Any}
end

"""
    load_keystone_model(path; state = :posterior) -> KeystoneModel

Read a model exported by keystone (`keystone.export_model`). `state` selects the `:posterior` (the
model constrained by the measurements) or the `:prior` (the ensemble with its prior uncertainty).
Throws an `ArgumentError` for files of another format or version, and for kinematic grids.
"""
function load_keystone_model(path::AbstractString; state::Symbol = :posterior)
    state in (:prior, :posterior) || throw(ArgumentError("state must be :prior or :posterior, got $state"))
    h5open(path) do f
        attrs = attributes(f)
        fmt = haskey(attrs, "format") ? read_attribute(f, "format") : nothing
        version = haskey(attrs, "format_version") ? read_attribute(f, "format_version") : nothing
        (fmt == KEYSTONE_FORMAT && version == KEYSTONE_FORMAT_VERSION) || throw(ArgumentError(
            "$path is not a $KEYSTONE_FORMAT file of version $KEYSTONE_FORMAT_VERSION (format = $fmt, format_version = $version)"))
        axes = read(f, "grid/axis_names")
        # TODO: kinematic grids (e.g. energy, xi, w_lc) need the event's xi and w_lc from the true lepton
        # (keystone docs/export.md, "Finding an event's cell"); only the energy lookup is implemented.
        axes == ["energy"] || throw(ArgumentError("only energy-only keystone grids are supported; $path has axes $axes"))
        nu = read(f, "grid/channels/nu_pdg")
        tg = read(f, "grid/channels/target_pdg")
        cur = read(f, "grid/channels/current")
        proc = read(f, "grid/channels/process")
        chan = read(f, "cells/channel") .+ 1
        bin = read(f, "cells/axis_index/energy") .+ 1
        cells = Dict((Int(nu[c]), Int(tg[c]), cur[c], proc[c], Int(b)) => j for (j, (c, b)) in enumerate(zip(chan, bin)))
        s = string(state)
        KeystoneModel(
            read(f, "grid/edges/energy"),
            cells,
            read(f, "$s/mean"),
            read(f, "$s/modes"),
            read(f, "$s/eigenvalues"),
            read(f, "members/labels"),
            read(f, "members/z"),
            state,
            Dict{String, Any}(k => read_attribute(f, k) for k in keys(attrs)),
        )
    end
end

# energy bin of E (python searchsorted(side="right") - 1, 1-based); the upper edge belongs to the last bin
function energy_bin(edges, E)
    b = searchsortedlast(edges, E)
    b == length(edges) && E == edges[end] && return b - 1
    1 <= b < length(edges) ? b : nothing
end

keystone_process(p::Symbol) = p in PROCESSES ? KEYSTONE_PROCESS[p] : string(p)
keystone_process(p::AbstractString) = String(p)

"""
    cell_index(m::KeystoneModel, nu_pdg, target_pdg, current, process, E) -> Union{Int, Nothing}

Cell of an event with neutrino `nu_pdg`, nucleus `target_pdg` (`100ZZZAAA0`), `current` (`:CC`/`:NC`),
`process` (keystone's `"QES"`/`"MEC"`/`"INEL"`, or one of `PROCESSES`: RES, DIS and COH map to INEL)
and true neutrino energy `E` (GeV); `nothing` where the model has no value.
"""
function cell_index(m::KeystoneModel, nu_pdg::Integer, target_pdg::Integer, current, process, E::Real)
    b = energy_bin(m.edges, E)
    isnothing(b) && return nothing
    get(m.cells, (Int(nu_pdg), Int(target_pdg), string(current), keystone_process(process), b), nothing)
end

"""
    log_xsec(m::KeystoneModel, θ) -> Vector

`z(θ) = μ + Σ_k θ_k L_k` for all cells, with `θ` the `K` mode parameters (standard normal).
"""
log_xsec(m::KeystoneModel, θ::AbstractVector) = m.mean .+ m.modes * θ

"""
Ensemble members of keystone's standard export for the base generators of the experiments' simulations
(see [`KeystoneXsec`](@ref)).
"""
const KEYSTONE_MEMBERS = Dict{Symbol, String}(
    :NEUT5_4_0 => "NEUT 5.4.2",              # Super-K, T2K (NEUT 5.4.0 is not in the ensemble)
    :GENIE2_12 => "GENIE 2.12.8",            # DeepCore, IceCube Upgrade
    :G18_02a_00_000 => "GENIE G18_02a",      # ORCA
    :G18_10a_02_11a => "GENIE G18_10a 11a",  # NOvA
)

"""
Members whose cross sections stand in for nuclei another member has no file for (see [`KeystoneXsec`](@ref)).
GENIE G18_10a has no H1; AR23 (built on G18_10a) has, and on free nucleons it matches G18_10a_02_11a
to a few % above 0.5 GeV.
"""
const KEYSTONE_NUCLEUS_PROXIES = Dict{String, String}(
    "GENIE G18_10a 11a" => "GENIE AR23",
    "GENIE G18_10a 11b" => "GENIE AR23",
)

"""
    member_sigma(m::KeystoneModel, g; proxies = Dict()) -> σ(nu_pdg, target_pdg, current, kprocess, bin)

σ/E per nucleon of member `g` in a cell of the model, from the keystone file only: the member's value;
for a nucleus the member has no file for, the proxy member's value (`proxies[label]`); for a ντ/ν̄τ it
has no file for, its νμ/ν̄μ value times the ντ/νμ ratio averaged (in log) over the members that predict
both; 0 where the member has the file but no value (no such events); `nothing` if none of these applies.
"""
function member_sigma(m::KeystoneModel, g::Integer; proxies = Dict{String, String}())
    has_file(g′) = Set((k[1], k[2]) for (k, c) in m.cells if isfinite(m.member_z[c, g′]))
    files = has_file(g)
    p = get(proxies, m.member_labels[g], nothing)
    gp = isnothing(p) ? nothing : findfirst(==(p), m.member_labels)
    !isnothing(p) && isnothing(gp) && throw(ArgumentError("nucleus proxy $p of $(m.member_labels[g]) is not a member"))
    pfiles = isnothing(gp) ? Set{Tuple{Int, Int}}() : has_file(gp)
    zval(g′, key) = (c = get(m.cells, key, nothing); isnothing(c) ? NaN : m.member_z[c, g′])
    function ratio_τμ(key)
        nu, tg, cur, kp, b = key
        kμ = (sign(nu) * NU_PDG[:numu], tg, cur, kp, b)
        d = [zval(g′, key) - zval(g′, kμ) for g′ in eachindex(m.member_labels)]
        d = filter(isfinite, d)
        isempty(d) ? nothing : exp(sum(d) / length(d))
    end
    function σ(nu, tg, cur, kp, b)
        key = (nu, tg, cur, kp, b)
        z = zval(g, key)
        isfinite(z) && return exp(z)
        (nu, tg) in files && return 0.0
        if abs(nu) == NU_PDG[:nutau] && (sign(nu) * NU_PDG[:numu], tg) in files
            r = ratio_τμ(key)
            sμ = σ(sign(nu) * NU_PDG[:numu], tg, cur, kp, b)
            return isnothing(r) || isnothing(sμ) ? nothing : sμ * r
        end
        if !isnothing(gp) && (nu, tg) in pfiles
            zp = zval(gp, key)
            return isfinite(zp) ? exp(zp) : 0.0
        end
        nothing
    end
end

"""
    KeystoneXsec <: XsecModel

Cross-section model exported by keystone: every experiment is reweighted from its simulation's
cross sections (`generator`) to the keystone model, whose uncertainty is floated with the parameters
`keystone_pc1 … keystone_pcK` (standard normal, `z = μ + Σ_k θ_k L_k`; K as stored in the file). It
has the interface of [`CorrelatedXsec`](@ref), so an experiment switches to it in its physics
configuration only:

```julia
xsec = Newtrinos.xsec.configure(Newtrinos.xsec.KeystoneXsec("model.h5";
    members = Dict(:G18_10a_02_11a => "GENIE G18_10a 11a")))
physics = (; osc, atm_flux, earth_layers, xsec)   # e.g. Newtrinos.deepcore.configure(physics)
```

The weight of an event in cell `j` is `exp(z_j(θ)) / σ_gen,j`:
- if the experiment's `generator` is an ensemble member (its label equals `string(generator)`, or
  `members` maps the generator to the label), `σ_gen,j = exp(members/z[j])`;
- otherwise `σ_gen` is [`generator_sigma`](@ref) at the geometric centre of the energy bin.

By default (`KEYSTONE_MEMBERS`) the base generators of the experiments' simulations are their members:
`:NEUT5_4_0` (Super-K, T2K) → `"NEUT 5.4.2"` (NEUT 5.4.0 is not in the ensemble), `:GENIE2_12` (DeepCore,
IceCube Upgrade) → `"GENIE 2.12.8"`, `:G18_02a_00_000` (ORCA) → `"GENIE G18_02a"`, `:G18_10a_02_11a`
(NOvA) → `"GENIE G18_10a 11a"`. With a member, everything comes from the keystone file; where the member
has no value for a cell of the model:
- a nucleus the member has no file for (GENIE G18_10a has no H1) is taken from the member
  `nucleus_proxies[label]` (default `KEYSTONE_NUCLEUS_PROXIES`: GENIE AR23, built on G18_10a);
- a ντ/ν̄τ the member has no file for (NEUT 5.4.2) is the member's νμ/ν̄μ times the ντ/νμ ratio
  averaged (in log) over the members that predict both;
- otherwise the member predicts no such events there (no MEC in GENIE 2.12.8, none above ~5 GeV in
  NEUT 5.4.2, no NC MEC in NEUT, bins below threshold): `σ_gen = 0`, the keystone cross section of the
  cell goes to the events the member has. MEC goes to the QE events, as for a table generator without
  MEC; for NC all processes share one weight anyway. Where the member has no event of the selection in a
  bin, the weight is 1.

Composite targets (see `TARGETS`) sum the nuclei per nucleon, `Σᵢ nᵢ Aᵢ σᵢ / Σᵢ nᵢ Aᵢ`. A cell the
file does not have (a masked cell: mostly below a threshold or a forbidden channel such as νp CCQE)
adds nothing to the sum, and neither does a cell the member generator does not predict. Where no
cell is left (e.g. energies outside the grid), the weight is 1. keystone's INEL is RES + DIS + COH, so
these processes are reweighted together, with the ratio of their sums: an event of any of them gets the
same weight, for a member and for a generator from the table alike.

# Fields
- `file::String`: the exported model (`keystone.export_model`).
- `state::Symbol = :posterior`: `:posterior` or `:prior`.
- `members::Dict{Symbol, String} = KEYSTONE_MEMBERS`: Newtrinos generator names → keystone member labels.
- `nucleus_proxies::Dict{String, String} = KEYSTONE_NUCLEUS_PROXIES`: member → member whose cross
  sections stand in for nuclei the first has no file for.
- `variance_fraction::Union{Nothing, Float64} = nothing`: keep only the leading modes that explain at
  least this fraction of the total variance of `z` (from the stored eigenvalues, e.g. `0.99`). `nothing`
  keeps all stored modes. The file only has the modes of its own cutoff (`variance_fraction` attribute,
  99.9 % in the standard export), so a larger fraction than that is an error.
"""
@kwdef struct KeystoneXsec <: XsecModel
    file::String
    state::Symbol = :posterior
    members::Dict{Symbol, String} = copy(KEYSTONE_MEMBERS)
    nucleus_proxies::Dict{String, String} = copy(KEYSTONE_NUCLEUS_PROXIES)
    variance_fraction::Union{Nothing, Float64} = nothing
end

KeystoneXsec(file::AbstractString; kwargs...) = KeystoneXsec(; file = String(file), kwargs...)

keystone_pc_names(K::Integer) = Tuple(Symbol("keystone_pc$k") for k in 1:K)
# the principal-component coefficients `pcs` of `params`, of one type known at compile time (a lookup by a run-time
# symbol, `getproperty(params, pcs[k])`, is not inferred, and every weight evaluation would dispatch at run time)
_pc_values(params::NamedTuple, ::Val{pcs}) where {pcs} = promote(Tuple(NamedTuple{pcs}(params))...)

# w[i] = (Σ_t coef[i, t] ez[idx[i, t]]) / den[i] (+ 1 if unweighted) in one pass: the same sums in the same order as
# `sum(view(coef, :, t) .* view(ez, view(idx, :, t)) for t in 1:M) .* inv_den .+ unweighted`, without its M temporary
# arrays (with dual numbers, most of ORCA's gradient time)
function _keystone_combine(coef, ez, idx, inv_den, unweighted)
    n, M = size(coef)
    out = Vector{promote_type(eltype(coef), eltype(ez))}(undef, n)
    @inbounds for i in 1:n
        acc = coef[i, 1] * ez[idx[i, 1]]
        for t in 2:M
            acc += coef[i, t] * ez[idx[i, t]]
        end
        out[i] = acc * inv_den[i] + unweighted[i]
    end
    out
end
"""
    n_modes(cfg::KeystoneXsec, m::KeystoneModel) -> Int

Number of modes kept: all stored ones, or the fewest whose eigenvalues sum to at least
`cfg.variance_fraction` of the total variance.
"""
function n_modes(cfg::KeystoneXsec, m::KeystoneModel)
    K = size(m.modes, 2)
    f = cfg.variance_fraction
    isnothing(f) && return K
    0 < f <= 1 || throw(ArgumentError("variance_fraction must be in (0, 1], got $f"))
    λ = max.(m.eigenvalues, 0.0)
    kept = findfirst(>=(f), cumsum(λ) ./ sum(λ))
    if isnothing(kept) || kept > K
        throw(ArgumentError("variance_fraction = $f needs more modes than the $K stored in $(cfg.file) " *
            "(they explain $(round(sum(λ[1:K]) / sum(λ); digits = 5)) of the variance)"))
    end
    kept
end

keystone_pc_names(cfg::KeystoneXsec) = keystone_pc_names(n_modes(cfg, load_keystone_model(cfg.file; state = cfg.state)))

function get_params(cfg::KeystoneXsec)
    pcs = keystone_pc_names(cfg)
    NamedTuple{pcs}(ntuple(_ -> 0.0, length(pcs)))
end

function get_priors(cfg::KeystoneXsec)
    pcs = keystone_pc_names(cfg)
    NamedTuple{pcs}(ntuple(_ -> Normal(0, 1), length(pcs)))
end

function get_scale(cfg::KeystoneXsec)
    function scale(args...)
        throw(ArgumentError("KeystoneXsec has no scalar `scale`; use `weights` (see Newtrinos.xsec.weights)"))
    end
end

"""
    get_weights(cfg::KeystoneXsec) -> weights(E; flavour, anti, current, target, generator, process = :all)

As for [`CorrelatedXsec`](@ref): `weights(...)` returns `params -> w`, a vector over `E`. `process` is
`:all`, one process or a tuple of processes of `PROCESSES`, or one process per entry of `E`; it is
ignored for NC. If the generator has no MEC, the keystone MEC cross section goes to the QE events.
For a member, cells it has no value for are filled as described in [`KeystoneXsec`](@ref).
"""
function get_weights(cfg::KeystoneXsec)
    m = load_keystone_model(cfg.file; state = cfg.state)
    pcs = keystone_pc_names(n_modes(cfg, m))
    @info "KeystoneXsec configured" file=cfg.file state=cfg.state n_cells=length(m.mean) n_modes=length(pcs) members=m.member_labels
    centres = sqrt.(m.edges[1:end-1] .* m.edges[2:end])
    tabE = load_table().E

    function weights(E; flavour::Symbol, anti::Bool, current::Symbol, target::Symbol, generator::Symbol, process = :all)
        Ev = collect(Float64, vec(E))
        n = length(Ev)
        process = process isa AbstractArray ? vec(process) : process
        process isa AbstractArray && length(process) != n && throw(DimensionMismatch("one process per energy expected"))
        haskey(TARGETS, target) || throw(ArgumentError("unknown target $target; available: $(collect(keys(TARGETS)))"))
        nu = (anti ? -1 : 1) * NU_PDG[flavour]
        comp = TARGETS[target]
        nucleons = sum(mult * NUCLEUS_A[nuc] for (nuc, mult) in comp)
        g = findfirst(==(get(cfg.members, generator, string(generator))), m.member_labels)
        # σ_gen of a generator that is not a member, per process at the bin centres
        gen = if isnothing(g)
            s = generator_sigma(generator, target, flavour, anti, current)
            map(v -> at_energies(tabE, v, centres), s)
        end
        no_mec = !isnothing(gen) && current === :CC && all(iszero, gen.MEC)
        σm = isnothing(g) ? nothing : member_sigma(m, g; proxies = cfg.nucleus_proxies)

        # (terms, σ_gen) of one energy bin and process selection; terms are (cell, nucleon share)
        function bin_terms(b, sel)
            ps = current === :NC ? PROCESSES : sel === :all ? PROCESSES : sel isa Symbol ? (sel,) : Tuple(sel)
            all(in(PROCESSES), ps) || throw(ArgumentError("unknown process in $sel; available: $PROCESSES"))
            kps = unique(KEYSTONE_PROCESS[p] for p in ps)
            no_mec && "QES" in kps && !("MEC" in kps) && push!(kps, "MEC")
            # a member without MEC in this bin (σ = 0 in all its MEC cells): the keystone MEC goes to the QE events
            if !isnothing(g) && current === :CC && "QES" in kps && !("MEC" in kps)
                mec = [σm(nu, get(NUCLEUS_PDG, nuc, 0), "CC", "MEC", b) for (nuc, _) in comp
                       if haskey(m.cells, (nu, get(NUCLEUS_PDG, nuc, 0), "CC", "MEC", b))]
                !isempty(mec) && all(x -> x == 0.0, mec) && push!(kps, "MEC")
            end
            terms = Tuple{Int, Float64}[]
            den = 0.0
            for (nuc, mult) in comp, kp in kps
                cell = get(m.cells, (nu, get(NUCLEUS_PDG, nuc, 0), string(current), kp, b), nothing)
                isnothing(cell) && continue
                f = mult * NUCLEUS_A[nuc] / nucleons
                if !isnothing(g)
                    σg = σm(nu, get(NUCLEUS_PDG, nuc, 0), string(current), kp, b)
                    isnothing(σg) && continue
                    den += f * σg
                end
                push!(terms, (cell, f))
            end
            if !isnothing(gen)
                # all generator processes of the keystone processes in the numerator (INEL = RES + DIS + COH)
                den = current === :NC ? gen.NC[b] : sum(getfield(gen, p)[b] for p in PROCESSES if KEYSTONE_PROCESS[p] in kps)
            end
            # no keystone or generator value: weight 1
            isempty(terms) || !(den > 0) ? (Tuple{Int, Float64}[], 0.0) : (terms, den)
        end

        memo = Dict{Any, Tuple{Vector{Tuple{Int, Float64}}, Float64}}()
        per_point = map(1:n) do i
            b = energy_bin(m.edges, Ev[i])
            isnothing(b) && return (Tuple{Int, Float64}[], 0.0)
            sel = process isa AbstractVector ? process[i] : process
            get!(() -> bin_terms(b, sel), memo, (b, sel))
        end

        M = maximum(t -> length(t[1]), per_point; init = 0)
        M == 0 && return params -> ones(n)
        used = unique(c for (terms, _) in per_point for (c, _) in terms)
        local_index = Dict(c => j for (j, c) in enumerate(used))
        idx = ones(Int, n, M)
        coef = zeros(n, M)
        for i in 1:n, (t, (c, f)) in enumerate(per_point[i][1])
            idx[i, t] = local_index[c]
            coef[i, t] = f
        end
        dens = [d for (_, d) in per_point]
        inv_den = ifelse.(dens .> 0, 1 ./ max.(dens, 1e-300), 0.0)
        unweighted = Float64.(dens .== 0)
        μ = m.mean[used]
        L = [m.modes[used, k] for k in eachindex(pcs)]
        sel = Val(pcs)

        return function (params)
            c = _pc_values(params, sel)
            z = μ .+ sum((c[k] .* L[k] for k in eachindex(L)); init = zero(μ))
            ez = exp.(z)
            _keystone_combine(coef, ez, idx, inv_den, unweighted)
        end
    end
end

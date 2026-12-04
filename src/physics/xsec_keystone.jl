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

Composite targets (see `TARGETS`) sum the nuclei per nucleon, `Σᵢ nᵢ Aᵢ σᵢ / Σᵢ nᵢ Aᵢ`. A cell the
file does not have (a masked cell: mostly below a threshold or a forbidden channel such as νp CCQE)
adds nothing to the sum, and neither does a cell the member generator does not predict. Where no
cell is left (e.g. energies outside the grid), the weight is 1. keystone's INEL is RES + DIS + COH, so
these processes are reweighted together, with the ratio of their sums: an event of any of them gets the
same weight, for a member and for a generator from the table alike.

# Fields
- `file::String`: the exported model (`keystone.export_model`).
- `state::Symbol = :posterior`: `:posterior` or `:prior`.
- `members::Dict{Symbol, String}`: Newtrinos generator names → keystone member labels.
- `variance_fraction::Union{Nothing, Float64} = nothing`: keep only the leading modes that explain at
  least this fraction of the total variance of `z` (from the stored eigenvalues, e.g. `0.99`). `nothing`
  keeps all stored modes. The file only has the modes of its own cutoff (`variance_fraction` attribute,
  99.9 % in the standard export), so a larger fraction than that is an error.
"""
@kwdef struct KeystoneXsec <: XsecModel
    file::String
    state::Symbol = :posterior
    members::Dict{Symbol, String} = Dict{Symbol, String}()
    variance_fraction::Union{Nothing, Float64} = nothing
end

KeystoneXsec(file::AbstractString; kwargs...) = KeystoneXsec(; file = String(file), kwargs...)

keystone_pc_names(K::Integer) = Tuple(Symbol("keystone_pc$k") for k in 1:K)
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

        # (terms, σ_gen) of one energy bin and process selection; terms are (cell, nucleon share)
        function bin_terms(b, sel)
            ps = current === :NC ? PROCESSES : sel === :all ? PROCESSES : sel isa Symbol ? (sel,) : Tuple(sel)
            all(in(PROCESSES), ps) || throw(ArgumentError("unknown process in $sel; available: $PROCESSES"))
            kps = unique(KEYSTONE_PROCESS[p] for p in ps)
            no_mec && "QES" in kps && !("MEC" in kps) && push!(kps, "MEC")
            terms = Tuple{Int, Float64}[]
            den = 0.0
            for (nuc, mult) in comp, kp in kps
                cell = get(m.cells, (nu, get(NUCLEUS_PDG, nuc, 0), string(current), kp, b), nothing)
                isnothing(cell) && continue
                f = mult * NUCLEUS_A[nuc] / nucleons
                if !isnothing(g)
                    zg = m.member_z[cell, g]
                    isnan(zg) && continue
                    den += f * exp(zg)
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

        return function (params)
            z = μ .+ sum((getproperty(params, pcs[k]) .* L[k] for k in eachindex(L)); init = zero(μ))
            ez = exp.(z)
            sum(view(coef, :, t) .* view(ez, view(idx, :, t)) for t in 1:M) .* inv_den .+ unweighted
        end
    end
end

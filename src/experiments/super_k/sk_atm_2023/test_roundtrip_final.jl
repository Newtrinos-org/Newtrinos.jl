using Pkg
Pkg.activate(joinpath(@__DIR__, "../../../.."))

using Newtrinos
using Accessors
using Printf

const DATADIR = @__DIR__

# The released NO/IO MC uses the θ13-constrained best fits (data release v2 README,
# chi2/sk_2023_q13-constrained_{no,io}.txt): NO Δm²₃₂ = 2.4e-3, IO |Δm²₃₁| = 2.4e-3 eV²,
# sin²θ₂₃ = 0.45, δCP = 4.5379, sin²θ₁₃ = 0.022 in both orderings.
function sk_no_bestfit(p)
    @reset p.Δm²₃₁ = 2.4e-3 + p.Δm²₂₁
    @reset p.θ₂₃ = asin(sqrt(0.45))
    @reset p.θ₁₃ = asin(sqrt(0.022))
    @reset p.δCP = 4.5379
    p
end
function sk_io_bestfit(p)
    @reset p.Δm²₃₁ = -2.4e-3
    @reset p.θ₂₃ = asin(sqrt(0.45))
    @reset p.θ₁₃ = asin(sqrt(0.022))
    @reset p.δCP = 4.5379
    p
end

function load_mc(ordering)
    dir = ordering == :NO ? "normal" : ordering == :IO ? "inverted" : "unoscillated"
    suffix = ordering == :NO ? "NO" : ordering == :IO ? "IO" : "NoOsc"
    (
        nue     = Newtrinos.super_k.read_sk_file(joinpath(DATADIR, "bins", dir, "sk_2023_MCNue$(suffix).txt")),
        numu    = Newtrinos.super_k.read_sk_file(joinpath(DATADIR, "bins", dir, "sk_2023_MCNumu$(suffix).txt")),
        nutau   = Newtrinos.super_k.read_sk_file(joinpath(DATADIR, "bins", dir, "sk_2023_MCNutau$(suffix).txt")),
        nuebar  = Newtrinos.super_k.read_sk_file(joinpath(DATADIR, "bins", dir, "sk_2023_MCNueBar$(suffix).txt")),
        numubar = Newtrinos.super_k.read_sk_file(joinpath(DATADIR, "bins", dir, "sk_2023_MCNumuBar$(suffix).txt")),
        nunc    = Newtrinos.super_k.read_sk_file(joinpath(DATADIR, "bins", dir, "sk_2023_MCNC$(suffix).txt")),
    )
end

mc_total(mc) = mc.nue.Counts .+ mc.numu.Counts .+ mc.nutau.Counts .+
               mc.nuebar.Counts .+ mc.numubar.Counts .+ mc.nunc.Counts

function pearson_chi2(obs, exp; threshold=0.01)
    mask = exp .> threshold
    sum((obs[mask] .- exp[mask]).^2 ./ exp[mask])
end

# ======================================================================

println("="^70)
println("NO->IO Roundtrip Test")
println("="^70)

# Load NO and IO MC templates from data release
mc_no = load_mc(:NO)
mc_io = load_mc(:IO)
total_io = mc_total(mc_io)
total_no = mc_total(mc_no)
chi2_direct = pearson_chi2(total_no, total_io)

println(@sprintf "\nDirect NO vs IO chi2 = %.3f\n" chi2_direct)

# Configure Super-K with defaults
println("Configuring Super-K...")
sk = Newtrinos.super_k.configure()

params = Newtrinos.get_params((super_k=sk,))
no_params = sk_no_bestfit(params)
io_params = sk_io_bestfit(params)

# Reweight NO MC to IO using calc_weights ratio
println("Computing weights...")
nw = Newtrinos.super_k.calc_weights(no_params, sk.assets, sk.physics)
w  = Newtrinos.super_k.calc_weights(io_params, sk.assets, sk.physics)
rw = map((mc, wi, nwi) -> mc.Counts .* Newtrinos.super_k.safe_div.(wi, nwi), mc_no, w, nw)
total_rw = reduce(+, values(rw))

chi2 = pearson_chi2(total_io, total_rw)
println(@sprintf "\nReweighted NO→IO chi2 = %.3f  (ratio to direct: %.2f)\n" chi2 chi2/chi2_direct)

io_mc = (nue=mc_io.nue.Counts, numu=mc_io.numu.Counts, nutau=mc_io.nutau.Counts,
         nuebar=mc_io.nuebar.Counts, numubar=mc_io.numubar.Counts, nunc=mc_io.nunc.Counts)

# Per-flavor breakdown
for key in keys(rw)
    pred = rw[key]; tgt = io_mc[key]
    active = tgt .> 0.01
    chi2_f = sum((pred[active] .- tgt[active]).^2 ./ tgt[active])
    println(@sprintf "  %8s: chi2=%7.3f  frac=%+.6f" key chi2_f (sum(pred)-sum(tgt))/max(sum(tgt),0.01))
end

# Sample groups
println()
bininfo = sk.assets.bininfo
broad_groups = Dict{String, Vector{Int}}()
for (i, s) in enumerate(bininfo.Sample)
    parts = split(s, "_")
    b = length(parts) >= 3 ? join(parts[1:min(3,end)], "_") : s
    if !haskey(broad_groups, b); broad_groups[b] = Int[]; end
    push!(broad_groups[b], i)
end
for (group, idx) in sort(collect(broad_groups), by=x->x[2][1])
    tgt = total_io[idx]; rew = total_rw[idx]
    chi2_g = sum((rew .- tgt).^2 ./ max.(tgt, 0.01))
    println(@sprintf "  %-40s  chi2=%8.3f  frac=%+9.6f" group chi2_g (sum(rew)-sum(tgt))/max(sum(tgt),0.01))
end

# ======================================================================
println()
println("="^70)
println("IO->NO Roundtrip Test")
println("="^70)

# Reweight IO MC to NO using calc_weights ratio
# nw (NO bestfit weights) and w (IO bestfit weights) already computed above
println("Reweighting IO→NO...")
rw_io2no = map((mc, wi, nwi) -> mc.Counts .* Newtrinos.super_k.safe_div.(wi, nwi), mc_io, nw, w)
total_rw_io2no = reduce(+, values(rw_io2no))

chi2_io2no = pearson_chi2(total_no, total_rw_io2no)
println(@sprintf "\nReweighted IO→NO chi2 = %.3f  (ratio to direct: %.2f)\n" chi2_io2no chi2_io2no/chi2_direct)

no_mc = (nue=mc_no.nue.Counts, numu=mc_no.numu.Counts, nutau=mc_no.nutau.Counts,
         nuebar=mc_no.nuebar.Counts, numubar=mc_no.numubar.Counts, nunc=mc_no.nunc.Counts)

for key in keys(rw_io2no)
    pred = rw_io2no[key]; tgt = no_mc[key]
    active = tgt .> 0.01
    chi2_f = sum((pred[active] .- tgt[active]).^2 ./ tgt[active])
    println(@sprintf "  %8s: chi2=%7.3f  frac=%+.6f" key chi2_f (sum(pred)-sum(tgt))/max(sum(tgt),0.01))
end

println()
for (group, idx) in sort(collect(broad_groups), by=x->x[2][1])
    tgt = total_no[idx]; rew = total_rw_io2no[idx]
    chi2_g = sum((rew .- tgt).^2 ./ max.(tgt, 0.01))
    println(@sprintf "  %-40s  chi2=%8.3f  frac=%+9.6f" group chi2_g (sum(rew)-sum(tgt))/max(sum(tgt),0.01))
end

# ======================================================================
println()
println("="^60)
println(@sprintf "Direct NO vs IO chi2  = %.3f" chi2_direct)
println(@sprintf "NO→IO reweighted chi2 = %.3f  (ratio: %.2f)" chi2 chi2/chi2_direct)
println(@sprintf "IO→NO reweighted chi2 = %.3f  (ratio: %.2f)" chi2_io2no chi2_io2no/chi2_direct)

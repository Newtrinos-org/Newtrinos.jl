using Test
using Newtrinos
using HDF5
using Distributions
using ForwardDiff

const C12 = 1000060120
const H1 = 1000010010

# A file in keystone's export layout (keystone docs/export.md). HDF5.jl writes Julia arrays with the
# dimensions reversed, so the (n_cells, K) and (n_cells, G) arrays here are (K, n_cells) and
# (G, n_cells) in the file, as keystone writes them. Indices in the file are 0-based.
function write_keystone_file(path; format = "keystone-xsec-model", version = 1, axes = ["energy"],
                             mean, modes, member_z, labels = ["A", "B"])
    # channels (0-based rows): ν_μ C12 CC QES, ν_μ C12 CC INEL, ν_μ H1 CC QES, ν_μ C12 CC MEC
    channel = Int32[0, 0, 1, 1, 2, 2, 3]       # MEC is masked in the second bin
    bin = Int32[0, 1, 0, 1, 0, 1, 0]
    h5open(path, "w") do f
        write_attribute(f, "format", format)
        write_attribute(f, "format_version", version)
        for g in ("grid", "grid/channels", "grid/edges", "cells", "cells/axis_index", "members", "prior", "posterior")
            create_group(f, g)
        end
        f["grid/axis_names"] = axes
        f["grid/edges/energy"] = [1.0, 2.0, 4.0]
        f["grid/channels/nu_pdg"] = Int32[14, 14, 14, 14]
        f["grid/channels/target_pdg"] = Int32[C12, C12, H1, C12]
        f["grid/channels/current"] = ["CC", "CC", "CC", "CC"]
        f["grid/channels/process"] = ["QES", "INEL", "QES", "MEC"]
        f["cells/channel"] = channel
        f["cells/bin"] = Int64.(bin)
        f["cells/axis_index/energy"] = bin
        f["members/labels"] = labels
        f["members/z"] = member_z
        for s in ("prior", "posterior")
            f["$s/mean"] = s == "prior" ? mean .+ 1 : mean
            f["$s/modes"] = modes
            f["$s/eigenvalues"] = vec(sum(abs2, modes; dims = 1))
        end
    end
    path
end

@testset "KeystoneXsec" begin
    X = Newtrinos.xsec
    dir = mktempdir()
    σ = [1.0, 2.0, 3.0, 4.0, 0.5, 0.6, 0.2]          # σ/E per cell
    μ = log.(σ)
    L = [0.1 0.0; 0.2 0.05; 0.0 0.1; 0.0 0.0; 0.3 0.0; 0.0 0.0; 0.1 0.2]   # n_cells × K
    zA = μ .- 0.1                                     # member A: σ_A = σ e^-0.1
    zB = μ .+ [0.2, NaN, 0.2, 0.2, -0.3, 0.2, 0.2]    # member B does not predict cell 2
    file = write_keystone_file(joinpath(dir, "model.h5"); mean = μ, modes = L, member_z = hcat(zA, zB))

    @testset "reader" begin
        m = X.load_keystone_model(file)
        @test m.mean ≈ μ
        @test size(m.modes) == (7, 2) && m.modes ≈ L
        @test size(m.member_z) == (7, 2) && m.member_labels == ["A", "B"]
        @test isnan(m.member_z[2, 2])
        @test m.metadata["format"] == "keystone-xsec-model"
        @test X.load_keystone_model(file; state = :prior).mean ≈ μ .+ 1
        @test_throws ArgumentError X.load_keystone_model(file; state = :other)
        # lookup: 1-based cells, edges [1, 2, 4], the upper edge belongs to the last bin
        @test X.cell_index(m, 14, C12, :CC, :QE, 1.5) == 1
        @test X.cell_index(m, 14, C12, "CC", "QES", 2.0) == 2
        @test X.cell_index(m, 14, C12, :CC, :QE, 4.0) == 2
        @test X.cell_index(m, 14, C12, :CC, :RES, 1.5) == 3      # RES, DIS, COH are keystone's INEL
        @test X.cell_index(m, 14, C12, :CC, :DIS, 3.0) == 4
        @test X.cell_index(m, 14, H1, :CC, :QE, 3.0) == 6
        @test X.cell_index(m, 14, C12, :CC, :MEC, 1.5) == 7
        @test isnothing(X.cell_index(m, 14, C12, :CC, :MEC, 3.0))  # masked
        @test isnothing(X.cell_index(m, 14, C12, :CC, :QE, 0.5))   # outside the energy range
        @test isnothing(X.cell_index(m, 14, C12, :CC, :QE, 4.5))
        @test isnothing(X.cell_index(m, -14, C12, :CC, :QE, 1.5))  # channel not in the grid
        @test isnothing(X.cell_index(m, 14, C12, :NC, :QE, 1.5))
        # modes
        @test X.log_xsec(m, zeros(2)) ≈ μ
        @test X.log_xsec(m, [1.0, -2.0]) ≈ μ .+ L[:, 1] .- 2 .* L[:, 2]
    end

    @testset "format check" begin
        @test_throws ArgumentError X.load_keystone_model(write_keystone_file(joinpath(dir, "f.h5");
            format = "other", mean = μ, modes = L, member_z = hcat(zA, zB)))
        @test_throws ArgumentError X.load_keystone_model(write_keystone_file(joinpath(dir, "v.h5");
            version = 2, mean = μ, modes = L, member_z = hcat(zA, zB)))
        @test_throws ArgumentError X.load_keystone_model(write_keystone_file(joinpath(dir, "k.h5");
            axes = ["energy", "xi", "w_lc"], mean = μ, modes = L, member_z = hcat(zA, zB)))
    end

    @testset "variance_fraction" begin
        λ = vec(sum(abs2, L; dims = 1))
        f1 = λ[1] / sum(λ)
        xs1 = X.configure(X.KeystoneXsec(file; members = Dict(:genA => "A"), variance_fraction = f1 - 1e-9))
        @test keys(xs1.params) == (:keystone_pc1,)
        xs2 = X.configure(X.KeystoneXsec(file; members = Dict(:genA => "A"), variance_fraction = 1.0))
        @test keys(xs2.params) == (:keystone_pc1, :keystone_pc2)
        # truncated weights use the leading mode only
        kw = (flavour = :numu, anti = false, current = :CC, target = :C, generator = :genA, process = :QE)
        z = μ .+ 0.5 .* L[:, 1]
        @test xs1.weights([1.5]; kw...)((keystone_pc1 = 0.5,)) ≈ [exp(z[1] - zA[1])]
        @test_throws ArgumentError X.configure(X.KeystoneXsec(file; variance_fraction = 1.5))
    end

    @testset "weights" begin
        xs = X.configure(X.KeystoneXsec(file; members = Dict(:genA => "A")))
        p = xs.params
        @test keys(p) == (:keystone_pc1, :keystone_pc2)
        @test all(iszero, values(p))
        @test xs.priors.keystone_pc1 == Normal(0, 1)
        @test_throws ArgumentError xs.scale(:numu, :CC, p)
        E = [1.5, 3.0, 10.0]
        kw = (flavour = :numu, anti = false, current = :CC)
        # relative to a member, at θ = 0: exp(μ - z_A) = e^0.1; no cell above the grid → 1
        @test xs.weights(E; target = :C, generator = :genA, process = :QE, kw...)(p) ≈ [exp(0.1), exp(0.1), 1.0]
        # a member's own label works without the mapping
        @test xs.weights(E; target = :C, generator = :A, process = :QE, kw...)(p) ≈ [exp(0.1), exp(0.1), 1.0]
        # inclusive: QES + MEC + INEL; MEC is masked in bin 2 and adds nothing there
        @test xs.weights(E; target = :C, generator = :genA, kw...)(p) ≈ [exp(0.1), exp(0.1), 1.0]
        # modes: z = μ + Σ θ_k L_k
        q = merge(p, (keystone_pc1 = 0.5, keystone_pc2 = -1.0))
        z = μ .+ 0.5 .* L[:, 1] .- L[:, 2]
        @test xs.weights(E; target = :C, generator = :genA, process = :QE, kw...)(q) ≈
              [exp(z[1] - zA[1]), exp(z[2] - zA[2]), 1.0]
        @test xs.weights([1.5]; target = :C, generator = :genA, process = :DIS, kw...)(q) ≈ [exp(z[3] - zA[3])]
        # a cell the member does not predict (it has the C12 file: no such events): weight 1
        @test xs.weights([3.0]; target = :C, generator = :B, process = :QE, kw...)(p) ≈ [1.0]
        # composite target CH (C12 + H1, 13 nucleons), per nucleon, relative to member B
        @test xs.weights([1.5]; target = :CH, generator = :B, process = :QE, kw...)(p) ≈
              [(12 * σ[1] + σ[5]) / (12 * exp(zB[1]) + exp(zB[5]))]
        # a nucleus without channels (O16 in water: H1 only) contributes nothing
        @test xs.weights([1.5]; target = :H2O, generator = :genA, process = :QE, kw...)(p) ≈ [exp(0.1)]
        # nothing to reweight: antineutrinos, NC
        @test xs.weights(E; target = :C, generator = :genA, flavour = :numu, anti = true, current = :CC)(p) ≈ ones(3)
        @test xs.weights(E; target = :C, generator = :genA, flavour = :numu, anti = false, current = :NC)(p) ≈ ones(3)
        # per-event processes equal the per-process weights
        we = xs.weights([1.5, 1.5, 3.0]; target = :C, generator = :genA, process = [:QE, :DIS, :MEC], kw...)(q)
        @test we[1] ≈ xs.weights([1.5]; target = :C, generator = :genA, process = :QE, kw...)(q)[1]
        @test we[2] ≈ xs.weights([1.5]; target = :C, generator = :genA, process = :DIS, kw...)(q)[1]
        @test we[3] ≈ 1.0
        # a generator from the Newtrinos table: σ_gen at the geometric bin centre
        tab = X.load_table()
        g = X.generator_sigma(:G18_10a_02_11a, :C, :numu, false, :CC)
        σg = X.at_energies(tab.E, g.QE, [sqrt(2.0)])[1]
        @test xs.weights([1.5]; target = :C, generator = :G18_10a_02_11a, process = :QE, kw...)(p) ≈ [σ[1] / σg]
        # keystone's INEL covers RES + DIS + COH: for a table generator each of them gets the ratio of the sums
        den = sum(X.at_energies(tab.E, getfield(g, q), [sqrt(2.0)])[1] for q in (:RES, :DIS, :COH))
        for q in (:RES, :DIS, :COH)
            @test xs.weights([1.5]; target = :C, generator = :G18_10a_02_11a, process = q, kw...)(p) ≈ [σ[3] / den]
        end
        @test xs.weights([1.5, 1.5]; target = :C, generator = :G18_10a_02_11a, process = [:RES, :DIS], kw...)(p) ≈ fill(σ[3] / den, 2)
        # ForwardDiff through the weights
        f(x) = sum(xs.weights(E; target = :CH, generator = :G18_10a_02_11a, kw...)(merge(p, (keystone_pc1 = x[1], keystone_pc2 = x[2]))))
        grad = ForwardDiff.gradient(f, [0.1, -0.2])
        @test all(isfinite, grad) && any(!iszero, grad)
    end

    @testset "member without a value" begin
        # member C: no H1 file (proxy: A), no MEC in bin 1 (has the C12 file: no MEC events there)
        zC = μ .+ [0.3, 0.3, 0.3, 0.3, NaN, NaN, NaN]
        f2 = write_keystone_file(joinpath(dir, "model_c.h5"); mean = μ, modes = L,
                                 member_z = hcat(zA, zB, zC), labels = ["A", "B", "C"])
        kw = (flavour = :numu, anti = false, current = :CC)
        xs = X.configure(X.KeystoneXsec(f2; members = Dict(:genC => "C"), nucleus_proxies = Dict("C" => "A")))
        p = xs.params
        # QE on C12 in bin 1: the keystone MEC goes to the QE events
        @test xs.weights([1.5]; target = :C, generator = :genC, process = :QE, kw...)(p) ≈ [(σ[1] + σ[7]) / exp(zC[1])]
        @test xs.weights([1.5]; target = :C, generator = :genC, process = :MEC, kw...)(p) ≈ [1.0]
        # bin 2 has no MEC cell: QE alone
        @test xs.weights([3.0]; target = :C, generator = :genC, process = :QE, kw...)(p) ≈ [σ[2] / exp(zC[2])]
        # CH: H1 from the proxy member A
        @test xs.weights([3.0]; target = :CH, generator = :genC, process = :QE, kw...)(p) ≈
              [(12 * σ[2] + σ[6]) / (12 * exp(zC[2]) + exp(zA[6]))]
        # without a proxy the H1 cell is left out of numerator and denominator
        xs0 = X.configure(X.KeystoneXsec(f2; members = Dict(:genC => "C"), nucleus_proxies = Dict{String, String}()))
        @test xs0.weights([3.0]; target = :CH, generator = :genC, process = :QE, kw...)(p) ≈ [σ[2] / exp(zC[2])]
        @test_throws ArgumentError X.configure(X.KeystoneXsec(f2; members = Dict(:genC => "C"),
            nucleus_proxies = Dict("C" => "nope"))).weights([3.0]; target = :CH, generator = :genC, kw...)
    end

    @testset "reference file written by keystone" begin
        # test/data/keystone_reference_model.h5: keystone's tests/test_export.py fixture, written by
        # keystone.export_model; expected values computed with h5py from the same file.
        ref = joinpath(@__DIR__, "data", "keystone_reference_model.h5")
        m = X.load_keystone_model(ref)
        @test m.member_labels == ["a", "b", "c", "d"]
        @test size(m.modes) == (32, 21)
        @test length(m.edges) == 9
        @test m.metadata["format_version"] == 1
        @test X.cell_index(m, 14, C12, :CC, :QE, 1.0) == 2
        @test X.cell_index(m, 14, C12, :CC, :MEC, 1.0) == 10
        @test X.cell_index(m, -14, C12, :CC, :QE, 1.0) == 18
        @test isnothing(X.cell_index(m, 14, C12, :CC, :DIS, 1.0))   # INEL is masked in the fixture
        @test m.mean[[2, 10, 18]] ≈ [-0.6549851, -0.88273129, -0.67944619] rtol = 1e-6
        @test X.load_keystone_model(ref; state = :prior).mean[2] ≈ -0.7510973955602444
        xs = X.configure(X.KeystoneXsec(ref; members = Dict(:genC => "c")))
        @test length(xs.params) == 21
        kw = (flavour = :numu, anti = false, current = :CC, target = :C, generator = :genC)
        # member c has no MEC in this bin: QE events get the keystone QE + MEC (cells 2 and 10)
        zc = m.member_z[2, 3]
        @test xs.weights([1.0]; process = :QE, kw...)(xs.params) ≈ [(exp(m.mean[2]) + exp(m.mean[10])) / exp(zc)]
        @test exp(m.mean[2] - zc) ≈ 0.5809242302294784   # QE alone (value computed with h5py)
        q = merge(xs.params, (keystone_pc1 = 0.5, keystone_pc2 = -0.3))
        z = X.log_xsec(m, [0.5; -0.3; zeros(19)])
        @test xs.weights([1.0]; process = :QE, kw...)(q) ≈ [(exp(z[2]) + exp(z[10])) / exp(zc)]
        @test exp(z[2] - zc) ≈ 0.5813779629800051
        @test xs.weights([1.0]; process = :MEC, kw...)(q) ≈ [1.0]   # member c does not predict MEC
        @test xs.weights([1.0]; process = :DIS, kw...)(q) ≈ [1.0]
    end
end

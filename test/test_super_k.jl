using Test
using Newtrinos
using Accessors

# Super-K atmospheric (data release v2): oscillation reweighting and analysis mask.
@testset "super_k" begin
    sk = Newtrinos.super_k.configure()
    datadir = Newtrinos.module_dir(Newtrinos.super_k)
    p = Newtrinos.get_params((super_k = sk,))

    # The released NO and IO MC are at SK's θ13-constrained best fits (data release v2 README):
    # NO Δm²₃₂ = 2.4e-3, IO |Δm²₃₁| = 2.4e-3 eV², sin²θ₂₃ = 0.45, δCP = 4.5379, sin²θ₁₃ = 0.022.
    function sk_bestfit(p, ordering)
        @reset p.Δm²₃₁ = ordering == :NO ? 2.4e-3 + p.Δm²₂₁ : -2.4e-3
        @reset p.θ₂₃ = asin(sqrt(0.45))
        @reset p.θ₁₃ = asin(sqrt(0.022))
        @reset p.δCP = 4.5379
        p
    end
    function load_mc(ordering)
        dir, suffix = ordering == :NO ? ("normal", "NO") : ("inverted", "IO")
        f(name) = Newtrinos.super_k.read_sk_file(joinpath(datadir, "bins", dir, "sk_2023_MC$(name)$(suffix).txt")).Counts
        (nue = f("Nue"), numu = f("Numu"), nutau = f("Nutau"), nuebar = f("NueBar"), numubar = f("NumuBar"), nunc = f("NC"))
    end
    pearson_chi2(obs, exp) = (m = exp .> 0.01; sum((obs[m] .- exp[m]) .^ 2 ./ exp[m]))

    @testset "NO ↔ IO reweighting reproduces the released MC" begin
        mc = (NO = load_mc(:NO), IO = load_mc(:IO))
        w = (NO = Newtrinos.super_k.calc_weights(sk_bestfit(p, :NO), sk.assets, sk.physics),
             IO = Newtrinos.super_k.calc_weights(sk_bestfit(p, :IO), sk.assets, sk.physics))
        total(x) = reduce(+, values(x))
        chi2_direct = pearson_chi2(total(mc.NO), total(mc.IO))
        @test chi2_direct > 1
        for (from, to) in ((:NO, :IO), (:IO, :NO))
            rw = map((c, wt, wf) -> c .* Newtrinos.super_k.safe_div.(wt, wf), mc[from], w[to], w[from])
            # 2026-12: 0.34 (NO→IO) and 0.36 (IO→NO), direct NO vs IO 2.42
            @test pearson_chi2(total(rw), total(mc[to])) < 0.25 * chi2_direct
            for k in keys(rw)
                @test abs(sum(rw[k]) / sum(mc[to][k]) - 1) < 2e-3
            end
        end
    end

    @testset "analysis mask" begin
        @test count(sk.assets.analysis_mask) == 880
        @test length(sk.assets.observed) == 880
        @test length(Newtrinos.super_k.get_assets(sk.physics; analysis_mask = :none).observed) == 930
        mask = trues(930); mask[1:10] .= false
        a = Newtrinos.super_k.get_assets(sk.physics; analysis_mask = mask)
        @test a.analysis_mask == mask
        @test length(a.observed) == 920
        @test_throws AssertionError Newtrinos.super_k.get_assets(sk.physics; analysis_mask = trues(10))
        @test_throws AssertionError Newtrinos.super_k.get_assets(sk.physics; analysis_mask = :all)
    end
end

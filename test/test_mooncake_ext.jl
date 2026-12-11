using Mooncake, ForwardDiff, DensityInterface

@testset "Mooncake extension: reverse_likelihood" begin
    exps = (sage = Newtrinos.sage.configure(),)
    p = Newtrinos.get_params(exps)
    plain = Newtrinos.generate_likelihood(exps)
    ranges = Newtrinos._flat_layout(p)
    unflat(v) = Newtrinos._unflat(v, p, ranges)
    x0 = Newtrinos._flat(p) .* (1 .+ 1e-3 .* sin.(1:length(Newtrinos._flat(p))))
    g_fd = ForwardDiff.gradient(v -> logdensityof(plain, unflat(v)), x0)
    for mixed in ((), (:sage,))
        L = Newtrinos.reverse_likelihood(exps, p; mixed = mixed, par = 2, release_memory = true)
        @test logdensityof(L, unflat(x0)) ≈ logdensityof(plain, unflat(x0))
        g = ForwardDiff.gradient(v -> logdensityof(L, unflat(v)), x0)
        @test g ≈ g_fd rtol = 1e-6
        # a fit on the reverse likelihood
        r = Newtrinos.find_mle(L, distprod(; Newtrinos.get_priors(exps)...), unflat(x0); adsel = Newtrinos.AutoForwardDiff())
        @test isfinite(r[2])
    end
end

using Newtrinos
using Test

@testset "Newtrinos.jl" begin
    @testset "physics" begin
        include("test_osc.jl")
        include("test_earth_layers.jl")
        include("test_xsec.jl")
        include("test_xsec_keystone.jl")
        include("test_ibd_xsec.jl")
        include("osc_unit_tests.jl")
        include("test_snsflux.jl")
        include("test_atmflux.jl")
        include("test_cevns_xsec.jl")
        include("test_fast_eigen_3x3.jl")
        include("test_solar.jl")
        include("test_reactor_flux.jl")
    end

    @testset "analysis" begin
        include("test_helpers.jl")
        include("test_chi2map.jl")
        include("test_analysis.jl")
        include("test_autodiff.jl")
        include("test_mooncake_ext.jl")
        include("test_regression.jl")
        include("test_cli_common.jl")
        include("test_molewhacker.jl")
    end
    
    @testset "experiments" begin
        include("test_minos.jl")
        include("test_ic_upgrade.jl")
        include("test_super_k.jl")
    end
end

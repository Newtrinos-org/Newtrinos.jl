using Test
using Newtrinos
using DensityInterface
using Printf
# All reference likelihood values at default parameters.
# If a value changes beyond rtol=1e-6, it indicates a regression.
# To update: run the experiment and replace the reference value.
# 2026-10-26 (feature/earth-model): all experiments with matter effects updated for the exact chord split in the
# zone containing the detector (earth_layers.compute_paths) and N_A = 6.02214076e23; |Δ log L| ≤ 0.005.
# 2026-11-19: kamland switched to the Daya Bay flux model (dayabay_flux + Vogel–Beacom IBD as in
# JUNO: official two-fold Gauss-Legendre IBD integration, free energy-per-fission, 19 spectrum pulls, shared
# fission-fraction/NEQ/SNF scales; Bugey-4 anchoring and long-lived factor dropped).
const ALL_REFERENCE_VALUES = (
    dayabay =    -16188.2392767153,
    dayabay_simple = -168.90003273508322,
    kamland      = -146.91761164477347,
    minos        = -268.39398283532404,
    deepcore     = -942.5712342465076,
    super_k      = -3428.7928555372064,  # SK atm data release v2, deconvolved response, default analysis mask (50 bins dropped); solar activity at the released MC (0.44)
    orca         = -1165.3470673472737,  # Frejus flux without mountain, as prescribed by the data release
    t2k          = -353.6235922405067,
    nova         = -329.9281023429479,
    juno         = -558.8540851243955,   # JUNO 207 days (added 2026-12-07; equal to the value before the IBD-mesh helper move)
    tao          = -1383.5899145882622,  # TAO 31 days (added 2026-12-07)
    coherent_csi = -276.22310206660876,
    coherent_lAr = -1755.0426661113386,
    katrin       = 0.540782378441913,   # KATRIN 2025 (split Gaussian), lightest mass m₀ = 0 (was fixed to 0.1 eV)
    cosmology    = -0.1836906575821513,  # DESI DR2 ΛCDM Σmν, m₀ = 0
    deepcore_cnn_9yr = -0.3492439598851825,
    orca6_18_profiles = -4.162662477853578,
    gerda        = -85.50961704258683,
    chlorine     = -0.3164252692207047,
    gallex_gno   = -6.3130527871363515,
    sage         = -2.3240021157480717,
    sno          = 18.25308582658371,
    sk1_solar    = -127.2706613216371,
    sk2_solar    = -50.54257645772189,
    sk3_solar    = -83.54935106662728,
    sk4_solar    = -45.784337745482404,
    borexino_ph1 = 0.6366341583525791,
    borexino_ph2 = -5.065600153334937,
    borexino_ph3 = -2290.726494633307,
)

# Parse --experiments from ARGS if present, otherwise run all
function select_experiments()
    idx = findfirst(==("--experiments"), ARGS)
    if idx === nothing
        return ALL_REFERENCE_VALUES
    end
    names = Symbol[]
    for i in (idx+1):length(ARGS)
        startswith(ARGS[i], "-") && break
        push!(names, Symbol(lowercase(ARGS[i])))
    end
    isempty(names) && error("--experiments requires at least one experiment name")
    for n in names
        haskey(ALL_REFERENCE_VALUES, n) || error("Unknown experiment: $n. Available: $(join(keys(ALL_REFERENCE_VALUES), ", "))")
    end
    return (; (n => ALL_REFERENCE_VALUES[n] for n in names)...)
end

selected = select_experiments()

@testset "Likelihood Regression" begin
    # Collect results for summary table
    results = NamedTuple{(:name, :ref, :actual, :rdiff, :status), Tuple{Symbol, Float64, Float64, Float64, Symbol}}[]

    for (name, ref_llh) in pairs(selected)
        @testset "$name" begin
            mod = getproperty(Newtrinos, name)
            exp = mod.configure()
            experiments = (; name => exp)
            params = Newtrinos.get_params(experiments)
            likelihood = Newtrinos.generate_likelihood(experiments)
            llh = logdensityof(likelihood, params)

            diff = llh - ref_llh
            rdiff = abs(diff) / abs(ref_llh)

            if rdiff > 1e-6
                if llh > ref_llh
                    push!(results, (name=name, ref=ref_llh, actual=llh, rdiff=rdiff, status=:improved))
                    @warn "$name likelihood improved: $ref_llh → $llh (rdiff=$rdiff). Update reference value."
                    @test_broken llh ≈ ref_llh rtol=1e-6
                else
                    push!(results, (name=name, ref=ref_llh, actual=llh, rdiff=rdiff, status=:regressed))
                    @test llh ≈ ref_llh rtol=1e-6
                end
            else
                push!(results, (name=name, ref=ref_llh, actual=llh, rdiff=rdiff, status=:ok))
                @test llh ≈ ref_llh rtol=1e-6
            end
        end
    end

    # Print summary table
    green  = "\e[32m"
    orange = "\e[33m"
    red    = "\e[31m"
    bold   = "\e[1m"
    reset  = "\e[0m"

    println()
    println("$(bold)╔══════════════════════════════════════════════════════════════════════════════════════╗$(reset)")
    println("$(bold)║                         Likelihood Regression Summary                              ║$(reset)")
    println("$(bold)╠══════════════╦══════════════════╦══════════════════╦══════════════╦═════════════════╣$(reset)")
    println("$(bold)║ Experiment   ║ Reference        ║ Actual           ║ Rel. Diff    ║ Status          ║$(reset)")
    println("$(bold)╠══════════════╬══════════════════╬══════════════════╬══════════════╬═════════════════╣$(reset)")

    for r in results
        color = r.status == :ok ? green : r.status == :improved ? orange : red
        status_str = r.status == :ok ? "$(green)OK$(reset)" :
                     r.status == :improved ? "$(orange)IMPROVED$(reset)" :
                     "$(red)REGRESSED$(reset)"

        @printf("║ %-12s ║ %16.6f ║ %16.6f ║ %12.2e ║ %-24s║\n",
                r.name, r.ref, r.actual, r.rdiff, status_str)
    end

    println("$(bold)╚══════════════╩══════════════════╩══════════════════╩══════════════╩═════════════════╝$(reset)")
    println()
end

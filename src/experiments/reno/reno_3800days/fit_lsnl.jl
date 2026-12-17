# Fit Q/E = A - a/(E + b) to the RENO calibration points (PRD 98, 012002, Fig. 8)
# and write MLE and covariance matrix for ND and FD to a text file.
#
# Gaussian errors: chi2 = sum(((model - y) / sigma)^2), covariance = inv(Hessian(chi2) / 2).
# Points flagged as upper limits use the limit as sigma.

using CSV, DataFrames, Optim, ForwardDiff, LinearAlgebra, Printf

model(E, p) = p[1] .- p[2] ./ (E .+ p[3])        # p = [A, a, b]

function fit_detector(file)
    df = CSV.read(file, DataFrame)
    E, y, σ = df.true_energy_MeV, df.Q_over_Etrue_pe_per_MeV, df.error_pe_per_MeV
    χ²(p) = sum(abs2, (model(E, p) .- y) ./ σ)
    p0 = [270.0, 140.0, 1.5]                       # starting values (Table III equivalent)
    res = optimize(χ², p0, Newton())
    p̂ = Optim.minimizer(res)
    cov = inv(ForwardDiff.hessian(χ², p̂) ./ 2)
    return p̂, Symmetric(cov), Optim.minimum(res), length(E) - length(p̂)
end

open("reno_lsnl_fit_results.txt", "w") do io
    println(io, "# Fit of Q/E = A - a/(E + b); parameter order [A, a, b]")
    for det in ("ND", "FD")
        p̂, cov, chi2, ndf = fit_detector("data/RENO_PRD98_Fig8_calibration_points_$(det).csv")
        @printf(io, "\n# %s  chi2/ndf = %.4f/%d\n", det, chi2, ndf)
        println(io, "reno_lsnl_mu_$(det) = ", repr(p̂))
        println(io, "reno_lsnl_cov_$(det) = [")
        for i in 1:3
            println(io, "    ", join([@sprintf("%.8e", cov[i, j]) for j in 1:3], "  "), i < 3 ? ";" : "")
        end
        println(io, "]")
    end
end
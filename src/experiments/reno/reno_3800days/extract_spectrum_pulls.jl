using FileIO
using DensityInterface
using BAT
using Distributions
using MeasureBase
using Newtrinos
using Accessors
using LinearAlgebra

# use the unoscillated expected spectrum to calibrate the reactor spectrum pulls for RENO
reno = Newtrinos.reno.configure(calibrate_lsnl=true)
p = Newtrinos.get_params((;reno,))
priors = Newtrinos.get_priors((;reno,))
@reset priors.reactor_spectrum_pulls = Uniform.(ones(19) .* -2.0, ones(19) .* 2.0)
likelihood = Newtrinos.generate_likelihood((;reno,))

@reset p.θ₁₂ = 0.
@reset p.θ₁₃ = 0.
@reset p.θ₂₃ = 0.

@reset priors.θ₁₂ = p.θ₁₂
@reset priors.θ₁₃ = p.θ₁₃
@reset priors.θ₂₃ = p.θ₂₃

mu = [203.19, 206.32, 207.58, 211.33]
sigma = [0.06, 0.17, 0.07, 0.08]
#@reset priors.reactor_energy_per_fission = MvNormal(mu, Diagonal(sigma.^2))

mle = Newtrinos.find_mle(likelihood, distprod(;priors...), p)

f = reno.plot(mle[3])
save("calibration_mle.png", f)
FileIO.save("calibraton_mle.jld2", Dict("mle"=>mle))
llh(x) = logdensityof(PosteriorMeasure(likelihood, distprod(;priors...)), x)

wrapped_llh, kept, skipped = Newtrinos.Helpers.wrap_func(llh, mle[3], [:reactor_spectrum_pulls])

hessian = Newtrinos.hessian(wrapped_llh, kept)
covariance = -inv(hessian)

FileIO.save("spectrum_pulls_cov.jld2", Dict("mle"=>kept.reactor_spectrum_pulls, "cov"=>covariance))

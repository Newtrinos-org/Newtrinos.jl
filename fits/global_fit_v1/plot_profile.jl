# Profile of one parameter for both orderings, from run_profiles.jl output: Δχ² = 2·(best-fit log posterior − point log
# posterior − prior offset). Left: both orderings relative to the global best fit; right: each relative to its own best
# fit, zoomed to Δχ² < 12, with the 1, 2, 3σ levels. Writes <out>.png and <out>.pdf.
#   julia --project=fits/global_fit_v1 fits/global_fit_v1/plot_profile.jl <NO/θ₂₃/profile.jld2> <IO/θ₂₃/profile.jld2> <out>
using CairoMakie
import JLD2

function load_profile(f)
    d = JLD2.load(f)
    x, lp = d["grid"], d["log_posterior"]
    xb = d["bestfit_value"]
    # Δm²₃₁ is negative in IO: plot |Δm²₃₁| so both orderings share the axis
    d["param"] == "Δm²₃₁" && (x = abs.(x); xb = abs(xb))
    best = d["bestfit_log_posterior"]
    dchi2 = 2 .* (best .- lp .- d["prior_offset"])
    # the best fit itself: the profile's minimum, at the parameter's best-fit value
    (; k = Symbol(d["param"]), kind = d["kind"], x, dchi2, xb, best)
end

no, io = load_profile(ARGS[1]), load_profile(ARGS[2])
@assert no.k == io.k
out = ARGS[3]
lbl = no.kind == "sin2" ? "sin²" * string(no.k) : no.k === :Δm²₃₁ ? "|Δm²₃₁|" : string(no.k)
glob = max(no.best, io.best)
colors = (NO = "#257de0", IO = "#f47230")
names = (NO = "Normal ordering", IO = "Inverted ordering")

fig = Figure(size = (1100, 460), fontsize = 15)
axfull = Axis(fig[1, 1]; xlabel = lbl, ylabel = "Δχ²", title = "relative to the global best fit")
axzoom = Axis(fig[1, 2]; xlabel = lbl, ylabel = "Δχ²", title = "each ordering relative to its own best fit")
for (lev, s) in ((1, "1σ"), (4, "2σ"), (9, "3σ"))
    hlines!(axzoom, lev; color = (:gray, 0.6), linestyle = :dash, linewidth = 1)
end
xs_zoom = Float64[]
for (o, p) in pairs((NO = no, IO = io)), (ax, shift) in ((axfull, 2 * (glob - p.best)), (axzoom, 0.0))
    x = vcat(p.x, p.xb); y = vcat(p.dchi2, 0.0) .+ shift; s = sortperm(x)
    lines!(ax, x[s], y[s]; color = colors[o], linewidth = 2, label = names[o])
    scatter!(ax, p.x, p.dchi2 .+ shift; color = colors[o], markersize = 9, strokecolor = :white, strokewidth = 1)
    scatter!(ax, [p.xb], [shift]; marker = :star5, markersize = 16, color = :white, strokecolor = colors[o], strokewidth = 2)
    ax === axzoom && append!(xs_zoom, x[y .< 12])
end
ylims!(axzoom, -0.4, 12)
isempty(xs_zoom) || xlims!(axzoom, minimum(xs_zoom) - 0.05 * (maximum(xs_zoom) - minimum(xs_zoom)),
                           maximum(xs_zoom) + 0.05 * (maximum(xs_zoom) - minimum(xs_zoom)))
axislegend(axfull; position = :ct, framevisible = false)
save(out * ".png", fig; px_per_unit = 2)
save(out * ".pdf", fig)
println("saved $out.png / .pdf")

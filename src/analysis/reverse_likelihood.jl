"""
    reverse_likelihood(experiments, params; mixed=(), mooncake=keys(experiments), par=6, release_memory=false,
                       spawn=true) -> likelihood

Joint likelihood of `experiments` whose gradients are computed in reverse mode by Mooncake, one experiment at a time,
and handed to the caller's ForwardDiff: called with plain numbers it is `generate_likelihood(experiments)`; called with
ForwardDiff duals (as BAT's optimisers and samplers do) it computes value and gradient of each experiment by Mooncake
(once per parameter point, cached) and returns a dual whose partials are Σᵢ ∂logL/∂pᵢ · partials(pᵢ). For fits with
hundreds of parameters this is several times faster than forward mode. Needs `using Mooncake` (package extension).

The rules are compiled at construction, at `params` (one experiment after another; can take tens of minutes for large
fits), and are reused for every later point.

# Keywords
- `mixed`: names of experiments whose Earth-crossing oscillation probabilities (atmospheric, solar night) are
  differentiated in mixed mode: a Mooncake rule that computes their Jacobian by ForwardDiff. Plain reverse mode
  records every path and runs out of memory there (e.g. `:super_k`, `:deepcore_8y`, the solar experiments).
- `mooncake`: experiments differentiated by Mooncake; the others stay with the caller's ForwardDiff.
- `par`: at most this many Mooncake evaluations at once (each allocates its own working memory).
- `release_memory`: after every new point, run the garbage collector and return freed memory to the system
  (`malloc_trim`); keeps the resident memory of long fits flat.
- `spawn`: evaluate the experiments as parallel tasks (for sequential ForwardDiff chunks, `AutoForwardDiff()`); `false`
  for parallel chunks (`AutoPolyesterForwardDiff()`).

Turns off the memoised solar probabilities (`osc.SOLAR_CACHE`) for the session: a cache hit has no derivatives.
"""
function reverse_likelihood end

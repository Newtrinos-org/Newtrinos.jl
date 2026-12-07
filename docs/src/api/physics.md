# Physics API

## Oscillations

The oscillation module is accessed via `Newtrinos.osc`. Use [`Newtrinos.osc.configure`](@ref) to
create an [`Newtrinos.osc.Osc`](@ref) physics module that can be passed to any experiment.

### Configuration

```@docs
Newtrinos.osc.OscillationConfig
Newtrinos.osc.Osc
Newtrinos.osc.configure
```

### Data Types

```@docs
Newtrinos.osc.ftype
Newtrinos.osc.Layer
Newtrinos.osc.Path
```

### Core Functions

```@docs
Newtrinos.osc.get_osc_prob
Newtrinos.osc.get_matrices
Newtrinos.osc.get_PMNS
Newtrinos.osc.get_abs_masses
```

### Flavour Models

```@docs
Newtrinos.osc.FlavourModel
Newtrinos.osc.ThreeFlavour
Newtrinos.osc.ThreeFlavourXYCP
Newtrinos.osc.Sterile
Newtrinos.osc.ADD
Newtrinos.osc.NND
```

### Parameters and Priors

```@docs
Newtrinos.osc.get_params
Newtrinos.osc.get_priors
```

### Interaction Models

```@docs
Newtrinos.osc.InteractionModel
Newtrinos.osc.Vacuum
Newtrinos.osc.SI
Newtrinos.osc.NSI
```

### Propagation Models

```@docs
Newtrinos.osc.PropagationModel
Newtrinos.osc.Basic
Newtrinos.osc.Spray
Newtrinos.osc.Decoherent
Newtrinos.osc.Damping
```

### State Selection

```@docs
Newtrinos.osc.StateSelector
Newtrinos.osc.All
Newtrinos.osc.Cut
```

### Eigendecomposition

```@docs
Newtrinos.osc.EigenMethod
Newtrinos.osc.DefaultEigen
Newtrinos.osc.decompose
Newtrinos.BargerEigen
```

### Analytic Eigendecomposition

Closed-form 3×3 Hermitian eigendecomposition underlying [`Newtrinos.BargerEigen`](@ref).
These functions are defined in `src/physics/eigen_hermitian_3x3.jl` and live in the
top-level `Newtrinos` namespace.

```@docs
Newtrinos.fast_eigen
Newtrinos._fast_eigen_efzero
Newtrinos._fast_eigen_edzero
Newtrinos._fast_eigen_dfzero
Newtrinos._sorted_eigen
```

### Solar Oscillations

`osc.solar_prob(E, production, params)` (day) and `osc.solar_prob(E, production, paths, layers, params)` (with Earth
regeneration) give the solar-neutrino survival and appearance probabilities for a production region from
`Newtrinos.solar_flux`. MSW conversion in the Sun is adiabatic unless Parke's level-crossing estimate is
non-negligible; then the transition is evolved numerically through the solar density profile.

```@docs
Newtrinos.osc.solar_mass_fractions
Newtrinos.osc.solar_crossing_probability
Newtrinos.osc.solar_transition_matrix
```

### Internal Functions

These functions are not part of the public API but are documented for developers working
on the oscillation engine.

```@docs
Newtrinos.osc.osc_kernel
Newtrinos.osc.compute_matter_matrices
Newtrinos.osc.osc_reduce
Newtrinos.osc.matter_osc_per_e
Newtrinos.osc.select
Newtrinos.osc.propagate
```

## Earth Layers

The Earth density module is accessed via `Newtrinos.earth_layers`. Use
[`Newtrinos.earth_layers.configure`](@ref) to create an [`Newtrinos.earth_layers.EarthLayers`](@ref)
physics module providing layer structures and path computations for matter-effect oscillations.

### Density Models

```@docs
Newtrinos.earth_layers.DensityModel
Newtrinos.earth_layers.PREM
Newtrinos.earth_layers.VariableDensity
Newtrinos.earth_layers.EarthLayers
```

### Configuration and Functions

```@docs
Newtrinos.earth_layers.configure
Newtrinos.earth_layers.get_compute_layers
Newtrinos.earth_layers.compute_paths
Newtrinos.earth_layers.get_compute_chord_paths
Newtrinos.earth_layers.PREM_discontinuities
Newtrinos.earth_layers.scale_densities
Newtrinos.earth_layers.ray_circle_path_length
```

## Utility Functions

```@docs
Newtrinos.Helpers.bin
Newtrinos.Helpers.rebin
Newtrinos.Helpers.not_a_knot_spline
```

See also [Fluxes and Cross Sections API](fluxes_xsec.md) for the atmospheric and SNS fluxes and the cross sections, and [Solar and Reactor Physics API](solar_reactor.md) for the solar, reactor and IBD modules and published Δχ² maps.

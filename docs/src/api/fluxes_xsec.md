# Fluxes and Cross Sections API

## Atmospheric Flux

The atmospheric flux module is accessed via `Newtrinos.atm_flux`. Use
[`Newtrinos.atm_flux.configure`](@ref) to create an [`Newtrinos.atm_flux.AtmFlux`](@ref)
physics module providing nominal fluxes (HKKM site tables or the muon-calibrated daemonflux) and their
systematic modifications (Barr et al. 2006, or the correlated daemonflux parameters).

### Flux Models

```@docs
Newtrinos.atm_flux.NominalFluxModel
Newtrinos.atm_flux.HKKM
Newtrinos.atm_flux.Daemonflux
Newtrinos.atm_flux.FluxSystematicsModel
Newtrinos.atm_flux.Barr
Newtrinos.atm_flux.BarrEnergyBands
Newtrinos.atm_flux.Daemon
Newtrinos.atm_flux.AtmFluxConfig
Newtrinos.atm_flux.AtmFlux
```

### Configuration and Functions

```@docs
Newtrinos.atm_flux.configure
Newtrinos.atm_flux.get_params
Newtrinos.atm_flux.get_priors
Newtrinos.atm_flux.get_nominal_flux
Newtrinos.atm_flux.get_sys_flux
Newtrinos.atm_flux.daemon_parameter_names
```

### Internal Functions

```@docs
Newtrinos.atm_flux.get_hkkm_flux
Newtrinos.atm_flux.scale_flux
Newtrinos.atm_flux.uphorizontal
Newtrinos.atm_flux.updown
```

## SNS Flux

The Spallation Neutron Source flux module is accessed via `Newtrinos.sns_flux`. Use
[`Newtrinos.sns_flux.configure`](@ref) to create an [`Newtrinos.sns_flux.SNSFlux`](@ref)
physics module for COHERENT-style experiments.

### Configuration

```@docs
Newtrinos.sns_flux.SNSFlux
Newtrinos.sns_flux.configure
Newtrinos.sns_flux.get_params
Newtrinos.sns_flux.get_priors
```

### Internal Functions

```@docs
Newtrinos.sns_flux.get_assets
Newtrinos.sns_flux.get_flux
Newtrinos.sns_flux.flux_nu_mu
Newtrinos.sns_flux.flux_nu_e
Newtrinos.sns_flux.flux_nu_mu_bar
```

## CEvNS Cross-Section

The CEvNS cross-section module is accessed via `Newtrinos.cevns_xsec`. Use
[`Newtrinos.cevns_xsec.configure`](@ref) to create a
[`Newtrinos.cevns_xsec.CevnsXsec`](@ref) physics module for COHERENT-style experiments.

### Configuration

```@docs
Newtrinos.cevns_xsec.CevnsXsec
Newtrinos.cevns_xsec.configure
Newtrinos.cevns_xsec.build_params_and_priors
```

### Internal Functions

```@docs
Newtrinos.cevns_xsec.get_assets
Newtrinos.cevns_xsec.ffsq
Newtrinos.cevns_xsec.ds
Newtrinos.cevns_xsec.get_diff_xsec
Newtrinos.cevns_xsec.get_diff_xsec_lar
Newtrinos.cevns_xsec.get_diff_xsec_csi
```

## Cross-Sections

The cross-section module is accessed via `Newtrinos.xsec`. Use [`Newtrinos.xsec.configure`](@ref)
to create a [`Newtrinos.xsec.Xsec`](@ref) physics module.

### Models

```@docs
Newtrinos.xsec.XsecModel
Newtrinos.xsec.Nominal
Newtrinos.xsec.SimpleScaling
Newtrinos.xsec.PostNDScaling
Newtrinos.xsec.Differential_H2O
Newtrinos.xsec.H2O_PCA
Newtrinos.xsec.CorrelatedXsec
Newtrinos.xsec.KeystoneXsec
Newtrinos.xsec.Xsec
```

### Reweighting interface

All models provide `xsec.weights(E; flavour, anti, current, target, generator, process)`, so experiments are
written once against it and the model is chosen in the physics configuration. Experiments declare the
cross-section model of their simulation (`generator`) and their `target`; `CorrelatedXsec` reweights all of
them to one reference model with one shared, correlated parameter set (for global fits), while the
experiments' defaults (`SimpleScaling`, `PostNDScaling`, `H2O_PCA`) reproduce the publications.
Cross-section parameters belong to the model, never to an experiment: with a shared model (e.g.
`KeystoneXsec`), no experiment carries cross-section parameters of its own.

`KeystoneXsec` reweights in the same way to a model exported by keystone (`keystone.export_model`, one HDF5
file; layout in keystone's `docs/export.md`). To point an experiment at it, configure its physics with
`xsec = Newtrinos.xsec.configure(Newtrinos.xsec.KeystoneXsec("model.h5"))`; nothing in the experiment changes.
Its parameters `keystone_pc1 … keystone_pcK` (standard normal) float the PCA modes of the file's posterior
(`state = :prior` for the prior). If the experiment's generator is one of the file's ensemble members, map it
to the member's label with `members = Dict(:G18_10a_02_11a => "GENIE G18_10a 11a")`, and the weights are the
ratio to that member; otherwise they are relative to `generator_sigma`. Only energy-only grids are supported.

```@docs
Newtrinos.xsec.get_weights
Newtrinos.xsec.get_sigma
Newtrinos.xsec.event_weights
Newtrinos.xsec.generator_sigma
Newtrinos.xsec.TARGETS
Newtrinos.xsec.XsecTable
Newtrinos.xsec.xsec_modes
Newtrinos.xsec.llewellyn_smith
Newtrinos.xsec.KeystoneModel
Newtrinos.xsec.load_keystone_model
Newtrinos.xsec.cell_index
Newtrinos.xsec.log_xsec
```

### Configuration and Functions

```@docs
Newtrinos.xsec.configure
Newtrinos.xsec.get_params
Newtrinos.xsec.get_priors
Newtrinos.xsec.get_scale
```

See also [Physics API](physics.md) for oscillations and Earth layers.

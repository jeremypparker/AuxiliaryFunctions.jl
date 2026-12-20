# Research certificates

The repository's `research/` scripts use problem-specific decompositions with exact replay. A finite SOS on selected modes or sites is combined with an analytic estimate on the remaining variables, or with a flux identity that telescopes around a ring. [GoluskinFantuzzi2019](@citet) bound mean energy of odd Kuramoto–Sivashinsky solutions by combining SOS on truncated ODE systems with analytical estimates on the omitted modes. [OlsonEtAl2021](@citet) bound heat transport in an eight-mode Galerkin truncation of convection by SOS.

The systems are the Kuramoto–Sivashinsky equation [KuramotoTsuzuki1976, Sivashinsky1977](@cite), Kolmogorov flow [MeshalkinSinai1961](@cite) and the Lorenz–96 ring [Lorenz2006](@cite).

| System | Result and code |
|:--|:--|
| Odd Kuramoto–Sivashinsky | At viscosity `4/49`, mean energy is at most `11029177/100000` for Galerkin cutoffs `N ≥ 24` by a quadratic certificate. A quartic certificate gives `15553/400` for `N ≥ 7`. [KS scripts and replay instructions](https://github.com/jeremypparker/AuxiliaryFunctions.jl/tree/master/research/ks_headtail) |
| Kolmogorov flow | At Reynolds number 30 the cubic Fourier-head certificate gives a mean dissipation lower bound of `0.050139770` for every square cutoff `N ≥ 12`. [Exact replay](https://github.com/jeremypparker/AuxiliaryFunctions.jl/blob/master/research/kolmogorov_headtail/replay_lifted.jl) |
| Lorenz–96 | At forcing 8, a local spatial-flux certificate gives an upper bound below `45.213308` on the long-time mean of the squared neighbour difference averaged over the ring for `n ≥ 4`. A separate Fourier certificate bounds the mean of a single site's square by 249 at `n = 16`. [Local certificates and results](https://github.com/jeremypparker/AuxiliaryFunctions.jl/tree/master/research/l96_local) · [Fourier verification](https://github.com/jeremypparker/AuxiliaryFunctions.jl/blob/master/research/l96_local/fourier_verify.jl) |

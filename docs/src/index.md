# [Biological control of the coffee leaf rust](@id rust)

## Introduction

The coffee leaf rust is a fungus that attacks the leaves of the coffee tree and reduces its production. It is spread by
its spores, the *urediniospores*. One way to fight it is to spray a biological agent, such as a
mycoparasite, that destroys the spores. When should this be done, and how much, to get the largest profit over
several seasons? The model below is due to Djuikem, Yabo, Grognard and Touzeau [^1]. During the
rainy season, of length ``T``, the state is made of the number of healthy branches ``S``, of infected branches ``I``,
of spores ``U`` and of berries ``B``, and the control ``v`` is the rate at which spores are destroyed:
```math
\begin{cases}
  \dot{S} = \Lambda - \displaystyle\frac{\omega\nu U}{S+I}\,S - \mu S,\\[1ex]
  \dot{I} = \displaystyle\frac{\omega\nu U}{S+I}\,S - (\mu+d) I,\\[1ex]
  \dot{U} = \gamma I - (\nu+\mu_U) U - v, \quad 0 \leq v \leq v_{\max},\\
  \dot{B} = \delta_S S + \delta_I I - \mu_B B.
\end{cases}
```
During the dry season, the berries are harvested and only a part of the branches and of the spores survives. This is
represented by a jump between two rainy seasons:
```math
S(nT^+) = \varphi_S S(nT), \quad I(nT^+) = \varphi_I I(nT), \quad U(nT^+) = \varphi_U U(nT), \quad B(nT^+) = 0.
```
The profit over ``k`` seasons is the harvest minus the price of the treatment, the price of the berries being
taken equal to one:
```math
\sum_{n=1}^k B(nT) - \alpha_v \int_0^{kT} v(t)\,\mathrm{d}t \to \max.
```

This page is a port to [OptimalControl.jl](https://control-toolbox.org/OptimalControl.jl) of the notebook
[seasonal coffee leaf rust propagation](https://ct.gitlabpages.inria.fr/gallery/clr/clr.html) of the former
[ct gallery](https://ct.gitlabpages.inria.fr/gallery/).

```@example main
using OptimalControl
using NLPModelsIpopt
using OrdinaryDiffEqTsit5
using Plots
using Printf
nothing # hide
```

## From jumps to boundary conditions

A problem with jumps at fixed times is turned into a classical one by running all the seasons *in parallel*. Each
season ``n`` has its own copy ``(S_n, I_n, U_n, B_n)`` of the state and its own control ``v_n``, all defined on the same
interval ``[0, T]``, and the jumps become conditions that link the end of a season to the beginning of
the next one. With four seasons there are 16 states and 4 controls.

```@example main
const k = 4                                              # number of seasons
const T, vmax = 245.0, 6.5                               # length of a season (days), largest control
const Λ, ω, ν, γ = 50.0, 0.065, 0.09, 2.1
const μ, μU, μB, d = 0.0034, 0.015, 0.021, 0.056
const δS, δI, αv = 0.7, 0.05, 0.1
const jump = [0.7, 0.4, 0.001, 0.0]                      # what is left of S, I, U, B after the dry season
const x0 = [500.0, 0.0, 200.0, 0.0]                      # beginning of the first season

function season(x, v)
    S, I, U, B = x
    λ = ω * ν * U / (S + I)
    return [Λ - λ * S - μ * S, λ * S - (μ + d) * I, γ * I - (ν + μU) * U - v, δS * S + δI * I - μB * B]
end

part(x, n) = x[(4n - 3):(4n)]                            # state of season n
dynamics(x, v) = reduce(vcat, [season(part(x, n), v[n]) for n in 1:k])
link(xi, xf) = reduce(vcat, [part(xi, n + 1) - jump .* part(xf, n) for n in 1:(k - 1)])
harvest(x) = sum(x[4n] for n in 1:k)

ocp = @def begin
    t ∈ [0, T], time
    x ∈ R^(4k), state
    v ∈ R^k, control
    x[1:4](0) == x0
    link(x(0), x(T)) == zeros(4(k - 1))
    x(t) ≥ zeros(4k)
    zeros(k) ≤ v(t) ≤ vmax * ones(k)
    ẋ(t) == dynamics(x(t), v(t))
    harvest(x(T)) - αv * ∫(sum(v(t))) → max
end
nothing # hide
```

## Without treatment

When ``v = 0`` there is nothing to optimise: the seasons are integrated one after the other.

```@example main
function untreated()
    x, sols = x0, []
    for n in 1:k
        push!(sols, OrdinaryDiffEqTsit5.solve(ODEProblem((x, _, t) -> season(x, 0.0), x, (0.0, T)), Tsit5(); abstol=1e-8, reltol=1e-8))
        x = jump .* sols[end](T)
    end
    return sols
end

free = untreated()
B_free = [s(T)[4] for s in free]
println("harvests without treatment: ", round.(B_free; digits=1))
println("profit:                     ", round(sum(B_free); digits=1))
```

## Optimal treatment

```@example main
init = @init ocp begin
    x(t) := repeat([500.0, 10.0, 50.0, 5000.0], k)
    v(t) := vmax / 2 * ones(k)
end

for N in (250, 500)
    s = OptimalControl.solve(ocp; init=init, grid_size=N, scheme=:midpoint, max_iter=3000, display=false)
    @printf("%d steps: profit %.1f  %s\n", N, objective(s), successful(s))
    global sol = s
end

x, v = state(sol), control(sol)
ts = time_grid(sol)
B_opt = [x(T)[4n] for n in 1:k]
spores = (objective(sol) - sum(B_opt)) / -αv
println("harvests with the optimal treatment: ", round.(B_opt; digits=1))
println("spores destroyed:                    ", round(spores; digits=1))
```

```@example main
plt = plot(; layout=@layout([a; b c; d e]), size=(850, 750), legend=false)
for n in 1:k
    τ = ts .+ (n - 1) * T
    first_season = n == 1
    plot!(plt[1], τ, [v(t)[n] for t in ts]; color=1, label=first_season ? "optimal treatment" : "", legend=:topright, title="control v")
    plot!(plt[1], τ, zero(ts); color=2, label=first_season ? "no treatment" : "")
    for (i, name) in enumerate(("S", "I", "U", "B"))
        plot!(plt[i + 1], τ, [x(t)[4(n - 1) + i] for t in ts]; color=1, title=name)
        plot!(plt[i + 1], τ, [free[n](t)[i] for t in ts]; color=2)
    end
end
for i in 1:5
    vline!(plt[i], T .* (1:(k - 1)); color=:gray, linestyle=:dot, label="", xlabel=i > 3 ? "days" : "")
end
plt
```

*Control and state over the four seasons, put end to end without the dry seasons (dotted lines), with the optimal
treatment and without treatment. The treatment takes place in the first season only. The infection is then so low that
it does not come back in the three others, and the trees recover from one season to the next; without treatment the rust settles and
the harvest collapses.*

!!! note
    The notebook prints no value, but its figure shows the same curves. Its code differs from its text on one point: the
    spores destroyed in a season are counted again in the cost of the following ones. The cost used here is that of
    the text. The difference is small, since the treatment costs about ``64`` for a profit of ``1.3 \times 10^6``.

## Structure of the treatment

In the first season the spores are first destroyed at the largest rate. Then the number of spores reaches zero, and the constraint
``U \geq 0`` becomes active. On this *boundary arc* ``U`` stays at zero, hence ``\dot{U} = 0`` and the control is
```math
v = \gamma I,
```
which destroys the spores as fast as the infected branches produce them. No new branch is infected, so ``I``, and the control
with it, decreases exponentially at the rate ``\mu + d``. Let us check these two facts.

```@example main
tb = ts[findfirst(t -> x(t)[3] < 1e-3, ts)]
arc = [t for t in ts if tb + 5 < t < tb + 60]                                # inside the boundary arc
mid = (arc[1:(end - 1)] + arc[2:end]) / 2
rate = -(log(x(arc[end])[2]) - log(x(arc[1])[2])) / (arc[end] - arc[1])
@printf("U reaches zero after %.1f days\n", tb)
@printf("largest |U| on the arc:            %.1e\n", maximum(abs(x(t)[3]) for t in arc))
@printf("largest |v - γI| / γI on the arc:  %.1e\n", maximum(abs(v(t)[1] / (γ * x(t)[2]) - 1) for t in mid))
@printf("decay rate of I: %.5f, and μ + d = %.5f\n", rate, μ + d)
```

```@example main
plot(ts, [v(t)[1] for t in ts]; label="v", lw=2, xlabel="days", size=(800, 320))
plot!(ts, [min(vmax, γ * x(t)[2]) for t in ts]; label="min(γI, vmax)", linestyle=:dash, lw=2)
```

*Control of the first season, compared with the production of spores ``\gamma I``, cut at ``v_{\max}``.*

## Reproducibility

```@setup main
using Pkg
using InteractiveUtils
```

```@example main
using Markdown # hide
Markdown.parse(join([ # hide
    "| Download | Contents |", # hide
    "| :--- | :--- |", # hide
    "| [`Project.toml`](assets/Project.toml) | the packages this documentation depends on directly |", # hide
    "| [`Manifest.toml`](assets/Manifest.toml) | the exact version of every package in the resolved dependency tree |", # hide
], "\n")) # hide
```

::: details Environment used to build this documentation

**Julia version and operating system**

```@example main
versioninfo() # hide
```

**Direct dependencies**

```@example main
Pkg.status() # hide
```

**Full dependency tree**

```@example main
Pkg.status(; mode = PKGMODE_MANIFEST) # hide
```

:::

## References

[^1]: Djuikem, C.; Yabo, A. G.; Grognard, F.; Touzeau, S. Mathematical modelling and optimal control of the seasonal coffee leaf rust propagation. *IFAC-PapersOnLine* **54** (2021), no. 5, 193-198. [doi:10.1016/j.ifacol.2021.08.497](https://doi.org/10.1016/j.ifacol.2021.08.497).

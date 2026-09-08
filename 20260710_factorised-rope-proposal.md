# Factorised RoPE: separating zonal phase from latitude amplitude

💡 idea — 2026-07-10

## 1. Motivation (empirical)

The current network encodes position through
`SphericalRopeLayer` (`code/enda_flow/networks/network.py`): a
ViT whose rotary angles are a learned linear projection of
spherical-harmonic mesh features,

$$\theta_{t,h,f} = \alpha \sum_{lm} Y_{lm}(\mathrm{colat}_t,\mathrm{lon}_t)\, W_{h,lm,f}. \tag{1}$$

Measured equivariance of the trained `flow_learned_500k_drop1e-1_skip`
EMA checkpoint, $\lVert f(\mathrm{roll}(x)) - \mathrm{roll}(f(x))
\rVert / \lVert f(x)\rVert$ (0 for an equivariant network):

| Perturbation | Relative L2 error |
| :--- | :---: |
| Token-aligned longitude roll (2/8/16/32 px) | 13.5–13.8% |
| Sub-token roll (3 px) | 92% |
| N–S flip + $v$-sign negation | 57% |

The sub-token number is a patch-phase artefact of the stride-2
tokenizer, not a symmetry failure. But the token-aligned rolls are
not: patch conv, global attention and the MLPs are all shift-
equivariant on the periodic zonal axis, so RoPE is the *only*
component that can break longitude symmetry, and it does, by a
consistent ~13.5%. Related finding: `flow_learned_500k_drop1e-1_rope_lscale`
(learnable per-head RoPE scales) overfits from step 40k under a
sustained-high-LR 500k schedule (val NLL 0.244→0.292 by 186k),
while the RoPE-free skip twin does not — plausibly because
absolute-position leakage through the angles funds geographic
memorisation instead of transferable physics. This is consistent
with [[20260705_rope-kernel-stays-at-init]], where the same
mechanism was found to sit at a near-random init and be functionally
ignored — the concern here is what happens once it *is* learned.

## 2. Why exact "RoPE in kilometres" is impossible

A rotary attention score is a function of the phase difference
$\theta_i - \theta_j$ alone, i.e. of a single scalar per rotary
pair. Such a mechanism can only realise a *distance* that is
additively separable in the two token positions.

**Proposition 1.** Let $\gamma_{ij} = \gamma(x_i, x_j)$ be the
geodesic distance on $\mathbb S^2$. There is no function
$g:\mathbb S^2 \to \mathbb R$ with $\gamma_{ij} = g(x_i) - g(x_j)$
for all $i,j$.

*Proof.* Geodesic distance is symmetric, $\gamma_{ij} = \gamma_{ji}$,
while $g(x_i)-g(x_j) = -\bigl(g(x_j)-g(x_i)\bigr)$. Equating the two
forces $g(x_i)-g(x_j)=0$ for every pair, hence $\gamma_{ij}\equiv 0$
— contradicting $\gamma_{ij}>0$ for $x_i\neq x_j$. $\blacksquare$

**Remark.** This rules out a literal difference, but the actual
rotary score uses $\cos(\theta_i-\theta_j)$, which is even and so
evades the parity argument. The spherical law of cosines,

$$\cos\gamma_{ij} = \sin\phi_i\sin\phi_j + \cos\phi_i\cos\phi_j\cos\Delta\lambda, \quad \Delta\lambda=\lambda_i-\lambda_j, \tag{2}$$

shows exactly what *can* be phase-encoded: $\Delta\lambda$ enters
only through $\cos\Delta\lambda$, a genuine function of a position
difference — a legitimate zonal RoPE pair. But its coefficient
$\cos\phi_i\cos\phi_j$, and the $\sin\phi_i\sin\phi_j$ term, depend
on the two latitudes individually, not on $\phi_i-\phi_j$. A phase
mechanism is by construction invariant under jointly shifting both
positions along whatever it measures; shifting $\phi_i,\phi_j$ by a
common constant changes $\cos\gamma_{ij}$ unless the shift is zero.
So latitude cannot be phase-encoded by any $g$, harmonic or not —
only longitude can. This is the precise gap the design in §4 closes.

## 3. What spherical harmonics actually provide

The addition theorem for the real orthonormal degree-$l$
harmonics is (the complex form carries a conjugate on one factor)

$$P_l(\cos\gamma_{ij}) = \frac{4\pi}{2l+1}\sum_{m=-l}^{l} Y_{lm}(x_i)\,Y_{lm}(x_j). \tag{3}$$

(It holds equally for the real basis used in `network.py`
[`_real_spherical_harmonics`], since the real harmonics are an
orthogonal rotation of the complex ones within each fixed $l$, and
the addition theorem is invariant under such rotations.) Any zonal
(distance-only) kernel $K(\gamma) = \sum_l c_l P_l(\cos\gamma)$ is
therefore

$$K(\gamma_{ij}) = \sum_{l,m} \underbrace{c_l\,\frac{4\pi}{2l+1}}_{c_{lm}'}\, Y_{lm}(x_i)\,Y_{lm}(x_j), \tag{4}$$

a **bilinear form** across tokens — an inner product of two SH
feature vectors — not a phase difference. Spherical harmonics
encode geodesic distance through the *product* $Y_{lm}(i)\cdot
Y_{lm}(j)$, with the $(l,m)$ index carrying the geometry (degree
$l$ sets angular scale, order $m$ sets zonal wavenumber). Eq. (1)
takes this exact basis and destroys the structure: an arbitrary
learned $W$ collapses the $(l,m)$-indexed feature vector to a
scalar phase *per token*, which (a) cannot represent the bilinear
form of Eq. (4), by Proposition 1, and (b) makes the angle a
nonlinear, non-translation-invariant function of absolute position,
so phase differences leak absolute location rather than cancelling
it. SH are the right basis, used through the wrong mechanism —
amplitudes, not phases.

## 4. The factorised RoPE design

Key identity: $Y_{lm}(\mathrm{colat},\mathrm{lon}) =
P_{lm}(\mathrm{colat})\, e^{im\,\mathrm{lon}}$ — SH already factorise
into a latitude-dependent amplitude and a zonal Fourier phase.
Correspondingly, any physically expressible kernel admits a Fourier
series in the (periodic) longitude difference with latitude-dependent
coefficients,

$$K(\Delta\lambda,\phi_i,\phi_j) = \sum_m A_m(\phi_i,\phi_j)\,\cos(m\Delta\lambda + \psi_m). \tag{5}$$

Design that realises Eq. (5) in rotary form:

1. **Phases — zonal wavenumber only.** $\theta_f = m_f\lambda$ per
   rotary pair $f$, integer $m_f \in \{1,\dots,16\}$ (Nyquist limit
   on the 32-token zonal grid). Integer $m$ gives $e^{im\Delta\lambda}$:
   periodic, date-line clean, exactly a function of $\Delta\lambda$
   alone, roll-equivariant by construction. No latitude dependence
   enters the phase — nothing left to leak absolute longitude.
2. **Amplitudes — latitude-dependent gains.** $a_f(\phi)$ multiplies
   $q$ and $k$ per rotary pair (learned profile, or initialised to
   $P_{l m_f}(\phi)$). The logit then carries $a_f(\phi_i)a_f(\phi_j)
   \cos(m_f\Delta\lambda + \text{content phase})$ — exactly the
   $A_m(\phi_i,\phi_j)$ structure of Eq. (5). This is where metric
   awareness lives: at high latitude the network can up-weight
   low-$m$ pairs, so a fixed physical footprint spans a wider
   $\Delta\lambda$. Legitimate because *absolute* latitude is
   physical (Coriolis parameter, jets), whereas absolute longitude
   stays architecturally invisible.
3. **Meridional part.** Separate rotary pairs with per-token angle
   linear in colatitude, $\theta_i \propto \phi_i$, so scores depend
   on $\Delta\phi$. Meridians do not
   converge, so this part is already approximately metric on its
   own; it is supplemented by the same absolute-latitude gain
   conditioning as (2).
4. **Initialisation.** Expand a Gaussian geodesic kernel at a chosen
   physical length scale in the addition-theorem basis (Eq. 4) to
   set the initial $m$-spectrum and gain profiles, then let both
   train.

## 5. Intuition

The phase channel carries "how far east" — a clean group action of
$SO(2)$, the zonal rotation group, under which the dynamics are
exactly symmetric. The amplitude channel carries "at what
latitude" — physics, not symmetry. Targeting the full isometry
group $SO(3)$ of the sphere (as unconstrained spherical-harmonic
RoPE implicitly invites) is the wrong ambition: the planet's
rotation axis breaks $SO(3)$ dynamically (pole $\neq$ equator). The
symmetry group the *dynamics* actually respects is zonal rotation
$\times$ equatorial mirror. The mirror, with $v$-sign parity, is not
expressible by any rotary construction — no phase or amplitude
reparametrisation turns a reflection into a difference-of-angles —
and stays handled by the N–S-flip data augmentation (implemented
2026-07-10). Factorised RoPE plus flip augmentation together cover
exactly the physical symmetry group; neither alone does. This also
explains the 57% N–S-flip error in §1: it is not a bug to fix
architecturally, it is the augmentation's job.

## 6. Cheap exact baseline to run first

The token grid is fixed ($16\times32=512$ tokens), so the
$512\times512$ geodesic distance matrix $\gamma_{ij}$ can be
precomputed once and used as a learned additive attention bias
$b(\gamma_{ij})$ — a spline in km, or directly $\sum_l c_l
P_l(\cos\gamma_{ij})$ with one coefficient per degree $l$ (Eq. 4),
passed through SDPA's additive `attn_mask` argument. This is exactly metric
and exactly rotation-invariant by construction, with no separability
assumption at all. Limitation: it is a fixed prior on *where*
attention looks — not content-coupled, and isotropic unless a
latitude-dependent term is added on top.

**Decision rule:** run this baseline first. If a metric-aware
attention bias does not move validation loss, the more complex
factorised RoPE of §4 will not either.

## 7. Status / next steps

Two 100k probes launched 2026-07-10, both landed same day:
`flow_learned_100k_drop1e-1_skip_aug` (lon-roll + N–S-flip
augmentation) finished at best val 0.20139 — augmentation alone
loses against the no-aug skip twin (0.194); with standard RoPE
the architecture fights the roll instead of absorbing it.
`flow_learned_100k_drop1e-1_rope_frozen` (RoPE frozen at init)
finished at best 0.24824 @ 42k then overfitted to 0.290 —
frozen random angles are worse than no RoPE at all, so learning
the positional geometry matters and the §1 concern sharpens:
un-adapted absolute-position structure forces geographic
memorisation.
Sequence after those land: (i) the distance-matrix bias baseline of
§6; (ii) factorised RoPE of §4 only if (i) helps, comparing
symmetry-by-architecture against symmetry-by-augmentation at matched
compute budget.

Update 2026-07-10: step (i) implemented in generalised form as an
explicitly learned relative bias `B[h, lat_i, lat_j, Δlon]`
(16×16×32 per head per block, `RelativeBiasLayer`,
`network.relative_bias=true`, commit 0b8773f) — the free kernel of
Eq. (5) with no separability or isotropy assumption, strictly
dominating the §6 distance spline. Probe
`flow_learned_100k_drop1e-1_relbias` queued on GPU 1 behind the
rope_frozen run. Decision rule unchanged: if this lower bound does
not beat drop-only (0.18635), §4 is dead for this data regime.

Update 2026-07-11: §4 implemented as `FactorisedRopeLayer`
(`network.factorised_rope=true`, commit b659611): fixed integer
zonal wavenumber phases m = 1..16 on longitude, fixed meridional
phases k = 1..16 on colatitude, learnable per-head × per-lat-row
× per-pair amplitude gains (init ones — the Gaussian-kernel init
of item 4 deferred; neutral start analogous to the zero-init
relbias table). Token-aligned roll equivariance verified exactly
(max diff 0.0) in tests. Launched as
`flow_learned_100k_drop1e-1_facrope_flip` on GPU 0 after killing
`relbias_flip` at ~67.5k (val 0.218, no sign of closing the gap
to skip 0.194). Note this jumps ahead of the §6 decision rule:
both relbias probes are on track to *lose* to skip, so the
lower-bound logic says §4 should be dead — but the interim
relbias analysis attributes the deficit to the free table
overfitting (anti-local kernels), which the strongly constrained
factorised form is specifically immune to. This run tests that
reinterpretation directly.

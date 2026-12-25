A bubble in a liquid does not always stay round as it collapses. Small ripples on its surface can grow, and this is known as Bell-Plesset instability. This is a summary of a review I wrote at the University of Nottingham in November 2019, supervised by Dr Matthew Scase, in which the equation for the ripples is derived from the beginning, and then extended to a liquid with viscosity.

### Background

The collapse of a bubble concentrates energy into a very small space, and the high temperatures which result are made use of in sonochemistry (chemistry driven by sound). If the bubble loses its shape, the energy is less concentrated and the temperatures are lower. For this reason, it is useful to know when the surface is stable.

Plesset (1954) was the first to publish the equation for a ripple on a collapsing sphere. Bell, Fisher and Amendt et al. (2003) treated the same problem with other flows inside and outside the bubble, and Prosperetti (1977) added the viscosity of the liquid. The aim of the review was to derive these results from the start, and then to compare Prosperetti's correction with a simpler one of my own.

### The equation

Take a sphere of radius $R(t)$, with a fluid of density $\rho_1$ inside and $\rho_2$ outside. The ripple is written as

$$r_s = R + a\,Y_n,$$

where $Y_n$ is a spherical harmonic of degree $n$ (a pattern on the sphere, which is finer for larger $n$) and $a(t)$ is the size of the ripple, taken to be far smaller than $R$.

<p align="center"><a href="/photos/projects/bell-plesset-notation.webp"><img src="/photos/projects/bell-plesset-notation.webp" width="420" height="434" style="height:auto;" alt="A sphere with a rippled surface, with its radius R, the distance to the ripple, and the density, viscosity and velocity potential of the fluid on each side" /></a></p>
<center><b>Figure 6:</b> The notation (Figure 1 of the review).</center>

The flow on each side is found from the condition that the fluid moves with the surface. Bernoulli's equation then gives the pressure on each side, and the two pressures differ by the surface tension $\sigma$. The part of this which does not depend on $Y_n$ is the Rayleigh-Plesset equation for the radius of the bubble. The part in proportion to $Y_n$ gives Plesset's result for the ripple:

$$\ddot a + \frac{3\dot R}{R}\,\dot a - A_n a = 0,$$

$$A_n = \frac{\ddot R\,\big(n(n-1)\rho_2 - (n+1)(n+2)\rho_1\big)}{R\,\big(n\rho_2 + (n+1)\rho_1\big)} - \omega_n^2,$$

$$\omega_n^2 = \frac{n(n-1)(n+1)(n+2)\,\sigma}{\big(n\rho_2 + (n+1)\rho_1\big)R^3}.$$

The middle term is the one that sets a sphere apart from a flat surface. As the bubble shrinks $\dot R$ is negative, and thus the term feeds the ripple instead of damping it.

The results of Bell, Fisher and Amendt were derived in the same way. All were checked by hand and with Mathematica, although only Plesset's derivation is written out in full. For an empty bubble, Plesset's equation and Amendt's become the same, and as such the simpler of the two is sufficient.

### Adding viscosity

Prosperetti's correction assumes that the viscosity acts through vorticity (the local rotation of the fluid). In the review I made use of a method of Joseph (2003) instead, in which the vorticity is taken to be zero and the viscosity enters through Bernoulli's equation. For a bubble, both give an equation of the same form,

$$\ddot a + \dot a\left(\frac{3\dot R}{R} + \frac{\mathbb V_1}{R^2}\right) + a\left(\frac{\dot R\,\mathbb V_2}{R^3} + \frac{\ddot R\,\mathbb A_1}{R} + \frac{\mathbb S_1}{R^3}\right) = 0,$$

in which only the two viscous terms differ, where $\nu_2$ is the viscosity of the liquid divided by its density:

| | $\mathbb V_1$ | $\mathbb V_2$ |
| --- | --- | --- |
| My approach | $-2\nu_2(n-1)(n+2)$ | $-4\nu_2(n^2+4n+1)$ |
| Prosperetti | $2\nu_2(2n+1)(n+2)$ | $2\nu_2(n-1)(n+2)$ |

The signs are opposite. Taken literally, my version would mean that viscosity makes a ripple grow, which is difficult to justify. The review says as much, and considers Prosperetti's result to be the more promising of the two.

### When the surface is stable

The substitution $a = \alpha\,(R_0/R)^{3/2}$ removes the middle term, and leaves

$$\ddot\alpha + Q(t)\,\alpha = 0,$$

where $Q$ depends upon the surface tension and the motion of the bubble. Where $Q$ is positive the ripple oscillates, and where it is negative the ripple grows exponentially (this corrects the condition printed on page 11 of the review).

### How the ripple grows

Without viscosity, the last stage of the collapse can be solved approximately with the WKBJ method (which applies when an oscillation is fast compared with the change of its surroundings). For a bubble,

$$a \simeq a_0\,R^{-1/4}\cos\left(\lambda c\int^{t} R^{-5/2}\,dt'\right), \qquad R \to 0,$$

where $\lambda$ and $c$ are constants. The ripple oscillates ever faster, and its size grows as $R^{-1/4}$. This is shown in Figure 7.

A power of one quarter is small. What matters for the shape is the size of the ripple compared with that of the bubble, however, and this grows as $R^{-5/4}$. The bubble therefore loses its shape mostly because it shrinks around the ripple, and not because the ripple grows.

[![The size of the ripple against the radius, which oscillates faster and grows as the radius approaches zero](/photos/projects/bell-plesset-amplitude.webp)](/photos/projects/bell-plesset-amplitude.webp)
<center><b>Figure 7:</b> The size of the ripple against the radius of the bubble (Figure 2 of the review). The collapse runs from right to left.</center>

The review did not check this solution against the original equation. For this summary the equation was solved numerically, for an empty bubble which collapses from rest to a millionth of its first radius. For each of $n = 2$, 3 and 6, the peaks below a hundredth of the first radius follow a power of -0.250, in agreement with the approximation.

[![The ripple oscillates as the bubble shrinks to a ten thousandth of its radius, and its peaks lie on the curve of R to the power of minus one quarter](/photos/projects/bell-plesset-check.webp)](/photos/projects/bell-plesset-check.webp)
<center><b>Figure 8:</b> The numerical solution for n = 6 (drawn for this summary), with the approximation as the dashed line. Here the collapse runs from left to right.</center>

### Limitations

- This was a review at an early stage. Prosperetti's result was quoted and not derived, and neither version was compared with a measurement.
- The equations hold only while the ripple is small compared with the bubble, which fails before the collapse is complete.
- The solution neglects surface tension and viscosity in the last stage, and the fluids are taken to be incompressible.

The [full review](/pdf/bell-plesset.pdf) contains the derivation and the Mathematica code.

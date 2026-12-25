---
title: 'Firefly: Bad Points and Slow Noise'
tags: [firefly, transitfit, exoplanet, JWST, TESS]
layout: post
mathjax: false
categories: [Firefly]
permalink: /blog/:title/
---

Pulsar astronomers have spent decades measuring the times of faint, repeated events, using data in which some points are bad and the noise is not random. As this is also a fair description of fitting the transits of exoplanets, we looked at whether any of their methods could be used in [Firefly](https://sourestdeeds.github.io/firefly/), a pipeline which fits transits given only the name of a planet. Two ideas were tested today, and neither gave a simple answer.

### Bad points

Some points in a lightcurve lie far from those around them, due to a cosmic ray or a fault in the detector. A few of these can widen the error of the fit, or shift the depth of the transit. To find them, each point is compared with the median of its neighbours.

The lightcurve of WASP-39 b from the PRISM mode of JWST is an extreme case, where around a quarter of the points were far from their neighbours. The depth from this mode had been too small since it was first fitted, and leaving out these points increased it by between 15% and 27%, where approximately 27% was needed to agree with the other instruments. This was encouraging, yet a single planet is not a test.

For this reason, the method was tried on 333 lightcurves of 123 planets from JWST. When a planet has been observed more than once, its depths should agree with each other. For Kepler-12 b and TOI-3757 b they agreed far better without the bad points, whereas for TOI-4010 b they agreed less well. The limit was then chosen using half of the planets, and tested on the other half, where it failed.

As such, Firefly now reports these points and gives a warning if there are many, but only leaves them out when asked. The same method was tried on 1,576 lightcurves from TESS, and did not change the depth of any planet by more than its error.

### Slow noise

A fit usually assumes that each point is independent of the next. The noise of most JWST lightcurves instead drifts over minutes to hours, and so the errors given by the fit are too small. In the timing of pulsars, this drift is described by a sum of sines and cosines, which is then included in the fit ([van Haasteren and Vallisneri, 2014](https://arxiv.org/abs/1407.1838)).

To test this, transits of a known shape were added to the noise of real JWST lightcurves. If the errors are correct, the true value should lie within them 68% of the time, and we asked for at least 56% to allow for the small number of trials. The table shows the result for two separate sets of 60 trials, with a small change made to the method between them.

| | Without slow noise | With slow noise |
| --- | --- | --- |
| Radius, first set | 53% | 62% |
| Radius, second set | 42% | 50% |
| Time of the transit, first set | 42% | 63% |
| Time of the transit, second set | 40% | 63% |

The time of the transit passed on both occasions, whereas the radius passed the first and failed the second. Although the errors were better than before in every case, this did not meet the condition set beforehand, and thus it was not added to Firefly. The time of the transit is worth returning to by itself.

### Running the stages by hand

Firefly goes from the name of a planet to a finished fit in one step. For those who would rather see what happens in between, there is now a [guide](https://sourestdeeds.github.io/firefly/guide/by-hand.html) to running each stage separately. The example fits 8 transits of WASP-43 b from TESS, and found a semi-major axis of 4.81 ± 0.08 stellar radii. The published value from TESS is 4.83 ± 0.02 ([A-thano et al., 2026](https://arxiv.org/abs/2604.05907)).

[![The folded transits of WASP-43 b with the fitted curve, the residuals below, and an inset of the star and planet](/photos/firefly/2026-12-24-by-hand.webp)](/photos/firefly/2026-12-24-by-hand.webp)
<center><b>Figure 1:</b> The 8 transits of WASP-43 b folded together, from the example in the guide.</center>

### What is next

A set of 14 planets is being fitted with the default settings, in order to compare the results with those published. This will be followed by tests in which transits of a known shape are added to real data from TESS, to see whether the errors can be trusted there as well.

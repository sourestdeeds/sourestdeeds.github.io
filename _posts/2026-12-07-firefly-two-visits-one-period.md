---
title: 'Firefly: Two Visits and One Period'
tags: [firefly, transitfit, exoplanet, JWST, WASP-39 b]
layout: post
mathjax: false
categories: [Firefly]
description: Each JWST lightcurve of WASP-39 b gave the right orbit by itself, and together they gave the wrong one. The cause was the order in which they were fitted.
permalink: /blog/:title/
---

The planet WASP-39 b has been observed by JWST with several of its instruments. When the lightcurves are fitted one at a time with [Firefly](https://sourestdeeds.github.io/firefly/), a pipeline which fits transits given only the name of a planet, they agree on its distance from the star, at 11.2 to 11.5 times the radius of the star. When all of them were fitted together, the result was 10.5. More data had made the answer worse, and nothing in the output said so.

### The first suspect

One of the lightcurves, from the PRISM mode, is far noisier than the others, and its depth disagrees with theirs by around 10%. Yesterday we named it as the likely cause. To test this, the fit was repeated without it, and gave 10.97. This is still wrong, and so PRISM was not to blame.

It was then a matter of changing one thing at a time. The treatment of the star's limb darkening made no difference, nor did the number of lightcurves fitted at once. Allowing the period to vary by more made the result worse, at 10.28 for two of the lightcurves.

### Folding with a period that nobody measured

The cause was in how the lightcurves were combined. TransitFit (Hayes et al., 2021), which performs the fit, has a mode known as folding. Each filter is first fitted by itself. The periods and mid-times from these fits are averaged, all of the lightcurves are laid on top of one another using the average, and the result is fitted again.

This works well when a filter has many transits, as is the case for TESS. Each JWST mode had seen a single transit, however, and one transit says nothing about how long the planet takes to return. In the first stage, each fit therefore gave back the period that it had been started with.

The two visits that we looked at most closely are 350 orbits apart. A small error in the period grows with each orbit, and by the time that both were projected to the same date, their mid-times disagreed by 390 seconds. The average satisfied neither. One lightcurve was folded 226 seconds to one side of where it belonged, and the other 166 seconds to the other.

A pair of transits which are out of step make a dip with sloping sides when they are combined. To the fit, this would look like a planet which takes longer to cross the edge of its star, and thus one that is on a closer orbit.

[![The distance of WASP-39 b is near 11.4 for each lightcurve alone and when they are fitted at once, and near 11.0 when they are folded first](/photos/firefly/2026-12-07-folding.webp)](/photos/firefly/2026-12-07-folding.webp)
<center><b>Figure 1:</b> The distance of the planet from single lightcurves, and from the two ways of combining them.</center>

### Fitting everything at once

The alternative is to skip the first stage, and fit every lightcurve together with one period. Each mid-time then has its say on the period at the same moment as on the shape. With the same data and the same starting values, two lightcurves gave 11.413 ± 0.018, and five gave 11.422 ± 0.016. With PRISM included the result was 11.416, which confirms that it had been harmless to the orbit.

The period changed as well. The two visits together imply 4.0552808 days, whereas the value in the NASA Exoplanet Archive is 4 times its own error away from this.

### What was changed

Firefly now counts the transits in each filter. If there are two or more filters, and none has at least three transits, everything is fitted at once, and a message says why. This is slower. For the five lightcurves it took 96 minutes instead of 56, on a machine that was also busy with other fits.

The count does not protect a mixture of telescopes, where TESS may have many transits and JWST only one. For this reason, each filter is also compared with the period and time that it was folded with, and a warning is given if they differ by more than three times the error. When this was applied to an older fit of TESS and JWST together, it found the JWST lightcurve 134 seconds out of step, which had not been noticed.

### What remains

Each of these fits was made once, and all of them are of a single planet. No paper that we know of describes this fault, and the explanation comes from reading the code. The limit of three transits is also a simple one. Three transits within a few days would pass, and could not measure the period either.

The disagreement in the depth from PRISM is a separate problem, and is not solved by any of this.

On 11 December, the way in which folding averages the period and the time was itself corrected, in our own copy of TransitFit.

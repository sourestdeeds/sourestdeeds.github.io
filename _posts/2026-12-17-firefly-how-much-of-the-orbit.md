---
title: 'Firefly: How Much of the Orbit to Keep'
tags: [firefly, transitfit, exoplanet, TESS, WASP-18 b]
layout: post
mathjax: false
categories: [Firefly]
description: The radius of WASP-18 b came out 2 per cent too large, because its lightcurves held more than the transit.
permalink: /blog/:title/
---

WASP-18 b is one of the easiest planets to measure. It is heavy, close to a bright star, and TESS has observed 224 of its transits. The radius from [Firefly](https://sourestdeeds.github.io/firefly/) nevertheless came out 2% larger than the published value, with an error so small that it could not be chance. Today we found out why.

### More than a transit

Firefly cuts the lightcurve of a star into pieces, each with one transit in it. Some of the data on either side has to be kept, as it shows how bright the star is when nothing is in front of it. A curve is fitted to this at the same time, to follow any slow change in the star or the telescope. This curve is a simple one, with a single bend at most.

How much is kept was set by the length of the transit, at 6 times its duration on each side. For most planets this is a small part of the orbit. WASP-18 b, however, goes around its star in less than a day, and 6 durations on each side is the whole of it.

The rest of the orbit is not empty. The planet passes behind its star, and its light is lost for a while. The side that faces the star is hot and bright, and it turns in and out of view. The planet also pulls the star slightly out of shape. Each of these changes the brightness by a few parts in ten thousand, in a pattern that a single bend cannot follow. The fit did what it could, and part of the error ended up in the depth of the transit.

There had been a sign of this. The residuals (what is left when the fit is subtracted) moved up and down by 250 parts per million in a regular way, where they should have looked like noise.

### Cutting the window

To test this, the same data was fitted again with less and less of it kept.

[![The radius falls from 0.0992 with the whole orbit to 0.0975 with 0.15 of the orbit on each side, and hardly changes below that](/photos/firefly/2026-12-17-window.webp)](/photos/firefly/2026-12-17-window.webp)
<center><b>Figure 1:</b> The radius of WASP-18 b compared with its star, against how much of the orbit is kept on each side of the transit.</center>

The radius falls as the window becomes narrower, from 0.0992 to 0.0975, and then almost stops changing. The middle of six published values is 0.0972. From this, the limit was set at 0.15 of the orbit on each side. A lower limit of 1.5 times the length of the transit was added, so that there is always something to compare it with.

This is a quicker calculation than a full fit, but it reproduces the results of the full fits closely. It was repeated for the other planets for which the limit changes anything, and none of them moved by more than 0.4 of its error.

### A number chosen from one planet

There is some support for a narrow window in the literature. Hayes et al. (2021) discard anything more than 2.5 durations from the transit, since a simple curve cannot follow what is there. They say nothing of planets with such short orbits, and the value of 0.15 has no published support. It comes from Figure 1, which is to say from one planet.

A limit that repairs the planet it was chosen on has not been shown to be a good limit. It still has to be tried on a full fit, and on planets that played no part in choosing it.

### What came later

On 18 December the full fit of WASP-18 b gave 0.09752 ± 0.00008. This is much closer to the analysis of the same data by Shporer et al. (2019), who modelled the whole orbit and found 0.09716, although a difference of 2.4 errors remains.

The same day we wrote down what should happen for planets that had not been used. The limit had to bring at least two of three other hot planets closer to their published values. By 19 December all three had been fitted. WASP-12 b was further away than before, and WASP-121 b and WASP-19 b did not change. The test was therefore not met.

The limit has been kept, since it did no harm to any planet and removes a clear error in one. What cannot be said is that it makes fits better in general, and the documentation says so.

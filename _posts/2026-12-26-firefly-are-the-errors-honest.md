---
title: 'Firefly: Are the Errors Honest?'
tags: [firefly, exoplanet, transit, TESS, simulation, uncertainty]
layout: post
mathjax: false
categories: [Firefly]
description: Transits of a known size were added to real data from TESS, and fitted 192 times. The sizes came out right on average, but the errors were too small by a third.
permalink: /blog/:title/
---

Every measurement should come with an error, and the error is a promise. If the size of a planet is given as 10 ± 1, the true size should lie between 9 and 11 for about 68% of such measurements. [Yesterday's post](/blog/firefly-fourteen-planets-twice/) compared the values from [Firefly](https://sourestdeeds.github.io/firefly/) with published ones. This cannot tell us whether the promise is kept, as nobody knows the true size of a real planet.

### Planets of our own

For planets that we make ourselves, the truth is known. We took real observations of eight stars from TESS, and added a transit to each in a part of the orbit where the real planet does not pass in front of the star. The noise is therefore real, along with everything else the star and telescope do. Only the planet is invented.

In total, 96 planets were added, each with a different size, distance and path across the star. Firefly was then given the name of the planet and the time at which to look. The catalogue values it began from are those of the real planet, and not of ours. All 96 were fitted twice, with two different settings, which took 12 hours.

### The values

On average, the values are right. The median size differs from the truth by 0.01%, and the distance of the planet from its star by 0.2%. There is one exception. For HD 3167 b, whose transit dims the star by only 0.03%, the planets came out 5% too large.

### The errors

The errors on the size are not honest. The truth lies within the error for 53% of the fits, where it should be 68%. To keep the promise, they would need to be a third larger. The errors on the distance are too small by around a tenth, and those on the path across the star are about right.

[![The error in the fitted size of each invented planet, in units of the reported error, for eight stars. For WASP-4 b and WASP-39 b, 9 of 12 lie within the error, but for HD 3167 b only 4 of 12](/photos/firefly/2026-12-26-honest.webp)](/photos/firefly/2026-12-26-honest.webp)
<center><b>Figure 1:</b> How far the fitted size of each planet is from the truth, in units of its error. The numbers on the right count those within the error. Two fits are far beyond the left edge.</center>

At a glance, we can see that it depends on the star. For WASP-4 b and WASP-39 b, 9 of the 12 planets lie within the error, which is as it should be. For the four stars with more scatter than the telescope accounts for, the share falls to 45%. This suggests that part of the problem is noise which the fit is not told about, though it does not explain all of it.

### Planets near the edge

Three planets were lost in both sets of fits. All were added to 55 Cancri, the brightest of the stars, and all pass close to its edge. The transits are plain to see in the data, yet the fits settled on a planet of between 40% and 80% of the true size. Firefly did at least report each of them as questionable or not valid.

### A fix that did not work

The test also found a fault in one of the checks. Firefly [measures how long a transit lasts](/blog/firefly-checking-with-a-stopwatch/), and questions any fit that disagrees. For the faint transits of HD 3167 b the measurement itself was often wrong, by 45% on average, so good fits could be questioned.

The obvious remedy is to skip the check for faint transits. Before trying it, we wrote down that it must still find the bad fits it was made for. It did not. Of six, only one would still be found, and so the check stays as it was. The documentation now says when not to trust it.

### What is next

The errors come first. Allowing each lightcurve some extra noise of its own is already possible for other telescopes, and these invented planets are a good way to find out whether it helps for TESS. Until then, anyone using Firefly should treat the error on the size as a third larger than stated.

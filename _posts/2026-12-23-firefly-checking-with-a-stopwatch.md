---
title: 'Firefly: Checking a Fit With a Stopwatch'
tags: [firefly, transitfit, exoplanet, transit duration, HAT-P-36 b, 55 Cnc e]
layout: post
mathjax: false
categories: [Firefly]
description: How long a transit lasts can be read from the lightcurve without fitting an orbit. It turns out to be a good way of catching a wrong one.
permalink: /blog/:title/
---

The best way to check a result is to obtain it in a second way, with a method that does not make the same mistakes. A paper by Janiak et al. (2026) gave a good example of why this matters. In one of their fits of HAT-P-36 b, the planet had a distance, a tilt and a radius that all looked reasonable, with small errors. Together, they describe a transit that lasts a quarter of an hour longer than the one in the data. Today we added this as a check to [Firefly](https://sourestdeeds.github.io/firefly/).

### Why the duration

How long a transit lasts is what a lightcurve measures best. It can be read from the folded data directly, with no need to know the orbit, the star or anything from a catalogue. The orbit from a fit also implies a duration. If the two disagree, the orbit is wrong, however small its errors are.

We first looked at whether the duration given by the NASA Exoplanet Archive could be used, as this would be simpler. It cannot. For half of 3,624 planets, the orbit in the archive implies a duration that is more than 10% from the one stated beside it, since the values often come from different papers. For 563 planets, the values imply no transit at all.

### Measuring it

The transit is described by a simple shape with two sloping sides and a curved floor, and the time between its edges is measured. A star is darker towards its edge, which hides the very beginning and end of the transit, and the measurement has to be corrected for this.

Its accuracy was tested with transits of a known length, added to real data from TESS. We asked for 90% of them to be right to within 3%, or 3 times the error. For clear transits that do not graze the edge of the star, the result was 99%.

The simulations did not find every problem. In the first version, the middle of the transit was held at the predicted time. For some JWST observations the prediction is minutes off, and a transit of 172 minutes was measured as 318. This only came to light when the check raised the alarm on 26 good fits.

### What it catches

The verdict now questions a fit if its transit differs from the data by more than 5% and 3 times the error.

[![The fitted transit is 1.25 and 1.21 times too long in two fits of HAT-P-26 b, and 1.11 in one of HAT-P-36 b, all above the limit of 5 per cent. A wrong fit of WASP-39 b is 3.9 per cent too long and is not caught](/photos/firefly/2026-12-23-duration.webp)](/photos/firefly/2026-12-23-duration.webp)
<center><b>Figure 1:</b> How much longer the fitted transit is than the one in the data, for four fits that are known to be wrong.</center>

Two fits of HAT-P-26 b with every telescope are off by more than 20%. They were known to have failed, yet none of the earlier checks had noticed. The fit of HAT-P-36 b by Janiak et al. is found as well. None of the 41 good fits in our standard set was questioned.

The test was only met in part. Three fits of WASP-39 b with a wrong orbit were supposed to be found, and only one was. The other two are too long by 3.9%. It would have been easy to lower the limit to include them, but a limit moved after seeing the result no longer tests anything. The lesson is that a wrong orbit can have almost the right duration, and that this check then sees nothing.

### A second way, from the star

For this reason, another check was added on the same day. How far a planet is from its star, in units of the radius of the star, follows from its period and the density of the star. This does not use the lightcurve at all.

It catches what the stopwatch cannot. All nine wrong fits of 55 Cnc e were questioned, as well as one of HD 3167 b, and none of the 145 good ones. As the catalogues also disagree on the stars, by more than 10% for around one in eleven, a fit is only questioned if it disagrees with all of them.

### What neither catches

Some fits of HAT-P-26 b with the wrong distance pass both checks, because the density of its star is only known to 12%. Fits which have the wrong radius but the right orbit are not found either. The limits are our own, and have no support in the literature.

Neither check changes a result. They only say that two ways of asking the same question gave different answers, and it is then for the user to find out which is wrong.

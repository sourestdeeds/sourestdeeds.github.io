---
title: 'Firefly: When Is the Next Transit?'
tags: [firefly, transitfit, exoplanet, TESS, ephemeris, ExoClock]
layout: post
mathjax: false
categories: [Firefly]
description: Two catalogues predict when planets cross their stars. We tested both on 3,944 transits that neither had seen.
permalink: /blog/:title/
---

Before a transit can be fitted, it has to be found. [Firefly](https://sourestdeeds.github.io/firefly/) takes the period of a planet and the time of one of its transits (together known as the ephemeris) from a catalogue, and counts forward to the dates on which the star was observed. A small error in the period is added again with each orbit, and after ten years the prediction can be off by hours. The question today was which catalogue to believe.

### Two sources

Until now the ephemeris came from the NASA Exoplanet Archive, which lists published values for every planet. The alternative is ExoClock (Kokori et al., 2025), a project in which professional and amateur astronomers observe transits in order to keep the times up to date. Its latest catalogue has 620 planets, from around 30,000 measurements.

For 116 of the 772 planets in both, the two disagree by more than their errors allow. In 126 cases, the period and the time given by NASA were also found to come from different papers, which makes the error of any prediction too small.

### A test that neither could have prepared for

It would be of little use to compare the catalogues with old transits, as these may have been used to make them. All of the lightcurves in the ExoClock catalogue were taken before the end of 2023, however, and TESS has continued to observe since. We therefore kept the planets for which both ephemerides are older than 2024, predicted every transit that TESS should have seen from 2024 onwards, and measured when each took place.

The rules were written down before anything was scored. For ExoClock to become the default, it had to be closer in at least 60% of the planets on which the two disagree.

Of 11,928 predicted transits, 4,341 could be timed. After setting aside the planets whose transits are known to be irregular, this left 3,944 transits of 318 planets.

[![Bar chart of the error in the predicted time. For a typical planet it is 1.7 minutes for ExoClock and 7.3 for NASA, and on average 6.9 and 35.5](/photos/firefly/2026-12-12-clocks.webp)](/photos/firefly/2026-12-12-clocks.webp)
<center><b>Figure 1:</b> How far the predicted time of a transit was from the measured one, for 318 planets.</center>

### The result

ExoClock was closer for 96% of the 48 planets on which the two disagreed, and for 85% of all of them. A typical prediction was off by 1.7 minutes, compared with 7.3 for NASA.

The errors stated by both catalogues are too small. Those of ExoClock would have to be about 2 times larger to describe the differences that we found, and those of NASA about 5 times. We had asked for a factor of at most 2 for ExoClock, and it came to 2.05. In accordance with the rule, its errors are now multiplied by this number before they are used.

There are exceptions. NASA was closer by more than 2 minutes for 8 planets, and for one of these, TOI-640 b, ExoClock was off by 29 minutes.

### A rule that earned nothing

It seemed sensible to choose between the two for each planet, by taking whichever states the smaller error. This was tested alongside, and on the planets where they disagree it was better than always using ExoClock by 0.34 ± 0.63 minutes. As this is less than its own error, by the criterion set beforehand the rule was not worth having.

A simpler version has been kept all the same, for a reason that the test could not measure. A catalogue is only as good as the people who maintain it, and either of these could stop being updated. Firefly will use ExoClock, unless the transits in the data themselves clearly favour NASA. On the data that we have today, this never happens. When we imitated an ExoClock that had drifted by 2 hours, for planets on which NASA is right, it switched to NASA for 83% of the transits. For a drift of 15 minutes it did so for only 10%. It is a guard against a large error, and not a small one.

### What this does not show

The best ephemeris of all was the one measured from the data itself, where there was enough of it, with a typical error of 1.3 minutes. This was only possible for 43 planets.

The test is also one of times, and not of fits. Whether a better starting time gives a better planet has to be shown separately.

On 15 December this was done, with 14 planets fitted again. All 11 of those that could be judged were as good as before, although for HAT-P-26 b this was only established after a repeat of the earlier fit had shown how much its result varies by itself. ExoClock has been the default since.

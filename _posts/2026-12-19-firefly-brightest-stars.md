---
title: 'Firefly: Why the Brightest Stars Lost Their Planets'
tags: [firefly, transitfit, exoplanet, TESS, nested sampling, 55 Cnc e]
layout: post
mathjax: false
categories: [Firefly]
description: For some of the best data that we have, the fit returned a flat line. The more precise the data, the more easily it happened.
permalink: /blog/:title/
---

Bright stars give the best lightcurves, and should be the easiest to fit. For three of them, 55 Cnc, KELT-11 and WASP-127, [Firefly](https://sourestdeeds.github.io/firefly/) returned a planet that does not pass in front of its star at all. The transits are in the data, as others have measured them. This post describes how the fit missed them.

### What a failed fit looks like

In every one of these fits, a number of the lightcurves had also been placed at the wrong brightness, by more than 5%. In fits that found the transit, this never happened. The two had to be connected, and the connection was in how the brightness of each lightcurve is set.

A lightcurve from a telescope is in units of its detector, and has to be divided by the normal brightness of the star. TransitFit (Hayes et al., 2021), which performs the fit, does not assume this number. It lets it vary for each lightcurve, anywhere between around half and 1.5 times the right value.

### A needle in a haystack

The fit uses nested sampling, which begins by trying a large number of points at random, 800 in our case, and then moves step by step towards the better ones. At the start, every guess for the brightness is wrong. For ordinary data, a guess that is off by 10% is poor, but not hopeless. For very precise data it is a disaster, as each point is then hundreds of times its error away.

There is one kind of solution that avoids this. If the planet misses the star, the model is a flat line, and TransitFit gives any flat line the same fixed, bad score. This was presumably meant to discourage it. For a precise lightcurve, however, a transit at slightly the wrong brightness scores even worse. The sampler finds that a planet which misses is the best it has seen, and as every such planet scores the same, there is nothing to lead it away.

It can be calculated how close the brightness has to be for a transit to win.

[![Bar chart. For 55 Cnc e and KELT-11 b the level has to be within 1.3 and 1.6 per cent. The three planets that failed have among the smallest values, and twelve others have 15 per cent or more](/photos/firefly/2026-12-19-level.webp)](/photos/firefly/2026-12-19-level.webp)
<center><b>Figure 1:</b> How far the brightness may be from the right value before a flat line scores better than the transit.</center>

For 55 Cnc e it is 1.3%, for every lightcurve in the group at once. With four in a group, only one guess in two million would do, and 800 are made. A review by Buchner (2023) describes the same weakness of the method in general terms.

The three planets that failed are among the four most demanding. The fourth, WASP-18 b, has a much deeper transit.

### The test

An explanation found by looking at old results may only be a good story. If it is right, then restricting the brightness to within 5% of the middle of the data should bring back all three planets, and should change nothing for planets that were never affected.

| Planet | Transit found before | Transit found with the limit |
| --- | --- | --- |
| 55 Cnc e | No | Yes |
| KELT-11 b | No | Yes |
| WASP-127 b | No | Yes |
| WASP-39 b (control) | Yes | Yes, with the same result |

All three came back. Two other conditions had been written down, and were not met by every planet. The fits were to take no more than twice as long, and two of them took longer. A fit that finds the transit has more work to do than one that gives up early.

The other concerned 55 Cnc e, which was to end closer to its published values, and did not. Its radius is now right, but its distance from the star is 2.6 times the radius of the star, where 3.5 is published. The lightcurves themselves appear to prefer this, and we do not know why.

An even tighter limit of 1% was also tried, and failed for a simple reason. The brightness of a star differs between the periods in which TESS observes it by more than 1%, and so the limit excluded the right answer.

### What came later

The obvious improvement is to divide each lightcurve by its own middle value, and apply the limit to each. On 20 December this was tested, and two of the three planets were lost again. On 22 December the reason was found. Another setting had been changed at the same time, which allows for slow trends in the brightness, and it had been made so wide that it created the same needle once more.

With that corrected, the limit became the default for TESS on 24 December. Of 11 planets fitted with and without it, 10 passed the test. KOI-94 d missed it by 1.03 where 1 was allowed, and passed when it was repeated.

---
title: 'Firefly: A Circle or an Ellipse?'
tags: [firefly, transitfit, exoplanet, eccentricity, HAT-P-26 b]
layout: post
mathjax: false
categories: [Firefly]
description: A transit says almost nothing about the shape of an orbit. When the fit was allowed to choose, it chose an ellipse that another telescope rules out.
permalink: /blog/:title/
---

The orbit of a planet can be a circle, or an ellipse in which it moves faster when close to its star. How far an ellipse departs from a circle is known as its eccentricity, where 0 is a circle. For HAT-P-26 b, the NASA Exoplanet Archive gives 0.12 ± 0.06. Until now, [Firefly](https://sourestdeeds.github.io/firefly/) took any value such as this as an invitation to let the eccentricity vary in the fit. This post looks at why that was a mistake.

### Two fits that went wrong

HAT-P-26 b is a planet close in size to Neptune, for which we have transits from TESS, JWST, Hubble and telescopes on the ground. When all of these were fitted together, two separate runs settled on an eccentricity of 0.49 and 0.50. The distance of the planet came out as 9.1 and 9.3 times the radius of its star, where the published value is 12.51 ± 0.07 (A-thano et al., 2023).

With the orbit fixed as a circle, two runs gave 12.29 and 12.22.

### Why a transit cannot tell

A transit lasts for a few hours out of an orbit of several days. What it measures is how fast the planet crosses the star. A planet on an ellipse crosses faster or slower than it would on a circle of the same size, but so does a planet on a circle around a star of a different density. The two effects cannot be told apart from the lightcurve (Dawson and Johnson, 2012).

As such, the eccentricity in our fits was not being measured at all. It was free to absorb anything else that did not fit, such as small differences in timing between the telescopes. Which of these it was, we have not found out.

### An independent check

There is a way to test the result with data that the fit had not seen. Half an orbit after the transit, the planet passes behind the star. On a circle this happens exactly halfway. On an ellipse it is usually early or late. The Spitzer telescope observed this for HAT-P-26 b, at 0.5011 of the orbit (Wallack et al., 2019).

[![Spitzer saw the planet pass behind its star at half of the orbit, as a circular orbit predicts. The eccentric fits predict 0.79 and 0.80, and the value in the archive 0.55](/photos/firefly/2026-12-10-eclipse.webp)](/photos/firefly/2026-12-10-eclipse.webp)
<center><b>Figure 1:</b> When HAT-P-26 b should pass behind its star for each orbit, compared with the observation by Spitzer.</center>

Our eccentric orbits predict 0.79 and 0.80, which is 30 hours late. They were not a second possibility, but simply wrong. Even the value in the archive predicts 0.55, and is excluded by a wide margin.

### When to believe an eccentricity

A measured eccentricity cannot be below 0, and so an uncertain one tends to come out too large. For this reason, a value is usually only considered significant when it is at least 2.45 times its own error (Lucy and Sweeney, 1971, as quoted by Bonomo et al., 2017). For HAT-P-26 b it is 2 times.

Firefly now applies this rule to any fit that uses more than TESS. If the eccentricity in the archive is below 2.45 times its error, the orbit is fixed as a circle, and a line in the output says so. This changes 896 of the 1,799 planets for which it had been left free. If the value is significant it is still fitted.

It is worth being clear about how far the evidence goes. A circle is the usual assumption when nothing measures the eccentricity, but the argument for it in the papers is made for heavier planets on closer orbits. HAT-P-26 b is not one of them, and neither are 763 of the 896. Fixing the orbit also makes the errors of everything else smaller than they should be, as they no longer include the possibility that the orbit is an ellipse.

### The test

We had asked for one thing before the change was made: that the fit of HAT-P-26 b should succeed with no settings changed by hand, and with a distance within 2 errors of the published value. The first run did not. It gave 11.77 ± 0.13, which is 5 errors away. The data and the starting values were the same as in the earlier runs that had worked, and so something other than the eccentricity is still at fault.

### What came later

On 11 December a second run gave 12.28 ± 0.14, which passes, and thus the test was met in one run of two. The remaining fault was found the same day in how the transits were being folded. With that corrected, two further runs gave 12.46.

On 19 December, the rule was extended to fits which only use TESS, for which the orbit is now a circle unless the user asks otherwise. Without this, WASP-12 b had been given an eccentricity of 0.079 ± 0.020 by its transits alone, and a distance outside the published range.

---
title: 'Firefly: Leaving Out What Nobody Asked For'
tags: [firefly, transitfit, exoplanet, nested sampling, marginalisation, HD 3167 b]
layout: post
mathjax: false
categories: [Firefly]
description: Most of what a fit has to find has nothing to do with the planet. We tried to remove it with algebra, and wrote down beforehand what would count as success.
permalink: /blog/:title/
---

A transit is described by seven numbers, including the radius of the planet, its distance and the tilt of its orbit. A fit has to find many more than that. Every lightcurve also has a brightness, and a slope and a bend to follow slow changes in the telescope. For 100 transits this is 300 additional numbers, and nobody wants to know any of them. They are known as nuisance parameters, and yesterday they were found to be the reason that some of our fits fail. Today we tried to do without them.

### Removing them with algebra

The nuisance parameters enter the model in a simple way. For a given planet, the lightcurve is the transit multiplied by one number, plus a slope and a bend multiplied by two others. For a problem of this form, the best values can be calculated directly, and so can the result of averaging over every other value that they might have taken. The sampler then only has to search for the planet.

At present, TransitFit (Hayes et al., 2021) fits the lightcurves in small groups, with 17 to 35 numbers in each, and combines them afterwards. With this method, all of them can be fitted at the same time with seven.

A test version was written outside of [Firefly](https://sourestdeeds.github.io/firefly/), along with a list of what it would have to achieve. The list was written before any fit was run.

### What worked

- The algebra agrees with a numerical calculation.
- For three planets on which the present method works, WASP-4 b, WASP-12 b and WASP-39 b, the results are the same to within their errors, and inside the range of published values.
- For HD 3167 b, a small planet which the present method had placed at the wrong distance in two runs of three, three runs with different random numbers all fell within the published range.
- For 55 Cnc e, a transit was found without any limit on the brightness. The distance is still wrong, however, at 2.8 instead of 3.5. This was useful to learn, as it means that the nuisance parameters are not the cause.

### What did not

The most important question for any method is whether its errors are right. To find out, 20 sets of data were made on the real observation times of HD 3167 b, each with the same known planet and new noise. The true value should lie within the error in 68% of them. For 20 sets this means 14 or so, and we accepted anything from 9 to 18.

[![The true radius lay within the error in 15 fits of 20 and the distance in 14, both in the accepted range of 9 to 18. The inclination was within it in all 20](/photos/firefly/2026-12-20-calibration.webp)](/photos/firefly/2026-12-20-calibration.webp)
<center><b>Figure 1:</b> How often the true value was within the error, for 20 simulated sets of data.</center>

For the radius and the distance, it was 15 and 14. For the inclination (the tilt of the orbit) it was all 20. This may seem to be good news, but an error that always contains the truth is too large, and does not describe what the data knows. The value reported for the inclination was also below the truth in every one of the 20.

There is a likely reason, which has not been tested. An orbit cannot be tilted beyond 90 degrees. For a planet close to this limit, the possible values stretch out on one side only, and their middle is pulled away from the truth.

A second condition was also missed. The new errors were expected to be larger than the present ones, which leave out the uncertainty of the brightness. Of nine errors eight were, and those of the radius were twice as large. The ninth was 4% smaller. This hardly matters, but it is not what was written down.

### Where this leaves the idea

By the rules that we set, the method is not ready, and thus it has not been added to Firefly. The simulated data was for one planet, and a deep transit may behave differently. No claim is made that it is faster either, since the fits were run beside other work.

What it did show is that the present errors for the radius may be too small by a factor of around 2, as they are found with the brightness already fixed. This is worth knowing, whichever method is used in the end.

On 22 December, the disagreement between the runs of HD 3167 b was traced to a different cause, which was the number chosen to represent each fit. That is described in [a post of its own](/blog/six-fits-of-one-planet/).

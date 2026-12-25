---
title: 'Six Fits of One Planet, and Why They Disagreed'
tags: [firefly, exoplanet, nested sampling, posterior, TESS]
layout: post
mathjax: true
categories: [Firefly]
description: The same code and the same data put one small planet at two different distances from its star. The sampling was right, and the number that was reported was not.
permalink: /blog/:title/
---

HD 3167 b is a small planet with a very shallow transit. When fitted with [Firefly](https://sourestdeeds.github.io/firefly/), my pipeline for fitting the transits of exoplanets, the same settings gave its distance from the star as 2.5 times the radius of the star in one run and 4.8 in the next. The published value is 4.48. This post describes how the cause was found, which was not what we expected.

### The wrong explanation

The first explanation was that there are two solutions, and that the sampler lands in one or the other by chance. This is a common problem. A planet that crosses the centre of its star slowly can look much the same as one that crosses near the edge quickly, and for a shallow transit the light curve hardly tells them apart.

To test this, each finished run was fitted again at a series of fixed positions on the star, from the centre to the edge, in search of a second solution. The method was judged by criteria written down beforehand. It failed one of them, as it raised the alarm for 14% of the fits that were close to the published values, where at most 10% had been asked for. For that reason it was not added to Firefly.

It had, however, shown something more useful. There were not two solutions at all. Between the centre of the star and nine tenths of the way to its edge, the quality of the fit changed by about 1 in chi-squared, which is next to nothing. There was a single long valley, almost flat along its floor.

### One posterior, six answers

Nested sampling returns a large number of samples, each with a weight. Together they describe the posterior, which is how probable each value is given the data and the priors. If the sampler had been at fault, the posteriors of the six runs would have been different.

They were not. The posterior was calculated separately for the data of each run, on a grid and without a sampler. For all six, the middle value lies between 4.19 and 4.36, with an error of about 0.5.

[![For six runs, the middle of the posterior is close to the published value of 4.48 each time, whereas the reported value is near 2.5 to 3.2 in four runs and 4.8 in two](/photos/posts/six-runs/hd3167.webp)](/photos/posts/six-runs/hd3167.webp)
<center><b>Figure 1:</b> The value reported by each run, and the posterior calculated from the same data.</center>

The fault was in which number was reported. The value given as the best was the single sample with the highest likelihood. Where there is a clear peak, this is a reasonable choice, since the best sample is close to the middle. On the floor of a flat valley, the noise in the data decides which sample is a fraction better than the others, and it can be anywhere along it. The likelihood also leaves out the prior, and so a value that the prior considers improbable can still be chosen.

The signs had been there to see. The errors recorded for the first run were +1.76 and -0.11. An error of that shape says that the value sits at the very edge of its own distribution.

### The correction

Firefly now reports the median of the posterior, with the 16th and 84th percentiles as its errors. The samples have to be weighted when this is done, as nested sampling visits the improbable regions many times. In a test with a valley of known shape, the weighted median was within a tenth of an error of the exact value for ten different seeds, and without the weights it was not.

Two new runs of HD 3167 b gave the following:

| | Median | Highest likelihood |
| --- | --- | --- |
| Run 1 | 4.32 +0.25 -0.55 | 2.78 |
| Run 2 | 4.52 +0.26 -0.63 | 4.80 |

The medians are 0.20 apart, whereas the old values would have been 2.0 apart. For three planets with deeper transits (WASP-39 b, WASP-43 b and WASP-4 b), the two numbers agree to within half an error, so little changes where the data is good.

### What this does not solve

It would be easy to conclude that the right answer has been recovered, and that would be saying too much. The light curves alone allow HD 3167 b to cross almost anywhere on the star. That the median comes out close to the published value is partly because the prior is centred there. When the data says little, a sensible number from a fit may only be the prior repeated. The errors are what show this, and for this planet they are wide.

The planet 55 Cnc e is not helped either. There, the likelihood itself prefers the wrong distance, and the reason is still not known.

The lesson I take from it is a simple one. A fit does not return a number, but a distribution, and the choice of how to summarise it is part of the analysis. The record of this work, including the test that failed, is in the [design decisions](https://sourestdeeds.github.io/firefly/design-decisions.html) of the project.

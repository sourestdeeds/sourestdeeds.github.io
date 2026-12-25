---
title: 'Are Planet Radii From TESS Too Small?'
tags: [firefly, exoplanet, TESS, radius, bias]
layout: post
mathjax: true
categories: [Firefly]
description: A recent paper finds that radii which rest on TESS are about 6 per cent too small. I compared 21 of my own fits with papers from before TESS.
permalink: /blog/:title/
---

Han et al. (2025) compared the radii of planets in the literature with their own, and found that those which make use of TESS are 6.1% too small on average. Those which do not make use of it were not. They suspect the way in which the light of neighbouring stars, which fills in part of the dip, was allowed for. My own pipeline, [Firefly](https://sourestdeeds.github.io/firefly/), fits TESS lightcurves, and thus the question is whether its radii are too small as well.

### A comparison that cannot fool itself

What a transit measures is the radius of the planet divided by that of the star. To test it, we need published values that do not depend on TESS. The first data from TESS was made public in December 2018, and so any paper dated 2018 or earlier can be taken to have been made without it.

It was decided in advance what the result would mean, before the table was made:

- If the median difference was below -3% by three times its error, the radii are too small, as in the paper.
- If it was above -3% by the same margin, they are not.
- Anything in between, or fewer than 12 planets, would be undecided.

Writing this down first matters. With 21 planets and a spread of several percent, it is easy to find a reason to leave one out once the answer is known.

For each planet, the median of all my saved fits that had passed Firefly's own checks was compared with the median of the older papers, taken from the NASA Exoplanet Archive.

### The result

[![The difference for each of 21 planets. All but one are within 4 per cent of zero, and KELT-11 b is 10 per cent too small](/photos/posts/tess-radii/difference.webp)](/photos/posts/tess-radii/difference.webp)
<center><b>Figure 1:</b> The radius of each planet from TESS, compared with papers from before TESS. The dotted line is where the points would lie if all were too small by 6.1%.</center>

The median difference is -0.7 ± 0.6%. This is well above -3%, and thus Firefly's radii are not too small in the way the paper describes. Of the 21 planets, 20 agree to within 4%.

The exception is KELT-11 b, which is 10% smaller than in the older papers. It would have been convenient to remove it. Two other groups who fitted the TESS data alone found the same small radius, however, so the disagreement appears to be between TESS and the older measurements, and not within my fit. Its cause is not known.

### Light from other stars

The suggested cause was tested separately. If neighbouring stars were filling in the transits, planets with no bright neighbour should not be affected. The offset in the numbers of Han et al. is just as large (6.2 ± 0.5%) for the 111 planets with less than 2% of light from known neighbours. Known neighbours are therefore not the cause, although a companion too close to its star to be in the catalogue could still be.

This leaves a puzzle. The paper sees an effect, the data that I fit does not show it, and the most obvious explanation has been excluded.

### Why both can be true

The two samples are different, and it is here that the comparison has its limits:

- My planets are bright and well studied, and mostly large. They were known before TESS was launched, which is the only reason that a comparison is possible.
- Most of those in Han et al. were discovered by TESS. By definition they have no measurement from before it.
- Planets that are found because their dip was just deep enough are not a fair sample, and this could affect one group and not the other. I have not tested this.

The result therefore says that the TESS lightcurves, fitted in this way, return the radii that were known before for planets that are easy to measure. It does not say that the paper is wrong, and it cannot say anything of the small and faint planets for which TESS is the only source.

There are two smaller cautions. The rule that a paper of 2018 or earlier did not use TESS comes from the date alone, and was not checked paper by paper. The apparent radius of a planet also depends slightly on the colour of the light, and the older papers made use of many filters.

A result such as this adds nothing to the code. No setting was changed, and the only outcome was a paragraph on the page of [limitations](https://sourestdeeds.github.io/firefly/limitations.html). It is still worth having, since the alternative was to correct every radius for a problem that these fits do not have.

### Reference

- Han et al. (2025), [arXiv:2506.19985](https://arxiv.org/abs/2506.19985).

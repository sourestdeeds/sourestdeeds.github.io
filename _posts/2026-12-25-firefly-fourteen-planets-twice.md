---
title: 'Firefly: Fourteen Planets, Twice'
tags: [firefly, exoplanet, transit, TESS, validation]
layout: post
mathjax: false
categories: [Firefly]
description: Fourteen planets were fitted twice using only their names. Every transit was found, but two of the six targets set beforehand were missed, one of them because the worst fits had scored well.
permalink: /blog/:title/
---

The aim of [Firefly](https://sourestdeeds.github.io/firefly/) is for a fit to be right when the user provides nothing but the name of the planet. Much has changed in the last two weeks, with each change tested by itself. This does not show that they work together. We therefore fitted 14 well-known planets from the beginning, with every setting left at its default, and then did so again.

### Rules before results

Six targets were written down before the first fit was started. They compare the new fits with those of the same planets on 13 December. Each round took around 11 hours, and every planet was fitted to all of its data from TESS.

- Every planet has a transit, in both rounds. **Met.**
- At least as many values are close to the published ones as before. **Not met.**
- The typical difference from the published values is smaller. **Met.**
- No planet that was fitted well before is now worse. **Met.**
- Firefly questions any fit which is far from the published values. **Not met.**
- The two rounds agree. **Met.**

### What improved

On 13 December, three of the 14 fits had missed the planet altogether. These were 55 Cnc e, KELT-11 b and WASP-127 b, all of which orbit bright stars. The reason was [found later](/blog/firefly-brightest-stars/), and all three are now found in both rounds.

[![The difference between the fitted and published radius of 14 planets on 13 and 25 December. WASP-127 b moves from 47% too small to 1% too small, and 55 Cnc e from 23% too large to 3% too large](/photos/firefly/2026-12-25-fourteen.webp)](/photos/firefly/2026-12-25-fourteen.webp)
<center><b>Figure 1:</b> The difference from the published radius (relative to the star) for each planet, before and after.</center>

The median difference in the radius has fallen from 1.8% to 1.2%. For the distance of the planet from its star it has fallen from 2.3% to 2.0%, and for the tilt of the orbit from 0.7% to 0.5%. The two rounds agree to within their errors for every planet, and to within half of the error for 12 of them.

### How to fail by improving

The second target is the interesting one. We counted how many of the 56 values lie within 1 and 2 errors of the published ones. Within 1 error the count rose from 39 to 42. Within 2 errors it fell from 53 to 50.

The three failed fits are to blame, though not in the way one might expect. A fit which has missed the planet knows very little, and says so with enormous errors. The old radius of WASP-127 b was 47% too small, yet its error was so large that it counted as close. Now that the planet is found, the error is over 100 times smaller. The radius is 1% from the published value, which is just over 2 errors, and so it counts against us.

It would be easy to say that the target was a poor one, and it was. But it was chosen beforehand, and it stays on the record as missed. The third target was added for this reason, as a difference in percent cannot be improved by being uncertain.

### What is still wrong

The fifth target was missed fairly. The radius of KELT-11 b is 10% below the published value, and the distance of WASP-43 b is 3 errors from its own. In both cases Firefly reported that no inconsistency was found. The published radius of KELT-11 b does not come from TESS, and the two may simply disagree. For 55 Cnc e the distance is 20% too small, for a reason we do not know, but here Firefly did question the result.

As the second round repeats all of these, they are not due to chance. This is useful to know, since fitting again will not help.

### What is next

These tests show whether the values are right, but not whether the errors are. For this, transits of a known size are now being added to real data, to count how often the true value lies within the error. Similar tests in the past suggest that it will not be often enough.

In the meantime, an early version of Firefly can be installed with <span style="font-family:monospace;">pip install firefly-transitfit</span>. Should you try it on a planet you know well, I would like to hear how it does.

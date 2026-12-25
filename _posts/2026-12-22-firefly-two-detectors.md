---
title: 'Firefly: Two Detectors, One of Them Missing'
tags: [firefly, transitfit, exoplanet, JWST, NIRSpec, WASP-107 b]
layout: post
mathjax: false
categories: [Firefly]
description: For most observations with one mode of JWST, half of the light was being thrown away because of a few bad colours.
permalink: /blog/:title/
---

The NIRSpec instrument on JWST splits the light of a star into its colours, and in its sharpest modes these fall on two detectors side by side. When we looked at which public observations [Firefly](https://sourestdeeds.github.io/firefly/) could read, one of the two was missing nearly every time. This post describes where it had gone, and how it was brought back.

### A sum with a few bad terms

To measure a transit, the light of all colours is added together into what is known as a white-light curve. The archive of the telescope provides these ready-made, and Firefly made use of them. According to the documentation, each is a simple sum over every colour.

Our survey of the archive found that this fails for the first detector. At its red end are a few channels (narrow bands of colour) that receive almost no light, and for which the brightness cannot be calibrated. Their values are meaningless, and also enormous. They are larger than all of the good channels together, and so the sum is a sum of errors.

As a result, none of the 24 observations in one mode (G395M), which only uses the first detector, could be read. In another (G395H), 115 of 118 were left with only the second detector.

### Adding it up again

The remedy is to go back to the spectra and leave the bad channels out. The difficulty is in deciding which are bad without looking at the answer. If the channels were chosen because they give a good transit, the transit would no longer be a measurement.

The rule which we settled on compares each point in time with the next. A channel is left out if it jumps from one moment to another by more than 5 times as much as a typical channel. A transit is slow and smooth, and does not affect this at all. To be sure, a false transit of 2.3% was multiplied into a real observation. The same channels were left out as before, and it was recovered to within 0.02%.

No published source gives a limit of 5. It was chosen on one observation, for which anything between 3 and 20 leaves out the same 24 channels of 1,299.

### Testing it where the answer is known

For most observations, the ready-made curve is good. This allows a test, as our own sum should then give the same depth. We asked for agreement to within 1.2%, which is how far apart six teams were who had each analysed the same observation. For the seven curves that were to decide, the largest difference was 0.19%.

The mode that could not be read was then tried. All 24 observations gave a lightcurve. In 15 of them a clear transit was expected, and 14 of these had the depth that they should.

[![Two lightcurves of one transit of WASP-107 b with the same shape. The upper is from the first detector and was rebuilt, and the lower is ready-made from the second](/photos/firefly/2026-12-22-detectors.webp)](/photos/firefly/2026-12-22-detectors.webp)
<center><b>Figure 1:</b> A transit of WASP-107 b seen by both detectors. The lower curve has been shifted down for clarity. These are the curves that were used in the fit of the following day.</center>

For the two planets with both detectors, WASP-107 b and GJ 1214 b, the recovered curve is 0.8% deeper than the other. Some difference is expected, as the atmosphere of a planet blocks more light in some colours than in others.

### Where it does not work

The method was also tried on the PRISM mode, where the depth was off by 1.7%, and so it is not used there. We later found that the fault was in the comparison. The ready-made curve contained 31 stray points which moved its depth, whereas ours had one. The test had been written down, though, and it was not met.

There is also no reason to replace what works. Firefly only builds its own curve where the ready-made one cannot be used.

### What came later

On 23 December, two planets were fitted with the new curves. For WASP-107 b, the radius from the two detectors agrees to within 0.3%, and the orbit agrees with the published one. The curve from the first detector has slow bumps that the fit does not follow, however, which are larger than the limit that we had set. They were also present when the channels were added up in other ways, and so they are in the data. As such, the errors from this detector are somewhat too small.

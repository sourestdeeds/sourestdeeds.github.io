---
title: 'Firefly: A Program That Grades Its Own Work'
tags: [firefly, transitfit, exoplanet, verdict, diagnostics]
layout: post
mathjax: false
categories: [Firefly]
description: Every fit now ends with a verdict. It recognises every fit that found no transit, and misses about a third of those that are wrong in other ways.
permalink: /blog/:title/
---

A fit always returns a number. Whether that number means anything is left to the user, who has to know what to look for among a dozen warnings and plots. The aim of [Firefly](https://sourestdeeds.github.io/firefly/) is to need nothing but the name of a planet, and so this is not good enough. From today, each fit ends with a verdict and the reasons for it.

### What a wrong fit looks like

Before writing any rules, we looked at 181 fits that had been saved, for 14 planets whose published values are well established. The question was which signs separate the good from the bad.

For one kind of failure it was simple. In 22 fits, the planet did not pass in front of the star at all. The radius of these planets was at most 5 times its own error, whereas for every good fit it was 36 times or more. There is nothing in between, and any limit in the gap will do.

The other kind is more difficult, as most of these fits look healthy. HD 3167 b had been placed at the right distance in some runs and at the wrong one in others, and how well the lightcurve was matched is almost exactly the same in all of them. KELT-11 b had a radius 10% below the published one, with every sign in order.

From this we drew one conclusion that shaped the rest. A fit can tell that it has failed, but often cannot tell that it is biased.

### Three grades

The verdict is one of the following:

- Do not use, where the fit is not of a transit.
- Caution, where something suggests that the values or their errors may be off. Examples are noise that is larger than stated, or an inclination that the data hardly restricts.
- No problem found.

The last was chosen with care. It would have been natural to call it good, or trusted. As a wrong fit can pass every check, that would promise something which the program cannot know. The verdict also never compares the result with the published value, even though this is printed beside it. A check which only passes results that agree with what is already known would be of no use for a planet that is not.

### How well does it do?

[![Of 22 fits with no transit, all are graded do not use. Of 29 fits far from the published values, 4 are graded do not use, 14 caution and 11 no problem found. Of 130 near them, 42 are graded caution and 88 no problem found](/photos/firefly/2026-12-21-verdict.webp)](/photos/firefly/2026-12-21-verdict.webp)
<center><b>Figure 1:</b> The verdict on 181 saved fits, by how close each is to the published values.</center>

All 22 fits without a transit were recognised, and no good fit was rejected. Of the 29 that were far from the published values for another reason, 11 were given the best grade. This is the number to remember. If the verdict says that no problem was found, there may still be one.

The same figure shows a second weakness. A third of the good fits were given a caution that they did not deserve, for the most part because the noise was above the stated errors.

### A test on the answers

This result should not be given much weight. The rules were chosen by looking at these fits, and so scoring them again only shows that the program does as it was told. It is comparable to setting an exam after having seen the answers.

For this reason, two further tests were written down. The first is a prediction for fits which had not finished at the time. WASP-4 b should be given no problem found twice, and HD 3167 b caution twice. The second is to hide planets of a known size in real data. If the fits that are given a caution are not wrong at least twice as often as the others, that grade will be removed.

There is also a question of who marks the examiner. Four of the 11 missed fits are of KELT-11 b. An independent team found the same small radius from the same telescope (Colón et al., 2020), and so the fits may be right, and the published average wrong. The score has been left as it was.

### What came later

On 22 December all four predictions came true, although four is a small number. The wording was changed on the same day, and the grades are now no valid solution, questionable solution and no inconsistency found. The test with hidden planets is still to be made.

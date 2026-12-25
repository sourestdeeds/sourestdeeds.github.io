---
title: 'The Bootstrap and the Depth of a Transit'
tags: [firefly, bootstrap, transit, correlated noise, simulation]
layout: post
mathjax: true
categories: [Firefly]
description: The bootstrap finds the error of a measurement without a formula. With noise that is correlated in time it finds less than half of it, and the usual remedy only recovers part.
permalink: /blog/:title/
---

When a planet passes in front of its star, the star becomes slightly fainter. The depth of this dip gives the size of the planet, and is of little use without an error. The bootstrap is a way to find an error from the data itself, with no formula and few assumptions. This post tests it on simulated transits for which the right answer is known, first with simple noise and then with noise of the kind that telescopes produce. The second case matters for [Firefly](https://sourestdeeds.github.io/firefly/), my pipeline for fitting transits, whose errors are probably too small for the same reason. It takes each point to be independent of the next.

### The bootstrap

The idea is to ask how much the result would change if the measurement were repeated. As it cannot be, the data is made to stand in for it. The steps are as follows:

- Fit the transit, and subtract it to leave the residuals (the noise).
- Draw a new set of residuals at random from the old ones, with some used more than once and others not at all.
- Add them back to the fitted transit, and measure the depth again.
- Repeat this 1,000 times. The spread of the depths is the error.

```python
import numpy as np

rng = np.random.default_rng(1)

def depth(flux, inside):
    return flux[..., ~inside].mean(-1) - flux[..., inside].mean(-1)

def bootstrap(flux, inside, block=1, repeats=1000):
    n = len(flux)
    model = flux[~inside].mean() - depth(flux, inside)*inside
    noise = flux - model
    start = rng.integers(0, n - block + 1, (repeats, -(-n//block), 1))
    index = (start + np.arange(block)).reshape(repeats, -1)[:, :n]
    return depth(model + noise[index], inside).std()
```

For now, <span style="font-family:monospace;">block</span> is 1, which means that single points are drawn.

### White noise

Each simulated transit has 300 points, 100 of which are inside the dip. The depth is 1 part per thousand, and the noise of each point is the same size. If the noise is white (each point is independent of the others), the error of the depth is known exactly, in parts per thousand:

$$\sigma_\text{depth} = \sqrt{\frac{1}{100} + \frac{1}{200}} = 0.122.$$

Over 400 simulated transits, the bootstrap gave 0.99 of this on average. The true depth lay within the error 70% of the time, where 68% is right. It works, and there was no need to know the formula.

### Noise with a memory

Real noise is rarely white. The star varies, the telescope drifts and the detector warms, and thus a point which is too high tends to be followed by others which are. To imitate this, I replaced 30% of the variance with noise that has a memory of about 10 points. The total scatter is the same as before, and by eye there is little to see, as shown on the left of Figure 1.

[![On the left, a simulated transit with noise. On the right, the bootstrap error compared with the true one, which begins at 0.41 for correlated noise and levels off at 0.74 as the blocks become longer](/photos/posts/bootstrap/blocks.webp)](/photos/posts/bootstrap/blocks.webp)
<center><b>Figure 1:</b> A simulated transit with correlated noise (left), and the error found with blocks of different lengths, compared with the true one (right).</center>

The measured depth is still right on average. Its true error, taken from the spread of 20,000 simulations, has risen from 0.12 to 0.29. The bootstrap does not notice. It returns 0.41 of the true error, and the true depth lies within it only 30% of the time.

The reason is in the second step. By drawing single points at random, the order is lost, and with it the memory. The bootstrap has answered the question for white noise of the same size.

### Drawing blocks

The usual remedy is to draw blocks of neighbouring points instead of single ones, so that the memory survives inside each block. In the function above, this is the <span style="font-family:monospace;">block</span> argument.

| Points in a block | Error found, compared with the true one | How often the truth is within it |
| --- | --- | --- |
| 1 | 0.41 | 30% |
| 5 | 0.56 | 40% |
| 10 | 0.65 | 47% |
| 20 | 0.74 | 53% |
| 50 | 0.73 | 52% |

It helps, but does not solve the problem. The error improves until the blocks are around 20 points long, and then no further. Even at its best it is too small by a quarter, and covers the truth about half of the time.

There are two limits at work. A short block cuts the memory at each end. With a long block there are few to choose from, and 300 points hold only 6 blocks of 50, so the spread of the results is itself poorly known. The second limit also shows for white noise, where long blocks give an error that is too small by about a fifth. In addition, fitting the transit removes some of the slow noise along with it, which the residuals then do not contain.

### What to do with a real transit

- Check the noise before trusting an error. If the residuals are averaged in groups of $N$, their scatter should fall as $1/\sqrt{N}$. When it falls more slowly, the noise is correlated.
- Use blocks a few times longer than the memory, and treat the result as a lower limit.
- Where possible, make use of more than one transit. The spread between separate transits contains the slow noise, whatever its cause.
- Otherwise, include the correlation in the model of the noise, which requires an assumption about its form.

The numbers above belong to this simulation. A different memory, or a longer light curve, would change them. In particular, the best length of a block could only be found here because the right answer was known. That is not the case for a real planet, and it is the main weakness of the method.

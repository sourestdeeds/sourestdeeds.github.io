---
title: 'Project Serenity'
tags: [exoplanet, machine learning, xgboost, shap, serenity]
layout: post
mathjax: false
categories: [Firefly]
permalink: /blog/:title/
---

The mass of a planet is more difficult to measure than its radius. The radius can be found from a transit, whereas the mass usually requires the velocity of the star to be measured as well, and so for many planets only the radius is known. Serenity is an attempt to predict the mass with machine learning, and to compare the predictions with those of [Forecaster](https://github.com/chenjj2/forecaster), a program which estimates one from the other.

### The model

The data is taken from the NASA Exoplanet Archive, and is limited to planets which have been observed by TESS. The model is a gradient boosted tree (a large number of small decision trees, where each corrects the errors of those before it), using XGBoost. It is trained on 12 properties of the planet and its star, such as the radius, the period and the temperature of the star.

### What the model uses

As a model of this kind is difficult to read directly, SHAP values are used to show how far each property raised or lowered each prediction.

[![A plot with a row for each property of a planet. The temperature of the star raises the prediction the most, and the galactic longitude lowers it the most](/photos/projects/serenity.webp)](/photos/projects/serenity.webp)
<center><b>Figure 1:</b> How each property of a planet and its star raised or lowered the prediction of the model. The names are those of the archive, where st_teff is the temperature of the star, glon the galactic longitude and pl_radj the radius of the planet.</center>

The temperature of the star has the largest effect. The next two are more surprising, as the galactic longitude and the year of discovery should have nothing to do with the mass of a planet. These are more likely to reflect how and where planets have been found, which is a reason to be careful with the predictions.

### Results

In one run, the prediction was the closer of the two for 319 of 420 comparisons. This should be treated with caution, for the following reasons:

- Forecaster was given only the radius, whereas the model made use of all 12 properties.
- The comparisons were drawn repeatedly from the same test set, and as such are not independent.
- The score of the model (R², where 1 is a perfect prediction) depends on how the data is divided. It was 0.70 in one run and 0.45 in another.

The code and notebook are on [GitHub](https://github.com/sourestdeeds/dataSciencePortfolio/tree/main/Project%20Serenity). This summary of the work was rewritten in December 2026.

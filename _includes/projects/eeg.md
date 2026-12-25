Electroencephalography (EEG) records the electrical activity of the brain from electrodes placed on the scalp. This is a summary of my dissertation for the MSc in Data Science at the University of Bath (2022), in which I built an automated pipeline to clean EEG signals, and used it to test whether what a person perceives or imagines can be decoded (classified) from them.

### Background

Perky (1910) showed that people can mistake something they have seen for something they have imagined, which suggests that the two are related. Decoding imagination would also be of value to a Brain Computer Interface (a device controlled by brain activity), as the user would not have to rely upon their surroundings. The question asked was as follows:

> Does decodability depend on an individual's capacity for vivid imagination?

To answer this, the signals must first be decoded. For this reason, the primary aim was to build the pipeline and determine whether classification is possible. The secondary aim was to compare deterministic models, which always give the same output for a given input, with stochastic models.

### Data

Two datasets were used, so that the pipeline could be tested on known data first.

- The Bath dataset was created at the University of Bath, and collected by Holly Wilson and three colleagues with a 128 channel headset. Participants were shown, and then asked to imagine, a penguin, a guitar or a flower, each as a picture, a written word or a sound. This gives 18 conditions, with roughly 40 trials of each.
- AudViz is a sample dataset provided with the MNE-Python package, in which a pattern was shown to the left or right of the visual field, or a tone was played to the left or right ear. It has four classes.

[![A cue, a mask, three seconds of a picture or word or two of a sound, a second mask, and four seconds in which to imagine it](/photos/eeg/timings.webp)](/photos/eeg/timings.webp)
<center><b>Figure 4:</b> The timings of a trial for pictures, writing and sounds in the Bath dataset.</center>

### Method

EEG has a low signal to noise ratio, since the skull obscures the signal, and blinks, muscles and power lines all add to it. The cleaning was automated with the following steps:

- Filter the signal to between 7 and 35 Hz, which includes the alpha band in which imagination and perception are thought to appear.
- Split the recording into epochs (sections of four seconds around each event), and reduce the sample rate to 128 Hz.
- Reject or repair bad channels with Ransac, and bad epochs with Autoreject (Jas et al., 2016).
- Separate the signal into independent components, and keep those which IC-Label (Pion-Tonachini et al., 2019) classifies as brain activity.
- Extract features with xDAWN, a filter which boosts the response to an event, followed by a projection based on Riemannian geometry.

Eight models were then compared. These were a random forest, a support vector machine, logistic regression, a Gaussian process, stochastic gradient descent, linear discriminant analysis, and two neural networks designed for EEG, EEGNet (Lawhern et al., 2016) and TSGL-EEGNet (Deng et al., 2021). Each was trained 100 times with cross validation, and tested on data which had been held back. As a single run can appear accurate by chance, the mean is the value to be relied upon.

### Results

The pipeline performed well on AudViz. Without the feature extraction, the average accuracy was approximately 63%. With it, the means were between 80.0% and 96.9%, and the neural networks gave the best performance.

On the Bath dataset, no model was better than chance. With three classes, guessing gives an accuracy of 33.3%, and every mean was within approximately one percentage point of this.

| Model | AudViz (4 classes) | Bath (3 classes) |
| --- | --- | --- |
| Random forest | 83.3% | 33.2% |
| Support vector machine | 89.1% | 33.0% |
| Logistic regression | 89.7% | 33.1% |
| Gaussian process | 87.6% | 33.4% |
| Stochastic gradient descent | 87.0% | 33.8% |
| Linear discriminant analysis | 80.0% | 33.4% |
| EEGNet | 96.0% | 33.0% |
| TSGL-EEGNet | 96.9% | 33.4% |

The result was the same for the raw and the cleaned data, and when pictures, writing and sounds were tested separately for both imagination and perception. Individual runs reached above 50%, but this did not hold when those models were tested on further data. Figure 5 suggests why. Although two of the AudViz classes overlap, the others form separate groups, whereas all three classes of the Bath dataset lie on top of one another before a classifier is applied.

[![Two scatter plots. On the left the AudViz classes form three groups, one of which holds two classes. On the right the three Bath classes are mixed along one curve](/photos/eeg/covariances.webp)](/photos/eeg/covariances.webp)
<center><b>Figure 5:</b> The features extracted from AudViz (left) and the Bath dataset (right), coloured by class.</center>

### Limitations

As the signals could not be decoded, the question of whether decodability depends on vivid imagination remains unanswered. The following should also be considered:

- The accuracies for the Bath dataset are from one session of one participant, chosen because it showed the most promise of the five inspected. A session from a second participant gave the same outcome.
- AudViz is a far easier problem, since the left and right are processed in different areas of the brain. The perfect scores in some runs also suggest overfitting.
- The cleaning may be too aggressive, and could remove some of the signal of interest.
- Bayesian neural networks were reviewed, but not tested.

### Conclusion

The pipeline can clean and classify EEG signals where the classes are well separated, but could not decode imagination or perception from the Bath dataset. For future experiments, it is recommended that the extracted features are inspected before any models are trained, and that tasks which use one side of the brain are considered when the data is collected.

The [full dissertation](/pdf/bath-dissertation.pdf) contains the results for each modality, along with the code.

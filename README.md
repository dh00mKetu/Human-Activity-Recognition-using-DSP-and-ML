**CONTEXT BRIEF: Signal Denoising and Classification Project**

*Instructions for the assistant: use only the facts below to help write a project report. Do not invent results, datasets, metrics or methods. Where something is marked "not done" or "limitation", keep it that way. The author is a 2nd-year ECE B.Tech student, and this is their first ML/DSP project, so the tone should be honest and academic rather than inflated.*

**1. Title and goal**
"Noise-Robust Signal Classification using DSP and ML". The project builds an end-to-end pipeline: noisy signal → FFT analysis → Butterworth filtering → feature extraction → classifier. Its research question is whether DSP-based preprocessing measurably improves feature-based classification.

**2. Related coursework**
Network Analysis & Synthesis (filter design), Integral Transforms & Complex Analysis (Fourier theory), Probability & Random Variables (noise modelling, logistic regression as a probabilistic model).

**3. Tools**
Python 3.12, NumPy, SciPy (`scipy.signal`), Matplotlib, scikit-learn, Git.

**4. Phase 1: synthetic validation**
- 5 Hz sine plus Gaussian noise (std 0.375, seed 0), fs = 1000 Hz, 1 s.
- FFT showed a sharp 5 Hz peak over a flat noise floor (white noise).
- Butterworth low-pass, order 4, cutoff 15 Hz, applied with `filtfilt` (zero-phase, so no time delay).
- Cutoff reasoning: 3x the signal frequency leaves the peak untouched and removes noise across about 97% of the 0 to 500 Hz spectrum.
- Considered a narrow band-pass at [4.75, 5.25] Hz and rejected it as the primary choice, because it only works by using the known ground-truth frequency. A low-pass is more realistic.
- Noise reduction was confirmed visually. SNR was not computed.
- Bug found and fixed independently: `np.linspace(0,1,1000)` gives spacing 1/999, so the true fs was about 999. Fixed by defining fs explicitly and using `np.arange`.

**5. Phase 2: real data (UCI HAR)**
- Dataset: UCI Human Activity Recognition Using Smartphones (Anguita et al., ESANN 2013). The raw Inertial Signals were used instead of the precomputed 561 features, to keep the DSP stage meaningful.
- Each row is a window: 2.56 s, 128 samples at 50 Hz. There are 7352 windows in the `train/` folder, each labelled with one of 6 activities (1 WALKING, 2 WALKING_UPSTAIRS, 3 WALKING_DOWNSTAIRS, 4 SITTING, 5 STANDING, 6 LAYING).
- Only one axis (X) was used. The dataset creators had already noise-filtered the signals, which the author discovered and treated as a finding.
- Observed spectra: STANDING shows a near-0 Hz spike; WALKING shows a 1 to 3 Hz cluster (footstep cadence) plus harmonics.
- Filter: Butterworth low-pass, order 3, 8 Hz, `filtfilt`.
- Features per window: mean, standard deviation, peak amplitude (max absolute value), dominant frequency (argmax of the FFT magnitude bin index), spectral energy (sum of squared magnitudes over the first 64 bins). Squared magnitude was used because wave energy is proportional to amplitude squared.
- Split: `GroupShuffleSplit`, 80/20, `random_state=42`, grouped by subject ID to prevent subject leakage. Verified with `np.isin` that no subject appears on both sides. The same seed was used for all runs so comparisons are fair.
- Scaling: `StandardScaler`, fit on training data only. It was chosen over MinMax because of sensitivity to outliers.
- Model: `LogisticRegression(random_state=42, max_iter=1000)`. The default 100 iterations did not converge.
- Metrics: accuracy, precision, recall, F1 (classification report) and confusion matrix.

**6. Results (test set: 1801 windows from held-out subjects)**

| Signal | Filtered | Accuracy | Macro F1 |
|---|---|---|---|
| body_acc_x | No | 0.53 | 0.48 |
| body_acc_x | Yes | 0.53 | 0.48 |
| total_acc_x | Yes | 0.73 | 0.70 |

Chance is about 0.17.
- With body_acc_x, class 4 (SITTING) had precision, recall and F1 of 0.00, confused almost entirely with STANDING and LAYING.
- With total_acc_x, LAYING reached 1.00 precision, recall and F1. Per-class F1: 0.72 / 0.41 / 0.72 / 0.62 / 0.75 / 1.00.

**7. Key findings and reasoning**
1. Filtering did not improve accuracy. This is a null result with a credible cause: the dataset was already filtered, and filtering addresses noise, not missing information.
2. SITTING/STANDING/LAYING confusion comes from missing posture information. `body_acc` has gravity removed, and only one axis was used.
3. Hypothesis: `total_acc` retains gravity, so it should separate postures. Test: swap to `total_acc_x`. Result: accuracy rose from 0.53 to 0.73.
4. The perfect LAYING score looked suspicious, so it was checked for leakage. The split was subject-grouped and scaling was train-only. The per-class mean of the mean feature supports a physical explanation: classes 1 to 4 sit around 0.95 to 1.00, while LAYING sits around 0.07 (gravity shifts off the X axis when lying down). The class 5 value was not recorded.

**8. Limitations**
- Single axis, single split, single model run, no cross-validation.
- Only the `train/` folder was used, not the official `test/` folder.
- Filter parameters were reasoned, not tuned.
- `total_acc_x` was run only through the filtered pipeline.
- Because the data was pre-filtered, the experiment cannot show whether filtering helps on genuinely noisy data.
- SNR was not quantified. SVM was not run.

**9. Future work**
All three `total_acc` axes, SVM comparison, subject-grouped cross-validation, noisier data such as PhysioNet ECG.

**10. Engineering practice**
Git with incremental commits. Code organised as separate scripts sharing variables through imports (no function refactor). An `if __name__ == "__main__":` guard was used to stop plots running on import.

---


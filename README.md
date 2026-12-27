# Human Activity Recognition using DSP and ML

An end-to-end signal processing and machine learning pipeline for classifying human activities from smartphone accelerometer signals using FFT analysis, Butterworth filtering, handcrafted features and logistic regression.

The implementation evaluates whether additional filtering improves classification and how retaining gravitational acceleration affects posture recognition.

## Key Results

| Input signal | Additional low-pass filter | Accuracy | Macro F1 |
|---|---|---:|---:|
| Body acceleration (X) | No | 53.25% | 0.48 |
| Body acceleration (X) | Yes | 53.19% | 0.48 |
| Total acceleration (X) | Yes | **73.40%** | **0.70** |

- 7,352 input windows and six activity classes.
- Five handcrafted features extracted from a single accelerometer axis.
- 1,801 evaluation windows from held-out subjects.
- 20.21 percentage-point accuracy improvement when switching from filtered body acceleration to filtered total acceleration.
- Additional filtering of body acceleration did not improve accuracy on this split (53.25% versus 53.19%).

## System Architecture

```text
Accelerometer Windows
        |
        v
Optional Butterworth Low-Pass Filtering
        |
        v
Time-Domain and FFT-Based Feature Extraction
        |
        v
Subject-Grouped Train / Evaluation Split
        |
        v
Standardization (fit on training data)
        |
        v
Logistic Regression
        |
        v
Activity Predictions and Evaluation
```

A separate synthetic-signal experiment validates the filtering workflow before it is applied to accelerometer data.

## Synthetic Signal Processing

A 5 Hz sinusoid is combined with additive Gaussian noise to examine the signal in both the time and frequency domains.

| Parameter | Value |
|---|---:|
| Signal frequency | 5 Hz |
| Sampling frequency | 1,000 Hz |
| Duration | 1 s |
| Noise standard deviation | 0.375 |
| Random seed | 0 |

![Synthetic noisy signal](figures/mixed_signal.png)

### Frequency-Domain Analysis

The Fast Fourier Transform (FFT) exposes the dominant 5 Hz component against a broadband noise floor.

$$
X[k]=\sum_{n=0}^{N-1}x[n]e^{-j2\pi kn/N}
$$

![FFT of the mixed signal](figures/fft_transformed_mixed_signal.png)

### Butterworth Low-Pass Filtering

A fourth-order Butterworth low-pass filter with a 15 Hz cutoff attenuates high-frequency noise while retaining the dominant sinusoidal component.

Forward-backward filtering using SciPy's `filtfilt` avoids phase displacement in the filtered waveform.

![Low-pass filtering of the synthetic signal](figures/low_pass_filter.png)

Noise attenuation was assessed visually; SNR improvement was not quantified. Forward-backward filtering is an offline operation and is not a causal real-time implementation.

## Accelerometer Dataset

The pipeline uses the inertial signal files from the [UCI Human Activity Recognition Using Smartphones dataset](https://archive.ics.uci.edu/dataset/240/human+activity+recognition+using+smartphones), rather than its supplied 561-dimensional feature vectors.

| Parameter | Value |
|---|---:|
| Sampling frequency | 50 Hz |
| Samples per window | 128 |
| Window duration | 2.56 s |
| Windows used | 7,352 |
| Accelerometer axes used per experiment | 1 (X) |
| Activity classes | 6 |

The six classes are walking, walking upstairs, walking downstairs, sitting, standing and laying (dataset label).

![Human activity accelerometer analysis](figures/uci_human_act.png)

Walking exhibits prominent low-frequency periodic components, while standing exhibits a strong near-DC component in the observed spectra.

### Accelerometer Filtering

| Parameter | Value |
|---|---:|
| Filter | Butterworth low-pass |
| Order | 3 |
| Cutoff frequency | 8 Hz |
| Application | Forward-backward (`filtfilt`) |

![Filtering UCI HAR accelerometer signals](figures/filter_uci_har.png)

The distributed inertial signals have already undergone preprocessing by the dataset creators. This experiment therefore evaluates the effect of *additional* filtering, not filtering against completely unprocessed sensor measurements.

## Feature Extraction

Each 128-sample window is represented by five scalar features computed directly from its signal samples and FFT.

| Feature | Domain | Computation |
|---|---|---|
| Mean | Time | Average acceleration |
| Standard deviation | Time | Variation around the mean |
| Peak amplitude | Time | Maximum absolute sample |
| Dominant frequency bin | Frequency | Index of maximum FFT magnitude |
| Spectral energy | Frequency | Sum of squared FFT magnitudes over the first 64 bins |

The resulting feature matrix contains 7,352 rows and five columns. Spectral energy here refers to the implemented FFT-based feature, rather than a normalized physical energy measurement.

## Classification and Evaluation

A logistic regression classifier is trained using scikit-learn.

| Parameter | Value |
|---|---|
| Classifier | Logistic regression |
| Maximum iterations | 1,000 |
| Split strategy | GroupShuffleSplit |
| Subject split | 80/20 |
| Random state | 42 |
| Feature scaling | StandardScaler |

Subject IDs are used as grouping variables to prevent windows from the same person appearing in both training and evaluation sets. The scaler is fitted only on training features and then applied to evaluation features.

All reported configurations use the same split seed. Evaluation includes accuracy, per-class precision, recall, F1 and confusion matrices.

### Confusion Matrix Comparison

![Confusion Matrix Comparison](figures/confusion_matrices.png)

| Metric | Unfiltered body | Filtered body | Filtered total |
|---|---:|---:|---:|
| Correct predictions | 959 | 958 | 1,322 |
| Sitting recall | 0.00% | 0.00% | 50.51% |
| Standing recall | 54.52% | 55.45% | 88.47% |
| Laying recall | 71.90% | 72.21% | 100.00% |

Switching from filtered body acceleration to filtered total acceleration increased accuracy from 53.19% to 73.40%. Of the net increase of 364 correct predictions, 346 (approximately 95%) came from sitting, standing and laying. This supports the hypothesis that gravitational information improves posture discrimination.

All three experiments were evaluated on the same 1,801 signal windows using an identical subject-grouped split. Improvements are specific to this evaluation; upstairs recall, for example, did not improve.

## Experimental Findings

### Additional Filtering vs. Baseline

The unfiltered and additionally filtered body-acceleration configurations achieved 53.25% and 53.19% accuracy, respectively, with macro F1 of 0.48 in both cases. Additional low-pass filtering did not improve performance on these already-preprocessed signals.

### Body Acceleration vs. Total Acceleration

Body acceleration excludes the estimated gravitational component. Total acceleration retains it, providing information about smartphone orientation that can help distinguish stationary postures.

Switching to filtered total acceleration increased accuracy to 73.40% and macro F1 to 0.70. Sitting had zero F1 in the body-acceleration experiment, while laying achieved perfect precision and recall in the filtered total-acceleration experiment.

| Activity | Filtered total acceleration F1 |
|---|---:|
| Walking | 0.72 |
| Walking upstairs | 0.41 |
| Walking downstairs | 0.72 |
| Sitting | 0.62 |
| Standing | 0.75 |
| Laying | 1.00 |

The mean acceleration feature offers a physical explanation for the improved posture separation: the observed X-axis mean for laying was substantially lower than for several other activities, consistent with a change in orientation relative to gravity.

The perfect laying score applies only to the evaluated split. Unfiltered total acceleration was not evaluated, so the contribution of additional filtering to total-acceleration performance remains unknown.

## Repository Structure

```text
.
├── mixed_signal.py                  # Synthetic signal generation
├── fft_transformed_mixed_signal.py  # Frequency-domain analysis
├── low_pass_filter.py               # Synthetic signal filtering
├── uci_human_act.py                 # Accelerometer signal analysis
├── filter_uci_har.py                # Accelerometer filtering
├── ml_pipeline.py                   # Baseline classification
├── filtered_data_ml_pipeline.py     # Filtered signal classification
├── plot_confusion_matrices.py      # Classification visualization
├── cm_body_raw.npy                 # Unfiltered body acceleration
├── cm_body_filtered.npy            # Filtered body acceleration
├── cm_total_filtered.npy           # Filtered total acceleration
├── figures/                        # Signal and classification visualizations
├── human+activity+recognition+using+smartphones/
├── PROJECT_NOTEBOOK.md
└── README.md
```

## Running the Project

### 1. Set up the environment

```bash
python3 -m venv .venv
source .venv/bin/activate
python -m pip install numpy scipy matplotlib scikit-learn
```

### 2. Run the synthetic signal experiments

```bash
python mixed_signal.py
python fft_transformed_mixed_signal.py
python low_pass_filter.py
```

### 3. Analyze and filter accelerometer signals

```bash
python uci_human_act.py
python filter_uci_har.py
```

Keep the UCI HAR dataset in the directory expected by the scripts.

### 4. Run the classification pipelines

```bash
python ml_pipeline.py
python filtered_data_ml_pipeline.py
```

Run the baseline pipeline with body acceleration. For the filtered configurations, select the corresponding body- or total-acceleration input in the data-loading script and run the filtered pipeline separately for each signal. Keep the subject grouping, split seed and classifier settings unchanged.

To regenerate the confusion matrices, save the output of `confusion_matrix(y_test, predict_clf)` using `np.save()` with the corresponding filename: `cm_body_raw.npy`, `cm_body_filtered.npy`, or `cm_total_filtered.npy`. Save each matrix only after running its matching experiment.

### 5. Visualize the classification results

With the three saved matrices in the project root:

```bash
python plot_confusion_matrices.py
```

The comparison figure is saved to `figures/confusion_matrices.png`.

## Technologies

- Python 3.12
- NumPy
- SciPy
- Matplotlib
- scikit-learn
- Digital signal processing
- Feature-based machine learning

## Limitations and Future Work

- Extend feature extraction to all three accelerometer axes.
- Evaluate unfiltered total acceleration to complete the filtering comparison.
- Use subject-grouped cross-validation and the official held-out test partition.
- Compare alternative classifiers and tune filter parameters.
- Quantify denoising performance using SNR and evaluate genuinely noisy signals.

The current results are based on one subject-grouped split of the dataset's training partition, not the official test partition.

## Dataset Attribution

Anguita, D., Ghio, A., Oneto, L., Parra, X., & Reyes-Ortiz, J. L. (2012). *Human Activity Recognition Using Smartphones*. UCI Machine Learning Repository. [Dataset and citation information](https://doi.org/10.24432/C54S4K).

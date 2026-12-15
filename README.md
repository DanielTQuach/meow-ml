# meow-ml

Reproducible replication of Ntalampiras et al. (2019), *Automatic Classification of Cat Vocalizations Emitted in Different Contexts* (*Animals*, 9(8), 543), on the public [CatMeows](https://zenodo.org/records/4008297) corpus (440 wav files, 8 kHz).

The public release has 440 clips. The paper used 448 and trained Torch C++ HMMs on MATLAB Modulation Toolbox features. The numbers below are the published comparison points, not a guarantee that this Python pipeline will match them digit for digit.

| Model | Paper accuracy |
| --- | --- |
| DAG-HMM | 95.94% |
| Class-specific GMM-HMM | 80.95% |
| RBF-SVM | 78.51% |

Published DAG-HMM recalls: waiting for food (`F`) 100%, isolation (`I`) 92.59%, brushing (`B`) 95.24%.

## Measured results

### Library defaults

`python main.py --baselines-only` fits all three models on the same 440 clips, stratified 10-fold with `random_state=42`, the 116-dimensional feature cache, and fold-wise z-scoring. Each HMM is an hmmlearn `GMMHMM` at library defaults: 1 state, 1 mixture, 10 EM iterations, tolerance 0.01. The DAG still picks its root pair on the inner holdout. The RBF-SVM is `SVC()` with `C=1` and `gamma='scale'`. The majority row is the baseline: always predict isolation. The other three rows are the same models with the search turned off. The report is `results/default-baselines/metrics.json`. The run took about 75 seconds.

| Model | Accuracy | Macro-F1 |
| --- | --- | --- |
| Majority (always isolation) | 50.2% | 22.3% |
| DAG-HMM, library default | 46.82% ± 8.24 | 43.09% |
| Class-specific GMM-HMM, library default | 46.82% ± 8.24 | 43.09% |
| RBF-SVM, library default | 68.18% ± 3.71 | 60.15% |

At these defaults the DAG-HMM and the class-specific HMM agreed on every fold, so those two rows are one predictor. Both land under the majority class on accuracy and above it on macro-F1, because a one-label guess scores zero on food and brushing. Per-class F1 for both is food 39.9%, isolation 61.9%, and brushing 27.6%. For the SVM it is food 39.7%, isolation 80.7%, and brushing 60.1%. Fold accuracy ran from 38.6% to 63.6% for the two HMMs and from 61.4% to 75.0% for the SVM.

![Library-default accuracy](results/default-baselines/accuracy.png)

### Paper-settings experiment

The table below is the earlier grid search in `results/metrics.json`. It uses the same clips, split, features, and fold-wise z-scoring, with ergodic diagonal GMM-HMMs scored by raw log-likelihood. The DAG-HMM, the class-specific HMM, and the RBF-SVM were each searched over 3–7 states, 1–4 mixtures, and 25 EM iterations; the SVM also searched `C` and `gamma`. Repeat that comparison with `python main.py --paper-settings`, which writes `results/paper-settings/`.

| Model | This run | Paper |
| --- | --- | --- |
| DAG-HMM | 72.05% ± 4.29 | 95.94% |
| Class-specific GMM-HMM | 74.55% ± 4.89 | 80.95% |
| RBF-SVM | 75.91% ± 5.38 | 78.51% |

![Paper-settings accuracy against the published numbers](results/accuracy_vs_paper.png)

DAG-HMM recall on that run: `F` 59.78% (paper 100%), `I` 77.38% (92.59%), `B` 71.65% (95.24%). Fold accuracies ran from 63.6% to 77.3%. The sum of absolute gaps to the three published accuracies is 32.9 points.

Macro-F1 gives food, isolation, and brushing equal weight, so the large isolation class cannot carry the score. From the saved DAG-HMM confusion counts it is 68.74%, against a weighted F1 of 72.64% and an accuracy of 72.05%. Per-class F1 is food 56.4%, isolation 82.4%, and brushing 67.4%. Always predicting isolation scores 50.2% accuracy and only 22.3% macro-F1. The class-specific HMM and RBF-SVM predictions were not saved with that run, so their F1 is not in `results/metrics.json`. Later runs write macro-F1 for all three models.

The RBF-SVM is 2.6 points under the paper, and the flat class-specific HMM is 6.4 points under. The DAG-HMM is the miss, at 72.05% against 95.94%, and it finished behind the flat HMM. Pairwise inner-validation accuracy was about 70–89%, so the first cut of the DAG is often wrong and cannot be revised.

A later screen of nine settings is in `results/search/summary.json`: MFCC only, modulation only, both feature sets, left-to-right topology, no scaling, per-utterance centering, length-normalized likelihood, and a fixed 0.5 s handle cut in place of the Sohn trim. Each screen held the HMM at 5 states, 2 mixtures, and 10 EM iterations. The closest screen was MFCC after the handle cut. Its full grid, in `results/search/best-full/`, scored DAG-HMM 70.68% ± 11.11, class-specific HMM 70.00% ± 11.12, and RBF-SVM 73.86% ± 5.79, a gap of 40.9 points. Food recall stayed at 59.78%. Left-to-right and modulation-only were the weakest screens. Length normalization did not change the screen decisions. The original full grid above is still the closest run.

![Nine-setting screen](results/search/accuracy_by_screen.png)

### RBF-SVM C and gamma

`python main.py --svm-grid` scores every pair below on the same 440 clips and stratified 10-fold split. The kernel stays RBF, and each clip stays the mean and standard deviation of its frames. The full record is `results/svm-c-gamma/metrics.json`. `C=10`, `C=100`, and `C=1000` with `gamma=0.1` tie at 80.23% ± 5.36.

| C | gamma | Accuracy | Macro-F1 |
| --- | --- | --- | --- |
| 0.01 | scale | 50.23% ± 0.72 | 22.29% |
| 0.01 | 0.0001 | 50.23% ± 0.72 | 22.29% |
| 0.01 | 0.001 | 50.23% ± 0.72 | 22.29% |
| 0.01 | 0.01 | 50.23% ± 0.72 | 22.29% |
| 0.01 | 0.1 | 50.23% ± 0.72 | 22.29% |
| 0.01 | 1 | 50.23% ± 0.72 | 22.29% |
| 0.1 | scale | 50.23% ± 0.72 | 22.29% |
| 0.1 | 0.0001 | 50.23% ± 0.72 | 22.29% |
| 0.1 | 0.001 | 50.23% ± 0.72 | 22.29% |
| 0.1 | 0.01 | 50.23% ± 0.72 | 22.29% |
| 0.1 | 0.1 | 50.23% ± 0.72 | 22.29% |
| 0.1 | 1 | 50.23% ± 0.72 | 22.29% |
| 1 | scale | 68.18% ± 3.71 | 60.15% |
| 1 | 0.0001 | 50.23% ± 0.72 | 22.29% |
| 1 | 0.001 | 50.23% ± 0.72 | 22.29% |
| 1 | 0.01 | 67.05% ± 5.38 | 58.20% |
| 1 | 0.1 | 78.86% ± 6.16 | 74.43% |
| 1 | 1 | 50.23% ± 0.72 | 22.29% |
| 10 | scale | 78.64% ± 6.36 | 74.11% |
| 10 | 0.0001 | 50.23% ± 0.72 | 22.29% |
| 10 | 0.001 | 67.73% ± 5.23 | 59.78% |
| 10 | 0.01 | 78.18% ± 5.69 | 73.25% |
| 10 | 0.1 | 80.23% ± 5.36 | 76.89% |
| 10 | 1 | 50.23% ± 0.72 | 22.29% |
| 100 | scale | 77.27% ± 6.34 | 72.73% |
| 100 | 0.0001 | 68.86% ± 4.68 | 61.27% |
| 100 | 0.001 | 75.68% ± 4.29 | 70.55% |
| 100 | 0.01 | 76.14% ± 5.59 | 71.24% |
| 100 | 0.1 | 80.23% ± 5.36 | 76.89% |
| 100 | 1 | 50.23% ± 0.72 | 22.29% |
| 1000 | scale | 77.27% ± 6.34 | 72.73% |
| 1000 | 0.0001 | 73.86% ± 6.18 | 68.36% |
| 1000 | 0.001 | 77.95% ± 1.87 | 73.55% |
| 1000 | 0.01 | 76.36% ± 5.79 | 71.45% |
| 1000 | 0.1 | 80.23% ± 5.36 | 76.89% |
| 1000 | 1 | 50.23% ± 0.72 | 22.29% |

![RBF-SVM accuracy for every C and gamma pair](results/svm-c-gamma/accuracy_heatmap.png)

![RBF-SVM accuracy against C, one line per gamma](results/svm-c-gamma/accuracy_by_c.png)

### HMM states and mixtures

`python main.py --hmm-grid` scores every pair below for the DAG-HMM and the class-specific HMM on the same 440 clips and stratified 10-fold split. Training stays at 25 EM iterations, tolerance 0.001, 50 k-means iterations, ergodic transitions, diagonal covariance, and raw log-likelihood. The DAG still picks its root pair on the inner holdout. The record is `results/hmm-state-mix/metrics.json`. Both models peak at 6 states and 8 mixtures: the DAG-HMM at 77.73% ± 6.14, the class-specific HMM at 78.86% ± 6.16. Fits with 8 mixtures warned about empty components and, on some folds, stopped before the likelihood was still rising.

| States | Mixtures | DAG-HMM | DAG macro-F1 | Class-specific HMM | HMM macro-F1 |
| --- | --- | --- | --- | --- | --- |
| 3 | 1 | 54.32% ± 6.38 | 52.65% | 54.32% ± 6.38 | 52.65% |
| 3 | 2 | 56.82% ± 8.16 | 55.31% | 57.05% ± 8.33 | 55.50% |
| 3 | 4 | 65.45% ± 4.89 | 61.80% | 65.45% ± 4.65 | 61.80% |
| 3 | 8 | 71.82% ± 7.36 | 67.44% | 75.23% ± 7.98 | 70.88% |
| 4 | 1 | 52.95% ± 8.16 | 52.16% | 52.95% ± 8.30 | 52.00% |
| 4 | 2 | 60.68% ± 8.64 | 58.53% | 60.45% ± 8.98 | 58.12% |
| 4 | 4 | 69.55% ± 3.59 | 65.17% | 69.55% ± 2.87 | 65.29% |
| 4 | 8 | 77.50% ± 7.30 | 73.99% | 76.59% ± 6.16 | 72.58% |
| 5 | 1 | 56.14% ± 8.02 | 54.18% | 56.14% ± 8.02 | 54.18% |
| 5 | 2 | 66.36% ± 8.22 | 61.46% | 67.05% ± 9.60 | 62.52% |
| 5 | 4 | 74.09% ± 4.93 | 70.26% | 74.32% ± 4.80 | 70.19% |
| 5 | 8 | 77.50% ± 4.96 | 73.65% | 77.05% ± 5.71 | 73.49% |
| 6 | 1 | 59.32% ± 7.83 | 57.49% | 60.23% ± 7.44 | 58.31% |
| 6 | 2 | 65.45% ± 6.14 | 61.73% | 66.59% ± 4.80 | 62.67% |
| 6 | 4 | 74.32% ± 3.87 | 71.22% | 73.41% ± 3.56 | 69.91% |
| 6 | 8 | 77.73% ± 6.14 | 73.13% | 78.86% ± 6.16 | 74.67% |

![HMM 10-fold accuracy for every state and mixture pair](results/hmm-state-mix/accuracy_heatmap.png)

![HMM accuracy against states, one line per mixture count](results/hmm-state-mix/accuracy_by_states.png)

### Modulation stream

`python main.py --modulation` scores MFCC, modulation, and both streams on the same 440 clips and stratified 10-fold split. Each stream gets its own RBF `C` and `gamma` search. The HMMs stay at 6 states and 8 mixtures, 25 EM iterations, ergodic transitions, and raw log-likelihood. The record is `results/modulation/summary.json`. On the combined stream the class-specific HMM again lands at 78.86% and the DAG-HMM at 77.73%, matching the state/mixture peak above. Fits with 8 mixtures on the combined stream warned about empty components.

| Stream | RBF-SVM | SVM macro-F1 | Class-specific HMM | HMM macro-F1 | DAG-HMM | DAG macro-F1 |
| --- | --- | --- | --- | --- | --- | --- |
| MFCC | 78.64% ± 4.04 | 75.06% | 78.41% ± 5.59 | 74.74% | 77.95% ± 6.61 | 74.29% |
| Modulation | 80.00% ± 6.23 | 77.06% | 76.14% ± 5.99 | 71.61% | 75.45% ± 5.95 | 71.15% |
| Both | 80.23% ± 5.36 | 76.89% | 78.86% ± 6.16 | 74.67% | 77.73% ± 6.14 | 73.13% |

The SVM peaks are `C=100`, `gamma=0.1` for MFCC and `C=10`, `gamma=0.1` for modulation and for both. Fold by fold, modulation beats MFCC by 1.36 points on the SVM and loses by 2.27 points on the class-specific HMM. Adding modulation on top of MFCC gains 1.59 points for the SVM and 0.45 for the class-specific HMM. The DAG-HMM drops 0.23 points when modulation is added and 2.50 points when MFCC is removed. Those SVM gaps sit inside a fold standard deviation of about 5 points.

![Accuracy by feature stream](results/modulation/accuracy_by_stream.png)

### Log-mel CNN

`python main.py --cnn` trains a small convolutional network on log-mel spectrograms of the same 440 clips and stratified 10-fold split. Each training fold's inner 20% chooses, in order, the block count, the kernel, the mel-band count, and the optimizer. Learning rate, dropout, and masking are then crossed only on that network. The test clips score every option and do not pick the winner. Later screens use the choices the earlier screens already made on that fold. The record is `results/cnn/summary.json`.

The row reported as the CNN is the inner-split winner of each fold, refit on that fold's training clips. It scores 67.27% ± 12.22 accuracy and 62.35% macro-F1. Majority on the same clips is 50.2% accuracy and 22.3% macro-F1. Per-class F1 is food 47.3%, isolation 78.6%, and brushing 61.2%. Nine folds kept 4 blocks, seven kept 23 mel bands, nine kept Adam, and every fold left masking off. Kernel size split evenly between 3 and 5. Fold accuracy ran from 47.7% to 84.1%.

Inner-split accuracy is what ranks the rows below. Test accuracy and macro-F1 are the scores after refitting that option.

| Blocks | Inner accuracy | Test accuracy | Macro-F1 |
| --- | --- | --- | --- |
| 4 | 66.00% ± 5.23 | 53.41% ± 9.04 | 44.19% |
| 3 | 61.63% ± 3.34 | 60.91% ± 5.55 | 51.27% |
| 2 | 57.88% ± 1.77 | 57.27% ± 5.12 | 42.27% |

| Kernel | Inner accuracy | Test accuracy | Macro-F1 |
| --- | --- | --- | --- |
| 5 | 67.00% ± 5.28 | 60.23% ± 5.79 | 52.00% |
| 3 | 66.50% ± 5.23 | 53.86% ± 9.22 | 43.80% |

| Mel bands | Inner accuracy | Test accuracy | Macro-F1 |
| --- | --- | --- | --- |
| 23 | 73.87% ± 3.09 | 66.82% ± 7.51 | 60.49% |
| 64 | 69.88% ± 4.14 | 57.27% ± 10.65 | 48.27% |
| 128 | 62.87% ± 4.93 | 58.86% ± 4.96 | 47.25% |

| Optimizer | Inner accuracy | Test accuracy | Macro-F1 |
| --- | --- | --- | --- |
| Adam | 74.12% ± 3.01 | 63.86% ± 8.33 | 56.27% |
| SGD | 68.75% ± 6.35 | 61.82% ± 12.39 | 55.99% |

![CNN one-factor screens](results/cnn/accuracy_by_screen.png)

Four blocks won the inner split and then scored 53.41% on the test clips, under the 3-block row. Kernel 5, 23 bands, and Adam won both the inner split and the test clips. Each fold scores only the eight training cells of the optimizer it already chose, so the SGD rows are one fold and the Adam rows are the other nine. Adam's higher learning rate is 0.001 and its lower is 0.0003. SGD's are 0.01 and 0.001. Masking lowered the inner accuracy for both optimizers. The 67.27% above is the per-fold winner, not the highest single cell in this table.

| Optimizer | Learning rate | Dropout | Mask | Folds | Inner accuracy | Test accuracy | Macro-F1 |
| --- | --- | --- | --- | --- | --- | --- | --- |
| SGD | 0.01 | 0.5 | off | 1 | 76.25% | 75.00% | 69.34% |
| SGD | 0.001 | 0.5 | off | 1 | 76.25% | 72.73% | 67.51% |
| Adam | 0.001 | 0.5 | off | 9 | 74.58% ± 2.80 | 63.13% ± 8.49 | 55.27% |
| SGD | 0.01 | 0.3 | off | 1 | 73.75% | 75.00% | 69.26% |
| Adam | 0.0003 | 0.5 | off | 9 | 72.92% ± 5.63 | 67.42% ± 8.88 | 62.08% |
| Adam | 0.001 | 0.3 | off | 9 | 72.78% ± 6.02 | 59.09% ± 11.97 | 54.47% |
| Adam | 0.0003 | 0.3 | off | 9 | 71.67% ± 5.45 | 66.92% ± 12.56 | 62.08% |
| Adam | 0.001 | 0.3 | on | 9 | 66.39% ± 5.71 | 60.35% ± 9.65 | 52.82% |
| SGD | 0.01 | 0.5 | on | 1 | 66.25% | 56.82% | 41.91% |
| Adam | 0.0003 | 0.5 | on | 9 | 65.83% ± 4.19 | 60.10% ± 5.10 | 49.41% |
| SGD | 0.001 | 0.5 | on | 1 | 65.00% | 63.64% | 49.70% |
| SGD | 0.001 | 0.3 | off | 1 | 65.00% | 59.09% | 53.11% |
| Adam | 0.0003 | 0.3 | on | 9 | 64.17% ± 3.85 | 56.06% ± 3.41 | 40.75% |
| Adam | 0.001 | 0.5 | on | 9 | 63.06% ± 3.76 | 58.33% ± 4.40 | 45.57% |
| SGD | 0.001 | 0.3 | on | 1 | 62.50% | 52.27% | 33.33% |
| SGD | 0.01 | 0.3 | on | 1 | 58.75% | 63.64% | 54.93% |

### Frozen YAMNet

`python main.py --yamnet` resamples each trimmed clip from 8 kHz to 16 kHz and embeds it with frozen YAMNet. The 4–8 kHz half of YAMNet's mel is empty because the files have no energy there, and those bins stay in the published graph. Frame embeddings are averaged to one 1024-d vector. A logistic head chooses `C` on the inner 20% of each training fold. Ties keep `C=1`. The test clips score every `C` and do not pick the winner. The same stratified 10-fold split is the paper's cross-validation, shared with the other models. The record is `results/yamnet/summary.json`.

The row reported as YAMNet is the inner-split winner of each fold, refit on that fold's training clips. It scores 63.86% ± 6.20 accuracy and 57.48% macro-F1. The library-default head, `C=1` on every fold, scores 62.50% ± 5.69 and 56.28% macro-F1. Majority on the same clips is 50.2% accuracy and 22.3% macro-F1. Per-class F1 for the selected head is food 34.5%, isolation 75.2%, and brushing 62.7%. Four folds kept `C=0.1`, three kept `C=1`, two kept `C=0.01`, and one kept `C=100`.

Inner-split accuracy is what ranks the rows. Each `C` was scored on all ten folds.

| C | Inner accuracy | Test accuracy | Macro-F1 |
| --- | --- | --- | --- |
| 0.1 | 61.75% ± 3.55 | 62.95% ± 6.43 | 56.27% |
| 0.01 | 61.50% ± 3.62 | 63.86% ± 7.22 | 55.29% |
| 1 | 61.25% ± 3.39 | 62.50% ± 5.69 | 56.28% |
| 10 | 60.75% ± 3.83 | 60.45% ± 6.17 | 54.54% |
| 100 | 60.13% ± 2.53 | 60.68% ± 7.27 | 55.31% |

![YAMNet accuracy by logistic C](results/yamnet/accuracy_by_c.png)

## One-cat transfer

`python main.py --one-cat` trains each cat that has at least one food, isolation, and brushing clip, then scores the other cats. Eleven of the 21 cats are missing a context and are skipped. The report is `results/one-cat/summary.json`. The HMM is frozen at 3 states and 1 mixture, and uses fewer states when a class has too few clips for that size (`BRA01`, `CAN01`, and `REG01` used 1 state; `MAG01` used 2). The run took about 2 minutes.

Accuracy is the unweighted mean across training cats. The majority column is the training cat's most common label, scored on the same test clips.

| Direction | DAG-HMM | Class HMM | RBF-SVM | Majority |
| --- | --- | --- | --- | --- |
| Maine Coon to other Maine Coons | 45.3% ± 6.6 | 45.1% ± 6.3 | 48.1% ± 8.3 | 38.8% ± 15.4 |
| Maine Coon to European | 43.9% ± 14.2 | 43.8% ± 14.4 | 36.0% ± 12.8 | 43.7% ± 15.1 |
| European to other Europeans | 35.1% ± 15.2 | 35.1% ± 15.2 | 32.0% ± 9.7 | 41.9% ± 15.6 |
| European to Maine Coon | 37.3% ± 12.1 | 37.3% ± 12.1 | 40.7% ± 9.9 | 41.1% ± 12.5 |

![One-cat accuracy by breed direction](results/one-cat/accuracy_by_direction.png)

Macro-F1 on the same splits, again an unweighted mean across training cats:

| Direction | DAG-HMM | Class HMM | RBF-SVM | Majority |
| --- | --- | --- | --- | --- |
| Maine Coon to other Maine Coons | 41.6% ± 7.0 | 41.4% ± 6.8 | 44.3% ± 7.4 | 18.2% ± 5.9 |
| Maine Coon to European | 29.8% ± 12.4 | 29.7% ± 12.5 | 28.1% ± 11.5 | 19.8% ± 5.5 |
| European to other Europeans | 30.4% ± 12.7 | 30.4% ± 12.7 | 26.8% ± 10.9 | 19.2% ± 5.7 |
| European to Maine Coon | 24.5% ± 10.1 | 24.5% ± 10.1 | 33.6% ± 15.0 | 19.1% ± 4.5 |

A model trained on one cat does not carry the three-way distinction to other cats. Same-breed transfer is not reliably better than other-breed transfer. On accuracy, Maine Coon trainers beat the majority baseline on other Maine Coons and land on that baseline for European cats, and European trainers stay under it on both breeds. Macro-F1 stays above the majority baseline in every direction because a one-label guess scores zero on the other two contexts, and it still sits near 25–42%. At this size the DAG-HMM and the flat HMM make nearly the same decisions. Brushing recall for Maine Coon trainers falls to 5.0% on European cats, and food recall for European trainers falls to 7.3% on Maine Coons.

## Cross-breed transfer

`python main.py --cross-breed` trains on every clip of one breed and tests on the other, then runs within-breed `GroupKFold` on cat id as a control. Models stay at library defaults (same as `--baselines-only`). The report is `results/cross-breed/summary.json`. Maine Coon has 188 clips across 10 cats; European has 252 clips across 11 cats. The run took about 2.5 minutes.

Cross-breed rows are a single train/test split. Within-breed rows are the mean ± std across the ten cat-held-out folds. The majority column is the training set's most common label, scored on the test clips.

| Direction | DAG-HMM | Class HMM | RBF-SVM | Majority |
| --- | --- | --- | --- | --- |
| Maine Coon to held-out Maine Coons | 46.6% ± 22.9 | 46.6% ± 22.9 | 50.5% ± 27.4 | 41.0% ± 28.9 |
| Maine Coon to European | 27.0% | 27.0% | 27.0% | 51.2% |
| European to held-out Europeans | 41.1% ± 21.9 | 41.1% ± 21.9 | 47.6% ± 29.4 | 44.0% ± 32.6 |
| European to Maine Coon | 55.9% | 55.9% | 59.0% | 48.9% |

![Cross-breed accuracy by direction](results/cross-breed/accuracy_by_direction.png)

Macro-F1 on the same splits:

| Direction | DAG-HMM | Class HMM | RBF-SVM | Majority |
| --- | --- | --- | --- | --- |
| Maine Coon to held-out Maine Coons | 38.1 ± 21.6 | 38.1 ± 21.6 | 38.9 ± 22.2 | 17.4 ± 10.9 |
| Maine Coon to European | 23.2 | 23.2 | 20.8 | 22.6 |
| European to held-out Europeans | 28.1 ± 15.4 | 28.1 ± 15.4 | 30.5 ± 20.6 | 18.3 ± 10.5 |
| European to Maine Coon | 39.6 | 39.6 | 45.3 | 21.9 |

Pooling a whole breed does not yield reliable transfer to the other breed. Maine Coon → European falls well under the majority baseline (27% vs 51%). European → Maine Coon beats majority on accuracy (56–59% vs 49%) but macro-F1 stays modest (~40–45), and within-breed cat-held-out folds are already only about 41–51% with large fold variance. Compared with the mixed-breed stratified CV ceiling (~70–80% for these defaults in other runs), both within-breed and cross-breed scores show that leaving cats or breeds out hurts far more than the in-distribution split suggests. The DAG-HMM and class-specific HMM match on every direction at these defaults.

## Error analysis and latency

`python main.py --diagnostics` refits the five reported models on the shared stratified 10-fold split without repeating the searches: HMMs at 6 states and 8 mixtures, RBF-SVM at `C=10` and `gamma=0.1`, and the CNN and YAMNet cells stored in their `selected_folds`. Out-of-fold mistakes go to `results/diagnostics/errors.json`. Prediction timing goes to `results/diagnostics/inference.json`. The run took about 51 minutes.

### Out-of-fold mistakes

Each clip is scored once, on the fold that held it out. Accuracy below matches the earlier reported points for these settings (HMM peak, SVM `C`/`gamma` tie, CNN and YAMNet selected rows). Mean trimmed length is almost the same for correct and incorrect clips, so short vs long meows do not explain the misses. Errors split across both breeds; YAMNet is the only model with a clear European excess in the error count (98 EU vs 61 MC).

| Model | Accuracy | Errors | MC errors | EU errors | Mean trimmed (correct / incorrect) |
| --- | --- | --- | --- | --- | --- |
| DAG-HMM | 77.7% | 98 | 53 | 45 | 1.83 s / 1.76 s |
| Class-specific HMM | 78.9% | 93 | 50 | 43 | 1.84 s / 1.71 s |
| RBF-SVM | 80.2% | 87 | 46 | 41 | 1.83 s / 1.75 s |
| CNN | 67.3% | 144 | 69 | 75 | 1.82 s / 1.79 s |
| YAMNet | 63.9% | 159 | 61 | 98 | 1.83 s / 1.78 s |

Confusion counts for the class-specific HMM (rows are true labels, columns are predictions). Isolation is the strongest diagonal. Food and brushing trade off with each other and with isolation.

| True \ Pred | F | I | B |
| --- | --- | --- | --- |
| F | 54 | 20 | 18 |
| I | 7 | 203 | 11 |
| B | 18 | 19 | 90 |

The same pattern holds for the other models: isolation is easiest, and the hard pairs are food↔brushing and food/brushing→isolation. Up to five example filenames per off-diagonal cell are listed in `errors.json`.

### Inference time

Timed on the machine in [Hardware and runtime](#hardware-and-runtime): AMD Ryzen 5 7600X (6 cores / 12 threads), 32 GB RAM, Windows 11, Python 3.12, CPU-only PyTorch and TensorFlow, default `--n-jobs 6`. Model times are prediction only, summed over the ten test folds, then divided by 440 clips. The feature front end is one pass of MFCC and temporal-modulation extraction over the trimmed clips. The YAMNet backbone is one frozen-network pass; the YAMNet row below is only the logistic head on cached embeddings.

| Stage | ms/clip |
| --- | --- |
| Feature front end (MFCC + modulation) | 42.20 |
| YAMNet backbone | 7.50 |
| DAG-HMM predict | 6.28 |
| Class-specific HMM predict | 4.41 |
| CNN predict | 0.96 |
| RBF-SVM predict | 0.06 |
| YAMNet logistic head | 0.01 |

Feature extraction dominates. Among classifiers, the HMMs are the slowest to score a clip; the SVM and YAMNet head are effectively free once features or embeddings exist. Wall-clock times elsewhere in this report (grids, CNN, diagnostics) were measured on the same machine unless noted.

## Limitations

- The public Zenodo release has 440 files. The paper trained on 448. The eight missing clips are not in this repository.
- openSMILE left pre-emphasis, cepstral liftering, and the energy formula unpublished. This pipeline uses pre-emphasis 0.97, no lifter, and log frame energy.
- Temporal modulation uses an in-repo gammatone filterbank. The paper used the MATLAB Modulation Toolbox, and those preset parameters were not released.
- The paper’s HMMs were Torch7 C++ (`torch.ch`), which is abandoned and is not PyTorch. No trained models were released. `hmmlearn` is the stand-in.
- The paper does not publish the fold seed, the stratification, or the inner validation fraction. This run uses stratified 10-fold with seed 42 and a 20% inner holdout. The fold standard deviation is about 4 points, which does not account for the 24-point DAG gap.
- Reaching 95.94% would require the missing clips and those unpublished settings. The search above moves accuracy by a few points inside a 56–72% band.

## Setup

```text
python -m pip install -r requirements.txt
python main.py --data-dir data/raw --download
```

`--download` fetches `dataset.zip` from Zenodo into `data/raw` and extracts it. Training uses the CPU. `hmmlearn` and LIBSVM do not run on a GPU.

### Hardware and runtime

Accuracy numbers should reproduce across machines with the same seed and code. Wall-clock times and the inference ms/clip table do not; they were measured on this host:

| Item | Value |
| --- | --- |
| CPU | AMD Ryzen 5 7600X (6 cores, 12 threads) |
| RAM | 32 GB |
| GPU | none (CPU-only runs) |
| OS | Windows 11 Pro (build 26300) |
| Python | 3.12.10 |
| Key packages | NumPy 2.5, scikit-learn 1.9, hmmlearn 0.3.3, PyTorch 2.15+cpu, TensorFlow 2.22 |
| Parallelism | `--n-jobs 6` (one worker per physical core); BLAS pinned to one thread per process |

On that machine the full 10-fold paper-settings grid took about 49 minutes, the nine-setting screen plus its winning full refit about 89 minutes, and `--diagnostics` about 51 minutes. Leave `--n-jobs` at the number of physical cores so OpenBLAS does not fight the worker pool.

## Commands

```text
python main.py --smoke
python main.py --data-dir data/raw --cache data/features_cache.npz
python main.py --quick
python main.py --baselines-only
python main.py --svm-grid
python main.py --hmm-grid
python main.py --modulation
python main.py --cnn
python main.py --yamnet
python main.py --paper-settings
python main.py --group-by-cat
python main.py --one-cat
python main.py --cross-breed
python main.py --diagnostics
```

`--smoke` checks the filename parser, silence trimming, the 116-dimensional feature layout, DAG routing, and a tiny model fit. It does not need the corpus.

`--quick` searches fewer HMM settings (`states` in {3, 5}, `mixtures` in {1, 2}, 10 EM iterations) on the DAG-HMM, and on the class-specific HMM when `--paper-settings` is set.

`--baselines-only` fits the DAG-HMM, class-specific HMM, and RBF-SVM at library defaults and writes `results/default-baselines/`.

`--svm-grid` scores the RBF-SVM on the joint `C` and `gamma` grid and writes `results/svm-c-gamma/`.

`--hmm-grid` scores the DAG-HMM and the class-specific HMM on the state and mixture grid and writes `results/hmm-state-mix/`.

`--modulation` scores MFCC, modulation, and both streams on the same 10 folds. Each stream gets the RBF `C`/`gamma` grid. The HMMs stay at 6 states and 8 mixtures. The report is `results/modulation/summary.json`.

`--cnn` builds a log-mel spectrogram for each trimmed clip and trains a small convolutional network. Screens choose the block count, kernel, mel-band count, and optimizer one at a time, then cross learning rate, dropout, and masking on that network. Winners are chosen on the inner 20% of each training fold. The report is `results/cnn/summary.json`.

`--yamnet` resamples each trimmed clip from 8 kHz to 16 kHz and embeds it with frozen YAMNet. The 4–8 kHz half of YAMNet's mel is empty because the files have no energy there, and those bins stay in the published graph. Frame embeddings are averaged to one 1024-d vector. A logistic head chooses `C` on the inner 20% of each training fold. The same stratified 10-fold split is the paper's cross-validation, shared with the other models so a score difference is a difference in the model. The report is `results/yamnet/summary.json`.

`--paper-settings` is the extra experiment. It fits the class-specific HMM and the RBF-SVM on the state, mixture, `C`, and `gamma` grids and writes `results/paper-settings/`. The main command leaves those two models at library defaults.

`--group-by-cat` swaps the stratified recording split for `GroupKFold` on the cat id. Those folds are uneven because a few cats contribute about 50 clips.

`--one-cat` trains one cat at a time and tests the other cats of each breed. Details are in the one-cat transfer section.

`--cross-breed` trains on all cats of one breed and tests on the other, with within-breed `GroupKFold` controls. Details are in the cross-breed transfer section.

`--diagnostics` refits the five reported models at the settings already chosen: the HMMs at 6 states and 8 mixtures, the RBF-SVM at `C=10` and `gamma=0.1`, and the CNN and YAMNet cells saved in their `selected_folds`. It uses the same 10 folds. Out-of-fold mistakes, including up to five example files per confusion, are written to `results/diagnostics/errors.json`. Prediction time, the shared feature front end, and one frozen YAMNet pass are written to `results/diagnostics/inference.json`.

Reports are written to `results/metrics.json` and `results/confusion_matrix_dag.csv`.

## Pipeline

1. Parse `C_NNNNN_BB_SS_OOOOO_RXX.wav`. The first character is the label (`F`, `I`, or `B`); `NNNNN` is the cat id; `BB` is `MC` or `EU`.
2. Trim the 0.5 s silence handles with a Sohn et al. (1999) likelihood-ratio detector. An energy and spectral-flatness rule is the fallback. A clip shorter than 150 ms after trimming is expanded around its peak to 300 ms.
3. Extract 52 MFCC features (12 coefficients, log energy, and three derivatives) and 64 temporal-modulation features (16 gammatone channels by 4 bands from 0–32 Hz). The mel matrix is the HTK scale with Slaney area normalization, the same settings as `librosa.filters.mel(..., htk=True, norm="slaney")`, implemented in-repo so extraction does not import Numba. The modulation window is 160 ms, centered on each 30 ms MFCC frame, because a 30 ms window cannot resolve those modulation frequencies.
4. Cache the sequences in `data/features_cache.npz`. Inside each fold, `StandardScaler` is fit on training frames only.
5. Tune pairwise diagonal GMM-HMMs on an inner 20% holdout and place the most accurate pair at the root of the DAG. The baselines are a flat 3-class GMM-HMM and an RBF-SVM on utterance mean and standard deviation, both at library defaults. `--paper-settings` is the run that searches states, mixtures, `C`, and `gamma` for those two models.

The outer split is `StratifiedKFold(n_splits=10, shuffle=True, random_state=42)`.

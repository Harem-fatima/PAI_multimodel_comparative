# Viva guide

**What is the project?** Three binary or multi-class security problems, solved with the same four algorithms so they can be compared fairly.

**What do the three classes do?** DataSetManager prepares data, ModelBenchmark trains and scores models, Visualizer draws plots. `main.py` connects them. Each class has one job (modular design).

**What is data leakage?** When information from test data is used in training. We split first, then learn the median, encoder and scaler from the training data only.

**Why stratify?** It keeps the same class ratio in train and test. This matters for FTP brute force, which has only 53 rows.

**Why scaling?** KNN measures distance, so a feature with big values (like web traffic) would control the distance. Logistic Regression also learns faster with scaled data. Trees only ask "is value > threshold?", so they do not need it.

**Logistic vs Linear Regression?** Linear Regression predicts a number. Logistic Regression takes the same weighted sum, passes it through the sigmoid function to get a probability between 0 and 1, then picks a class.

**Euclidean vs Manhattan?** Euclidean is the straight line distance: square root of the sum of squared differences. Manhattan is the sum of absolute differences.

**Small k vs large k?** Small k follows the training data closely and can overfit. Large k is smoother and can underfit.

**How do you see overfitting?** Training score is much higher than test score. The full depth tree scores about 100% on training but lower on test.

**Why is Random Forest better than one tree?** It trains 100 trees on random samples of rows, each split looks at random features, and the trees vote. Their separate mistakes cancel out.

**Precision, Recall, F1?**
- Precision = TP / (TP + FP): of everything flagged, how much was really bad.
- Recall = TP / (TP + FN): of all real attacks, how many we caught.
- F1 = 2 x P x R / (P + R).

**What is macro average?** Calculate the score for each class, then take a simple average. A small class counts as much as a big one.

**Why is accuracy not enough?** On intrusion data, unscaled Logistic Regression has 97.3% accuracy but 0.784 macro F1, because it found only 2 of 11 FTP attacks.

**What is One-Hot Encoding?** Protocol numbers 0, 6, 17 are names, not amounts. Each becomes its own 0/1 column.

**Why remove duplicates?** Android data had 7,775 repeated rows. The same row in train and test would make scores look better than they are.

**Which model is best?** Random Forest for phishing. For Android, Random Forest by accuracy and F1, but KNN (k=3, Manhattan) by recall. For intrusion, the top three are practically tied.

**Are the intrusion results realistic?** No. It is a small, clean sample with a few very different attack types. Real traffic would be harder.

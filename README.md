# Wasserstein Distance Under Noise: A Small Experiment
 
A small Python experiment that adds noise to a dataset at several levels, measures how far the noisy data moves from the original using optimal transport (Wasserstein distance), and checks how a simple classifier's accuracy changes.
 
I made this to learn the basics of optimal transport and the POT library before applying for a research internship. It is a learning project, not a research result.
 
## What it does
 
1. Loads the Iris dataset and standardizes the features.
2. Adds Laplace noise to the training data at several scales (0, 0.1, 0.25, 0.5, 1.0, 2.0).
3. For each noise level, computes:
   - the exact Wasserstein-2 distance between the original and noisy training data (`ot.emd2`),
   - the entropy-regularized Sinkhorn distance (`ot.sinkhorn2`, `reg=0.5`),
   - the test accuracy of a logistic regression trained on the noisy data.
4. Plots distance against noise scale, and accuracy against noise scale, and saves the figure as `results.png`.
## How to run
 
```
python -m pip install pot numpy scipy scikit-learn matplotlib
python wasserstein_noise.py
```
 
The script prints one line per noise level and writes `results.png`.
 
## Results
 
![Results](results.png)
 
- Distance vs. noise: The exact Wasserstein distance rises steadily with the noise scale, from 0 with no noise to about 4.8 at scale 2.0, and it is roughly linear.
- Accuracy vs. noise: Accuracy stays at about 0.98 up to a noise scale of 0.25, then drops to about 0.89 at 0.5, 0.82 at 1.0, and 0.80 at 2.0.
- Exact vs. Sinkhorn: The two differ at low noise (Sinkhorn is about 0.67 even with no noise, while exact is 0), and they become close as the noise grows. A likely reason is that entropic regularization adds a bias, so even identical datasets get a non-zero value, and this bias matters less once the true distance is large.
## Limitations
 
- The Laplace noise is only a stand-in for privacy noise. It is **not** a real differential-privacy mechanism: the noise is not calibrated to the data's sensitivity, and there is no privacy budget (epsilon) or privacy accounting.
- Iris is a very small dataset, and the results come from a single random seed, so they should be read as an illustration, not as evidence.
- The Sinkhorn value depends on the regularization strength `reg`, which I did not tune.

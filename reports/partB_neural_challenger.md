# Part B - Neural Network Challenger

## Task 20 - Training and Early Stopping

Maximum epochs: 60

Early stopping patience: 8

Scheduler: ReduceLROnPlateau

Scheduler factor: 0.5

Scheduler patience: 3

PR-AUC is measured using average precision.

Learning rate is recorded before each epoch.

| Epoch | Training loss | Validation loss | Validation PR-AUC | Learning rate |
|---:|---:|---:|---:|---:|
| 1 | 1.440048 | 1.162059 | 0.210841 | 0.00100000 | 
| 2 | 1.162826 | 1.063398 | 0.264421 | 0.00100000 | 
| 3 | 1.091658 | 1.037947 | 0.282694 | 0.00100000 | 
| 4 | 1.058190 | 1.018399 | 0.297769 | 0.00100000 | 
| 5 | 1.030185 | 1.013099 | 0.306605 | 0.00100000 | 
| 6 | 1.005793 | 1.006158 | 0.314960 | 0.00100000 | 
| 7 | 0.986643 | 1.005376 | 0.310387 | 0.00100000 | 
| 8 | 0.969496 | 1.013954 | 0.306854 | 0.00100000 | 
| 9 | 0.953024 | 1.016842 | 0.312260 | 0.00100000 | 
| 10 | 0.938313 | 1.024859 | 0.305868 | 0.00100000 | 
| 11 | 0.933896 | 1.021817 | 0.310674 | 0.00050000 | 
| 12 | 0.919386 | 1.032596 | 0.300142 | 0.00050000 | 
| 13 | 0.910232 | 1.031411 | 0.306511 | 0.00050000 | 
| 14 | 0.909660 | 1.036801 | 0.298242 | 0.00050000 | 

### Training Summary

- Epochs completed: 14
- Best epoch: 6
- Best validation PR-AUC: 0.314960
- Early stopping triggered: True
- Maximum logit difference: 0.0000000000
- Checkpoint reload verification: PASSED

The test set was not used for early stopping or checkpoint selection.

## Task 21 - Final Model Comparison

Both models use the same held-out test set.

Stage 2 threshold selected using training OOF predictions.

Neural threshold selected using validation predictions only.

| Model | Threshold | PR-AUC | Recall | Precision | Cost INR per 1000 |
|---|---:|---:|---:|---:|---:|
| Default Logistic Regression | 0.13 | 0.333148 | 0.515924 | 0.256329 | 5286.37 |
| Neural Network MLP | 0.65 | 0.306973 | 0.503185 | 0.236527 | 5512.12 |

### Final Deployment Recommendation

Default Logistic Regression is recommended for production deployment. On the same held-out test set, it achieved a higher PR-AUC (0.333148 versus 0.306973), higher recall (0.515924 versus 0.503185), and higher precision (0.256329 versus 0.236527) than the neural network. Its operating cost was INR 5286.37 per 1000 orders, compared with INR 5512.12 for the neural network, saving INR 225.75 per 1000 orders. Logistic Regression is also easier to interpret through its coefficients and simpler to maintain. The neural network should be retained as an experimental challenger, while Logistics Regression should be served using its training-selected threshold of 0.13.

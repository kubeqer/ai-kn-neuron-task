# ai-kn-neuron-task

this is a task for a students scientific association. the task is to train a classification model to classify adhd 
patients based on their eeg signals.

dataset: [EEG Dataset for ADHD](https://www.kaggle.com/datasets/danizo/eeg-dataset-for-adhd?resource=download)

# evaluation
```bash
Control (0) accuracy: 0.7888  (463/587)
ADHD    (1) accuracy: 0.9697  (1089/1123)
test/acc            0.9076023101806641
```
firsty the model achieves almost 91% accuracy on the test set. its a good sign.
recall in the adhd class is higher than the control class. it suggest that the model would work better if i added weights.
the model is not overfitting, because i was monitoring the validation los and saving the best model based on it.
![val_loss.png](img/val_loss.png)
# modules description
## config
configuration classes

## consts
constant paths

## datamodule
lightningdatamodule that orchestrates the full data pipeline. it loads the csv, 
extracts features/labels/groups, performs train/val/test splitting, 
fits a standardscaler on train and applies it to val/test, then wraps everything into dataset instances.

## dataset
custom pytorch dataset that creates sliding windows from per subject eeg signals. it groups rows by id, slides 
a window of window_size with a given stride over each subject's time series, 
and assigns the subject's label to every window.

## model
- takes eeg windows of shape (batch, window_size, 19) and transposes so electrodes become conv1d input channels
- single conv1d layer extracts local temporal patterns
- batchnorm, relu, and dropout(0.5) for stabilization and regularization
- adaptiveavgpool1d(1) compresses the time dimension to one value per filter
- linear layer outputs a single logit — binary adhd vs. control via bcewithlogitsloss
- adam optimizer with reducelronplateau scheduler that lowers lr when val/loss stalls

## main
runs training, evaluation and saves splits.

## train
evaluation script for the model

# how to run the project
## setup
```bash
git clone https://github.com/kubeqer/ai-kn-neuron-task.git
git lfs install
git lfs pull
uv sync
```
## train and evaluate
```bash
uv run python main.py
```

## evaluate described model
```bash
uv run python test.py
```
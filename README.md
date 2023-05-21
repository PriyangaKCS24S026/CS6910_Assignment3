# CS6910_Assignment_3
Repository for assignment 3 with seqtoseq model for transliteration

train.py file contains code for training the sequence2sequence encoder-decoder model.

The code can be run as such using python3 train.py to start the training with final sweep runs.The code is written in a way to customize passing hyper parameter values like cell_type supporting - lstm,gru,rnn with drop out rate and number of encoder and decoder layers.

start_sweep() - starts the sweep training
begin_train() - To begin the model training
calc_accuracy() takes trained model and data as an argument to do the evaluation on test set.

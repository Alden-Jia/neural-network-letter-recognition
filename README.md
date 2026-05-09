# Neural Network Letter Recognition

A multi-layer feedforward neural network for recognising handwritten characters, implemented in C++ with a Qt graphical interface. Developed as part of the **Studies in Intelligent Systems (159.740)** course at Massey University.

## Overview

This project implements a deep neural network trained on the UCI Letter Recognition dataset to classify 26 English capital letters based on 16 statistical features extracted from character images.

## Features

- Multi-layer feedforward network with **2 hidden layers** and **Softmax output layer**
- **Backpropagation** learning algorithm with configurable learning rate
- **Sigmoid** activation for hidden layers; **Softmax** for output classification
- Fixed random seed (123) for reproducible results
- Training continues until max epochs reached or target accuracy met
- Save and load trained weights to/from file
- Shuffle training data before each epoch
- Records MSE and classification accuracy per epoch to CSV
- Qt GUI supporting: data loading, network initialisation, training, testing, weight management

## Network Architecture

| Layer | Size |
|-------|------|
| Input | 16 neurons |
| Hidden 1 | Configurable |
| Hidden 2 | Configurable |
| Output | 26 neurons (Softmax) |

## Dataset

UCI Letter Recognition Dataset — 20,000 samples total
- Training set: first 16,000 samples
- Test set: remaining 4,000 samples

Source: http://archive.uci.edu/ml/datasets/Letter+Recognition

## Performance Metrics

- Mean Squared Error (MSE)
- Percentage of Good Classification (PGC)
- Confusion Matrix (best configuration)

## Requirements

- Qt 6.x
- g++ 15.1 or later
- MinGW (Windows) or equivalent C++ compiler

## Build

Open `LetterRecognition.pro` in Qt Creator and build using the Desktop Qt kit.

## Author

Aowei Jia — Massey University, Auckland, New Zealand

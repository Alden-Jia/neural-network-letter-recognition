#ifndef BACKPROPAGATION_H
#define BACKPROPAGATION_H

#include <iostream>
#include <stdio.h>
#include <stdlib.h>
#include <math.h>
#include <time.h>
#include <QDebug>
#include <QFile>
#include <QTextStream>
#include <QDataStream>
#include "globalVariables.h"

using namespace std;

class Backpropagation
{
public:
    Backpropagation();
    void initialise();
    void saveWeights(QString fileName);
    void loadWeights(QString fileName);

    void feedForward();
    void backPropagate();

    // activations
    double sigmoid(double x);
    double dSigmoid_fromOutput(double y); // y = sigmoid(x)
    void softmax(double* z_in, double* out, int K);

    void assignRandomWeights();
    double trainNetwork();       // trains 1 epoch; returns Accumulated SSE (for display)
    double getError_SSE();
    int action(double *vector);  // argmax
    double* testNetwork(LetterStructure testPattern);
    double RAND_WEIGHT();

private:
    // ------- Network weights (with bias rows) -------
    // Input -> Hidden1
    double wih1[INPUT_NEURONS+1][HIDDEN1_NEURONS];

    // Hidden1 -> Hidden2
    double wh1h2[HIDDEN1_NEURONS+1][HIDDEN2_NEURONS];

    // Hidden2 -> Output
    double who[HIDDEN2_NEURONS+1][OUTPUT_NEURONS];

    // ------- Activations -------
    double inputs[INPUT_NEURONS];
    double h1[HIDDEN1_NEURONS];
    double h2[HIDDEN2_NEURONS];
    double target[OUTPUT_NEURONS];
    double actual[OUTPUT_NEURONS];   // softmax probabilities

    // ------- Errors (deltas) -------
    double dOut[OUTPUT_NEURONS];
    double dH2[HIDDEN2_NEURONS];
    double dH1[HIDDEN1_NEURONS];

    // -------- Misc --------
    double SSE;
    int sample;

    // forward helpers
    void denseLayer(const double* in, int inD,
                    double W[][HIDDEN1_NEURONS], int outD,
                    double* out, bool applySigmoid);

    // but we need overloaded-like helpers for fixed dims; we’ll keep per-layer code in .cpp for clarity
};

#endif // BACKPROPAGATION_H

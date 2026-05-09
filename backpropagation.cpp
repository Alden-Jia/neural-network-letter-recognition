#include "backpropagation.h"

#define sqr(x) ((x)*(x))
#define getSRand() ((float)rand()/(float)RAND_MAX)

// Random weight in (-0.5, 0.5)
double Backpropagation::RAND_WEIGHT(){
    return ( (static_cast<double>(rand()) / static_cast<double>(RAND_MAX)) - 0.5 );
}

// Constructor: set up network state
Backpropagation::Backpropagation() { initialise(); }

void Backpropagation::initialise()
{
    SSE = 0.0;   // reset error
    sample = 0;  // reset sample index

    srand(123);               // fixed seed so runs are reproducible
    assignRandomWeights();    // random init of all weights
}

double Backpropagation::getError_SSE(){ return SSE; }

// ---------- I/O: weights ----------
// Save all weights to a text file (CSV-like rows)
void Backpropagation::saveWeights(QString fileName){
    QFile f(fileName);
    if(!f.open(QIODevice::WriteOnly | QIODevice::Text)){
        qDebug() << "Could not open weight file for writing.";
        return;
    }
    QTextStream out(&f);

    // who (H2->Out), each line is one output row, last value is bias
    for (int outIdx=0; outIdx<OUTPUT_NEURONS; ++outIdx){
        for (int h=0; h<HIDDEN2_NEURONS; ++h) out << who[h][outIdx] << ",";
        out << who[HIDDEN2_NEURONS][outIdx] << "\n"; // bias
    }
    // wh1h2 (H1->H2), each line is one H2 neuron, last value is bias
    for (int h2i=0; h2i<HIDDEN2_NEURONS; ++h2i){
        for (int h1i=0; h1i<HIDDEN1_NEURONS; ++h1i) out << wh1h2[h1i][h2i] << ",";
        out << wh1h2[HIDDEN1_NEURONS][h2i] << "\n"; // bias
    }
    // wih1 (In->H1), each line is one H1 neuron, last value is bias
    for (int h1i=0; h1i<HIDDEN1_NEURONS; ++h1i){
        for (int inp=0; inp<INPUT_NEURONS; ++inp) out << wih1[inp][h1i] << ",";
        out << wih1[INPUT_NEURONS][h1i] << "\n"; // bias
    }
    f.close();
    qDebug() << "Weights saved.";
}

// Load all weights from a text file
void Backpropagation::loadWeights(QString fileName){
    QFile f(fileName);
    if(!f.open(QIODevice::ReadOnly | QIODevice::Text)){
        qDebug() << "Could not open weight file for reading.";
        return;
    }
    QTextStream in(&f);
    QString line; QChar comma;

    // who: read each output row
    for (int outIdx=0; outIdx<OUTPUT_NEURONS; ++outIdx){
        line = in.readLine();
        QTextStream s(&line);
        for (int h=0; h<HIDDEN2_NEURONS; ++h){ s >> who[h][outIdx] >> comma; }
        s >> who[HIDDEN2_NEURONS][outIdx];
    }
    // wh1h2: read each H2 row
    for (int h2i=0; h2i<HIDDEN2_NEURONS; ++h2i){
        line = in.readLine();
        QTextStream s(&line);
        for (int h1i=0; h1i<HIDDEN1_NEURONS; ++h1i){ s >> wh1h2[h1i][h2i] >> comma; }
        s >> wh1h2[HIDDEN1_NEURONS][h2i];
    }
    // wih1: read each H1 row
    for (int h1i=0; h1i<HIDDEN1_NEURONS; ++h1i){
        line = in.readLine();
        QTextStream s(&line);
        for (int inp=0; inp<INPUT_NEURONS; ++inp){ s >> wih1[inp][h1i] >> comma; }
        s >> wih1[INPUT_NEURONS][h1i];
    }
    f.close();
    qDebug() << "Weights loaded.";
}

// ---------- math ----------
// Sigmoid activation
double Backpropagation::sigmoid(double x) { return 1.0 / (1.0 + exp(-x)); }
// If y = sigmoid(x), derivative is y*(1-y)
double Backpropagation::dSigmoid_fromOutput(double y) { return y * (1.0 - y); }

// Softmax with max-shift for stability
void Backpropagation::softmax(double* z_in, double* out, int K){
    double m = z_in[0];
    for (int i=1; i<K; ++i) if (z_in[i] > m) m = z_in[i];
    double s = 0.0;
    for (int i=0; i<K; ++i){ out[i] = exp(z_in[i] - m); s += out[i]; }
    for (int i=0; i<K; ++i) out[i] /= s;
}

// ---------- random init ----------
// Initialize weights with small random values (Xavier-like scaling)
void Backpropagation::assignRandomWeights()
{
    // standard deviations based on fan_in
    double std1 = sqrt(1.0 / double(INPUT_NEURONS));
    double std2 = sqrt(1.0 / double(HIDDEN1_NEURONS));
    double std3 = sqrt(1.0 / double(HIDDEN2_NEURONS));

    auto r = [&](double s){ return s * RAND_WEIGHT() * 2.0; }; // scale random number

    // In->H1: last row is bias
    for (int inp=0; inp<INPUT_NEURONS+1; ++inp)
        for (int h1i=0; h1i<HIDDEN1_NEURONS; ++h1i)
            wih1[inp][h1i] = r(std1);

    // H1->H2: last row is bias
    for (int h1i=0; h1i<HIDDEN1_NEURONS+1; ++h1i)
        for (int h2i=0; h2i<HIDDEN2_NEURONS; ++h2i)
            wh1h2[h1i][h2i] = r(std2);

    // H2->Out: last row is bias
    for (int h2i=0; h2i<HIDDEN2_NEURONS+1; ++h2i)
        for (int out=0; out<OUTPUT_NEURONS; ++out)
            who[h2i][out] = r(std3);
}

// ---------- forward ----------
// Forward pass through all layers
void Backpropagation::feedForward()
{
    // layer: In -> H1
    for (int j=0; j<HIDDEN1_NEURONS; ++j){
        double s = 0.0;
        for (int i=0; i<INPUT_NEURONS; ++i) s += inputs[i] * wih1[i][j];
        s += wih1[INPUT_NEURONS][j]; // bias
        h1[j] = sigmoid(s);
    }
    // layer: H1 -> H2
    for (int j=0; j<HIDDEN2_NEURONS; ++j){
        double s = 0.0;
        for (int i=0; i<HIDDEN1_NEURONS; ++i) s += h1[i] * wh1h2[i][j];
        s += wh1h2[HIDDEN1_NEURONS][j]; // bias
        h2[j] = sigmoid(s);
    }
    // layer: H2 -> Out (softmax probs)
    double z[OUTPUT_NEURONS];
    for (int k=0; k<OUTPUT_NEURONS; ++k){
        double s = 0.0;
        for (int i=0; i<HIDDEN2_NEURONS; ++i) s += h2[i] * who[i][k];
        s += who[HIDDEN2_NEURONS][k]; // bias
        z[k] = s;
    }
    softmax(z, actual, OUTPUT_NEURONS); // final probabilities
}

// ---------- backprop (softmax + cross-entropy) ----------
// Backward pass: compute deltas and update all weights
void Backpropagation::backPropagate()
{
    // output deltas: dOut = (target - actual)
    for (int k=0; k<OUTPUT_NEURONS; ++k)
        dOut[k] = (target[k] - actual[k]);

    // hidden2 deltas: backprop from outputs
    for (int j=0; j<HIDDEN2_NEURONS; ++j){
        double s = 0.0;
        for (int k=0; k<OUTPUT_NEURONS; ++k) s += dOut[k] * who[j][k];
        dH2[j] = s * dSigmoid_fromOutput(h2[j]);
    }
    // hidden1 deltas: backprop from H2
    for (int j=0; j<HIDDEN1_NEURONS; ++j){
        double s = 0.0;
        for (int i=0; i<HIDDEN2_NEURONS; ++i) s += dH2[i] * wh1h2[j][i];
        dH1[j] = s * dSigmoid_fromOutput(h1[j]);
    }

    // update: H2->Out (including bias)
    for (int k=0; k<OUTPUT_NEURONS; ++k){
        for (int j=0; j<HIDDEN2_NEURONS; ++j)
            who[j][k] += LEARNING_RATE * dOut[k] * h2[j];
        who[HIDDEN2_NEURONS][k] += LEARNING_RATE * dOut[k]; // bias
    }
    // update: H1->H2 (including bias)
    for (int j=0; j<HIDDEN2_NEURONS; ++j){
        for (int i=0; i<HIDDEN1_NEURONS; ++i)
            wh1h2[i][j] += LEARNING_RATE * dH2[j] * h1[i];
        wh1h2[HIDDEN1_NEURONS][j] += LEARNING_RATE * dH2[j]; // bias
    }
    // update: In->H1 (including bias)
    for (int j=0; j<HIDDEN1_NEURONS; ++j){
        for (int i=0; i<INPUT_NEURONS; ++i)
            wih1[i][j] += LEARNING_RATE * dH1[j] * inputs[i];
        wih1[INPUT_NEURONS][j] += LEARNING_RATE * dH1[j]; // bias
    }
}

// ---------- training ----------
// Train on all training samples once (one epoch)
double Backpropagation::trainNetwork()
{
    if(!patternsLoadedFromFile){
        qDebug() << "No training patterns loaded.";
        return -999.99;
    }
    double accumSSE = 0.0; // sum of 0.5 * squared error

    for (sample=0; sample<NUMBER_OF_TRAINING_PATTERNS; ++sample){
        // inputs already scaled to 0..1
        for (int j=0; j<INPUT_NEURONS; ++j) inputs[j] = letters[sample].f[j];
        // one-hot target
        for (int k=0; k<OUTPUT_NEURONS; ++k) target[k] = (double)letters[sample].outputs[k];

        feedForward(); // run forward pass

        // compute SSE for display: 0.5 * ||target - actual||^2
        double err = 0.0;
        for (int k=0; k<OUTPUT_NEURONS; ++k){
            double e = target[k] - actual[k];
            err += e*e;
        }
        accumSSE += 0.5 * err;

        backPropagate(); // update weights
    }
    return accumSSE; // return total SSE for this epoch
}

// ---------- helpers ----------
// Argmax: pick index of largest value
int Backpropagation::action(double *vector)
{
    int sel = 0; double mx = vector[0];
    for (int i=1; i<OUTPUT_NEURONS; ++i){
        if (vector[i] > mx){ mx = vector[i]; sel = i; }
    }
    return sel;
}

// Test one sample: run forward and return softmax probabilities
double* Backpropagation::testNetwork(LetterStructure testPat){
    for (int j=0; j<INPUT_NEURONS; ++j) inputs[j] = (double)testPat.f[j];
    for (int k=0; k<OUTPUT_NEURONS; ++k) target[k] = (double)testPat.outputs[k];
    feedForward();
    return actual; // softmax probs
}

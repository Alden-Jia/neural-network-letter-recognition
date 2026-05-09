#ifndef GLOBALVARIABLES_H
#define GLOBALVARIABLES_H

//------------------------------------------
// dataset/network sizes
#define INPUT_NEURONS        16

// Two hidden layers (you can tune these):
#define HIDDEN1_NEURONS      128
#define HIDDEN2_NEURONS      64

// Output A..Z (26 classes) using SOFTMAX
#define OUTPUT_NEURONS       26

//------------------------------------------
enum Symbol {
    LETTER_A=0, LETTER_B, LETTER_C, LETTER_D, LETTER_E, LETTER_F, LETTER_G,
    LETTER_H, LETTER_I, LETTER_J, LETTER_K, LETTER_L, LETTER_M, LETTER_N,
    LETTER_O, LETTER_P, LETTER_Q, LETTER_R, LETTER_S, LETTER_T, LETTER_U,
    LETTER_V, LETTER_W, LETTER_X, LETTER_Y, LETTER_Z
};

struct LetterStructure{
    Symbol symbol;
    int outputs[OUTPUT_NEURONS];   // one-hot
    float f[INPUT_NEURONS];        // features (0..1 scaled)
};

extern LetterStructure letters[20001];
extern LetterStructure testPattern;

const int NUMBER_OF_PATTERNS = 20000;
const int NUMBER_OF_TRAINING_PATTERNS = 16000;
const int NUMBER_OF_TEST_PATTERNS = 4000;
extern bool patternsLoadedFromFile;
extern int MAX_EPOCHS;
extern double LEARNING_RATE;

#endif // GLOBALVARIABLES_H

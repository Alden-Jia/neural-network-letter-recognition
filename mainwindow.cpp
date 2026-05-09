#include "mainwindow.h"
#include "ui_mainwindow.h"
#include "globalVariables.h"

#include <QFile>
#include <QTextStream>
#include <QDir>
#include <QDebug>
#include <QDateTime>
#include <QInputDialog>
#include <QLCDNumber>
#include <QCursor>

#include <algorithm>
#include <random>
#include <cmath>

// Short note: this app connects a Qt UI with a simple BP neural network.
// I add plain, simple comments at key places to explain each step.
// Only comments are added; the code stays unchanged.

// -----------------------------------------------------------------------------
// Global dataset buffers (provided by the starter code / globalVariables.h)
// Store all samples: training + test.
// testPattern holds one sample that we feed to the network.
LetterStructure letters[20001];
LetterStructure testPattern;

// Global training state
// Basic training flags and settings.
bool   patternsLoadedFromFile = false; // whether data has been loaded
int    MAX_EPOCHS             = 50;    // max training epochs
double LEARNING_RATE          = 0.01;  // learning rate

// Fisher–Yates shuffle for training set (fixed seed => reproducible)
// Shuffle the training set. Fixed seed for reproducible runs.
static void shuffleTrainingSet()
{
    static std::mt19937 rng(123); // fixed seed for reproducibility
    for (int i = NUMBER_OF_TRAINING_PATTERNS - 1; i > 0; --i) {
        std::uniform_int_distribution<int> dist(0, i);
        int j = dist(rng);
        if (j != i) std::swap(letters[i], letters[j]); // swap two samples
    }
}

// Convert index to letter: 0->A, 1->B, ...
static inline QString letterFromIndex(int idx) {
    if (idx >= 0 && idx < 26) return QString(QChar('A' + idx));
    return QString("?");
}

MainWindow::MainWindow(QWidget *parent) :
    QMainWindow(parent),
    ui(new Ui::MainWindow)
{
    ui->setupUi(this);

    // sensible defaults
    // Set default values and sync them to the UI controls.
    LEARNING_RATE = 0.01;
    patternsLoadedFromFile = false;
    MAX_EPOCHS = 50;

    bp = new Backpropagation; // create BP network object

    // initialise widgets from defaults
    // Show default learning rate and epochs on the widgets.
    ui->spinBox_training_Epochs->setValue(MAX_EPOCHS);
    ui->horizScrollBar_LearningRate->setValue(int(LEARNING_RATE * 1000)); // scrollbar 0..500 -> 0..0.5
    ui->lcdNumber_LearningRate->display(LEARNING_RATE);
}

MainWindow::~MainWindow()
{
    delete ui; // free UI resources
}

// -----------------------------------------------------------------------------
// DATA LOADER: UCI CSV (A,16 ints) — supports two common filenames
// Load dataset: try two common file names, parse line by line, basic checks and normalization.
void MainWindow::on_pushButton_Read_File_clicked()
{
    qDebug() << "\n[Read] cwd =" << QDir::currentPath(); // show current working directory

    const QStringList candidates = {
        "letter-recognition.data",
        "complete_data_set.txt"
    };

    QString chosen;
    for (const QString& name : candidates) {
        if (QFile::exists(name)) { chosen = name; break; } // pick the first existing file
    }

    if (chosen.isEmpty()) {
        patternsLoadedFromFile = false;
        ui->plainTextEdit_results->setPlainText(
            "ERROR: place 'letter-recognition.data' (or 'complete_data_set.txt') in the working directory."
            );
        return;
    }

    QFile file(chosen);
    if (!file.open(QIODevice::ReadOnly | QIODevice::Text)) {
        patternsLoadedFromFile = false;
        qDebug() << "Data file exists but cannot be opened! name=" << chosen;
        ui->plainTextEdit_results->setPlainText("ERROR: cannot open " + chosen);
        return;
    }

    QTextStream in(&file);

    int i = 0;
    int counts[OUTPUT_NEURONS]; for (int k = 0; k < OUTPUT_NEURONS; ++k) counts[k] = 0; // count samples per letter

    while (!in.atEnd() && i < NUMBER_OF_PATTERNS) {
        // Format: L,16ints
        // Each line: one letter + 16 integers (0..15)
        QString line = in.readLine().trimmed();
        if (line.isEmpty()) continue;

        QStringList parts = line.split(',', Qt::SkipEmptyParts);
        if (parts.size() != 17) continue; // skip invalid rows

        QChar ch = parts[0].trimmed().at(0).toUpper();
        if (ch < 'A' || ch > 'Z') continue; // skip non A..Z rows
        int label = ch.unicode() - QChar('A').unicode();
        letters[i].symbol = static_cast<Symbol>(label); // save target class

        // scale 0..15 -> [0,1]
        // Normalize features to 0..1
        for (int j = 0; j < 16; ++j) {
            bool ok = false;
            int v = parts[j + 1].toInt(&ok);
            if (!ok) v = 0;
            if      (v <  0) v = 0;
            else if (v > 15) v = 15;
            letters[i].f[j] = float(v) / 15.0f;
        }

        // one-hot target
        // Build one-hot target vector.
        for (int k = 0; k < OUTPUT_NEURONS; ++k) letters[i].outputs[k] = 0;
        letters[i].outputs[label] = 1;
        counts[label]++;

        ++i; // move to next sample
    }
    file.close();

    // Show load summary: total and per-letter counts.
    QString msg;
    msg += "Opened: " + chosen + "\n";
    msg += QString("Loaded %1 patterns (expected 20000)\n").arg(i);
    for (int k = 0; k < OUTPUT_NEURONS; ++k) {
        msg += QString("count[%1]=%2\n").arg(letterFromIndex(k)).arg(counts[k]);
    }
    msg += "done.";
    ui->plainTextEdit_results->setPlainText(msg);
    qApp->processEvents();

    patternsLoadedFromFile = true; // data ready
}

// -----------------------------------------------------------------------------
// Learning rate slider
// Map scrollbar value to learning rate and show it.
void MainWindow::on_horizScrollBar_LearningRate_valueChanged(int value)
{
    double lr = value / 1000.0;  // map [0..500] -> [0..0.5]
    ui->lcdNumber_LearningRate->setSegmentStyle(QLCDNumber::Filled);
    ui->lcdNumber_LearningRate->display(lr);
    LEARNING_RATE = lr; // update global learning rate
}

// -----------------------------------------------------------------------------
// Classify single manual test pattern
// Type one sample by hand, get 26 letter probabilities, and show correct/incorrect.
void MainWindow::on_pushButton_Classify_Test_Pattern_clicked()
{
    // Input format example:  A,2,8,3,5,1,8,13,0,6,6,10,8,0,8,0,8
    QString raw = ui->plainTextEdit_Input_Pattern->toPlainText().trimmed();
    if (raw.isEmpty()) return;

    QStringList parts = raw.split(',', Qt::SkipEmptyParts);
    if (parts.size() != 17) {
        ui->label_Classification->setText("Need: L,16 ints");
        return;
    }

    QChar ch = parts[0].trimmed().at(0).toUpper();
    int label = (ch >= 'A' && ch <= 'Z') ? (ch.unicode() - QChar('A').unicode()) : 0;
    testPattern.symbol = static_cast<Symbol>(label); // store true label

    // Read and normalize features.
    for (int j = 0; j < INPUT_NEURONS; ++j) {
        int v = parts[j + 1].toInt();
        if (v < 0) v = 0;
        if (v > 15) v = 15;
        testPattern.f[j] = float(v) / 15.0f;
    }
    for (int k = 0; k < OUTPUT_NEURONS; ++k) testPattern.outputs[k] = 0;
    testPattern.outputs[label] = 1;

    double* p = bp->testNetwork(testPattern); // softmax probabilities

    // update 26 LCDs
    // Show probabilities on 26 LCD widgets.
    ui->lcdNumber_A->display(p[0]);  ui->lcdNumber_B->display(p[1]);  ui->lcdNumber_C->display(p[2]);
    ui->lcdNumber_D->display(p[3]);  ui->lcdNumber_E->display(p[4]);  ui->lcdNumber_F->display(p[5]);
    ui->lcdNumber_G->display(p[6]);  ui->lcdNumber_H->display(p[7]);  ui->lcdNumber_I->display(p[8]);
    ui->lcdNumber_J->display(p[9]);  ui->lcdNumber_K->display(p[10]); ui->lcdNumber_L->display(p[11]);
    ui->lcdNumber_M->display(p[12]); ui->lcdNumber_N->display(p[13]); ui->lcdNumber_O->display(p[14]);
    ui->lcdNumber_P->display(p[15]); ui->lcdNumber_Q->display(p[16]); ui->lcdNumber_R->display(p[17]);
    ui->lcdNumber_S->display(p[18]); ui->lcdNumber_T->display(p[19]); ui->lcdNumber_U->display(p[20]);
    ui->lcdNumber_V->display(p[21]); ui->lcdNumber_W->display(p[22]); ui->lcdNumber_X->display(p[23]);
    ui->lcdNumber_Y->display(p[24]); ui->lcdNumber_Z->display(p[25]);

    // correctness message
    // Show if prediction is correct and the expected/actual letters.
    int pred = bp->action(p);
    QString desired = letterFromIndex(label);
    QString got     = letterFromIndex(pred);
    if (pred == label)
        ui->label_Classification->setText("Correct! desired=" + desired + " actual=" + got);
    else
        ui->label_Classification->setText("Wrong. desired=" + desired + " actual=" + got);
}

// -----------------------------------------------------------------------------
// Full training with logging + early stopping on TEST PGC
// Train full loop: evaluate each epoch, write logs, and early-stop by test accuracy.
void MainWindow::on_pushButton_Train_Network_Max_Epochs_clicked()
{
    if (!patternsLoadedFromFile) {
        ui->plainTextEdit_results->setPlainText("Load the dataset first."); // make sure data is loaded
        return;
    }

    // open/append training log
    // Open log file. If first time, write header line.
    QFile log("training_log.csv");
    bool newFile = !log.exists();
    if (!log.open(QIODevice::WriteOnly | QIODevice::Append | QIODevice::Text)) {
        ui->plainTextEdit_results->setPlainText("ERROR: cannot open training_log.csv for writing.");
        return;
    }
    QTextStream logOut(&log);
    if (newFile) logOut << "timestamp,epoch,SSE,MSE,PGC_train,PGC_test\n";

    // ask for early stopping target on TEST PGC (%)
    // Ask user for an early-stopping threshold on TEST PGC.
    bool ok = false;
    int targetPGC = QInputDialog::getInt(
        this, "Early stopping",
        "Stop when TEST PGC (%) reaches:",
        85 /*default*/, 1, 100, 1, &ok
        );

    // helper: evaluate PGC (and SSE if requested) over [start,end)
    // Evaluate accuracy on [start, end) and optionally accumulate SSE.
    auto evalRange = [&](int start, int end, double* outSSE) -> double {
        int correct = 0;
        double sse = 0.0;
        for (int i = start; i < end; ++i) {
            for (int j = 0; j < INPUT_NEURONS; ++j)  testPattern.f[j]       = letters[i].f[j];
            for (int k = 0; k < OUTPUT_NEURONS; ++k) testPattern.outputs[k] = letters[i].outputs[k];
            testPattern.symbol = letters[i].symbol;

            double* p = bp->testNetwork(testPattern);
            int pred = bp->action(p);
            int want = 0; for (int k = 0; k < OUTPUT_NEURONS; ++k) if (testPattern.outputs[k] == 1) { want = k; break; }
            if (pred == want) ++correct;

            if (outSSE) {
                for (int k = 0; k < OUTPUT_NEURONS; ++k) {
                    double t = (k == want) ? 1.0 : 0.0;
                    double d = t - p[k];
                    sse += d * d;
                }
            }
        }
        if (outSSE) *outSSE = sse;
        return 100.0 * double(correct) / double(end - start);
    };

    MAX_EPOCHS = ui->spinBox_training_Epochs->value(); // read epochs from UI
    QApplication::setOverrideCursor(QCursor(Qt::WaitCursor)); // show busy cursor while training

    for (int e = 1; e <= MAX_EPOCHS; ++e) {
        // 1) shuffle training set for each epoch
        // Shuffle before each epoch.
        shuffleTrainingSet();

        // 2) train one epoch — returns SSE on training set
        // Train one epoch. Get SSE over the training set.
        double SSE = bp->trainNetwork();
        double MSE = SSE / double(NUMBER_OF_TRAINING_PATTERNS);

        // 3) evaluate on train/test
        // Evaluate on both training and test sets.
        double sse_train = 0.0, sse_test = 0.0;
        double pgc_train = evalRange(0, NUMBER_OF_TRAINING_PATTERNS, &sse_train);
        double pgc_test  = evalRange(NUMBER_OF_TRAINING_PATTERNS, NUMBER_OF_PATTERNS, &sse_test);
        double mse_train = sse_train / double(NUMBER_OF_TRAINING_PATTERNS);
        double mse_test  = sse_test  / double(NUMBER_OF_TEST_PATTERNS);

        // 4) update UI
        // Update numbers on the UI.
        ui->lcdNumber_SSE->display(SSE); // show training SSE
        ui->lcdNumber_percentageOfGoodClassification->display(pgc_train); // show TRAIN PGC
        ui->plainTextEdit_results->setPlainText(
            "Training in progress...\nEpoch=" + QString::number(e) +
            "\nTrain: MSE=" + QString::number(mse_train, 'f', 6) + "  PGC=" + QString::number(pgc_train, 'f', 2) + "%" +
            "\nTest : MSE=" + QString::number(mse_test , 'f', 6) + "  PGC=" + QString::number(pgc_test , 'f', 2) + "%"
            );
        qApp->processEvents();

        // 5) append to CSV log
        // Write one line to the CSV log.
        const QString ts = QDateTime::currentDateTime().toString(Qt::ISODate);
        logOut << ts << "," << e << "," << SSE << "," << MSE << "," << pgc_train << "," << pgc_test << "\n";

        // 6) early stopping on TEST PGC
        // If test PGC reaches the target, save weights and stop early.
        if (ok && pgc_test >= targetPGC) {
            bp->saveWeights(ui->plainTextEdit_saveWeightsAs->toPlainText());
            ui->plainTextEdit_results->appendPlainText(
                "\nStopped early: TEST PGC reached threshold (" + QString::number(targetPGC) + "%)."
                );
            break;
        }

        // 7) autosave every 50 epochs
        // Periodically save weights to avoid losing progress.
        if (e % 50 == 0) {
            bp->saveWeights(ui->plainTextEdit_saveWeightsAs->toPlainText());
            ui->plainTextEdit_results->appendPlainText("Weights autosaved.");
        }
    }
    log.close();
    QApplication::restoreOverrideCursor(); // restore mouse cursor
}

// -----------------------------------------------------------------------------
// Init network
// Initialize network parameters. Then you can start training.
void MainWindow::on_pushButton_Initialise_Network_clicked()
{
    bp->initialise();
}

// -----------------------------------------------------------------------------
// Evaluate on TEST SET + save confusion matrix to CSV
// Run on the test set, compute confusion matrix, and save it as CSV.
void MainWindow::on_pushButton_Test_All_Patterns_clicked()
{
    if (!patternsLoadedFromFile) {
        ui->plainTextEdit_results->setPlainText("Load the dataset first.");
        return;
    }

    // confusion matrix and metrics
    // Confusion matrix and metric counters.
    int cm[26][26] = {{0}};
    int correct = 0;
    double sse_test = 0.0;

    for (int i = NUMBER_OF_TRAINING_PATTERNS; i < NUMBER_OF_PATTERNS; ++i) {
        for (int j = 0; j < INPUT_NEURONS; ++j)  testPattern.f[j]       = letters[i].f[j];
        for (int k = 0; k < OUTPUT_NEURONS; ++k) testPattern.outputs[k] = letters[i].outputs[k];
        testPattern.symbol = letters[i].symbol;

        double* p = bp->testNetwork(testPattern);
        int pred = bp->action(p);

        int want = 0; for (int k = 0; k < OUTPUT_NEURONS; ++k) if (testPattern.outputs[k] == 1) { want = k; break; }

        // SSE accumulation (same definition as in training)
        // Accumulate SSE, same way as in training.
        for (int k = 0; k < OUTPUT_NEURONS; ++k) {
            double t = (k == want) ? 1.0 : 0.0;
            double d = t - p[k];
            sse_test += d * d;
        }

        cm[want][pred]++; // fill confusion matrix cell
        if (pred == want) ++correct; // count correct predictions
    }

    double pgc_test  = (double(correct) / double(NUMBER_OF_TEST_PATTERNS)) * 100.0; // test accuracy
    double mse_test  = sse_test / double(NUMBER_OF_TEST_PATTERNS);                   // test MSE
    ui->lcdNumber_percentageOfGoodClassification->display(pgc_test);

    // save confusion matrix
    // Write confusion matrix to CSV.
    QFile cmf("confusion_matrix.csv");
    if (cmf.open(QIODevice::WriteOnly | QIODevice::Truncate | QIODevice::Text)) {
        QTextStream out(&cmf);
        out << "GT\\Pred";
        for (int c = 0; c < 26; ++c) out << "," << QChar('A' + c);
        out << "\n";
        for (int r = 0; r < 26; ++r) {
            out << QChar('A' + r);
            for (int c = 0; c < 26; ++c) out << "," << cm[r][c];
            out << "\n";
        }
        cmf.close();
    }

    // Show test results in the text box.
    QString msg = QString("TEST SET: correctClassifications = %1 / %2\nPGC_test = %3%%\nMSE_test = %4\n"
                          "Confusion matrix saved to confusion_matrix.csv")
                      .arg(correct).arg(NUMBER_OF_TEST_PATTERNS)
                      .arg(pgc_test, 0, 'f', 2).arg(mse_test, 0, 'f', 6);
    ui->plainTextEdit_results->setPlainText(msg);
    qApp->processEvents();
}

// -----------------------------------------------------------------------------
// Save & Load weights
// Buttons to save and load network weights.
void MainWindow::on_pushButton_Save_Weights_clicked()
{
    bp->saveWeights(ui->plainTextEdit_saveWeightsAs->toPlainText());
    ui->plainTextEdit_results->setPlainText("Weights saved.");
}

void MainWindow::on_pushButton_Load_Weights_clicked()
{
    bp->loadWeights(ui->plainTextEdit_fileNameLoadWeights->toPlainText());
    ui->plainTextEdit_results->setPlainText("Weights loaded (you can continue training).");
}

// -----------------------------------------------------------------------------
// Evaluate on TRAINING SET (PGC + MSE)
// Evaluate on training set: check training accuracy and error to compare with test set.
void MainWindow::on_pushButton_testNetOnTrainingSet_clicked()
{
    if (!patternsLoadedFromFile) {
        ui->plainTextEdit_results->setPlainText("Load the dataset first.");
        return;
    }

    int correct = 0;
    double sse_train = 0.0;

    for (int i = 0; i < NUMBER_OF_TRAINING_PATTERNS; ++i) {
        for (int j = 0; j < INPUT_NEURONS; ++j)  testPattern.f[j]       = letters[i].f[j];
        for (int k = 0; k < OUTPUT_NEURONS; ++k) testPattern.outputs[k] = letters[i].outputs[k];
        testPattern.symbol = letters[i].symbol;

        double* p = bp->testNetwork(testPattern);
        int pred = bp->action(p);
        int want = 0; for (int k = 0; k < OUTPUT_NEURONS; ++k) if (testPattern.outputs[k] == 1) { want = k; break; }

        if (pred == want) ++correct;

        // Accumulate SSE on training set.
        for (int k = 0; k < OUTPUT_NEURONS; ++k) {
            double t = (k == want) ? 1.0 : 0.0;
            double d = t - p[k];
            sse_train += d * d;
        }
    }

    double pgc_train = (double(correct) / double(NUMBER_OF_TRAINING_PATTERNS)) * 100.0;
    double mse_train = sse_train / double(NUMBER_OF_TRAINING_PATTERNS);

    ui->lcdNumber_percentageOfGoodClassification->display(pgc_train);
    ui->plainTextEdit_results->setPlainText(
        QString("TRAINING SET: correctClassifications = %1 / %2\nPGC_train = %3%%\nMSE_train = %4")
            .arg(correct).arg(NUMBER_OF_TRAINING_PATTERNS)
            .arg(pgc_train, 0, 'f', 2).arg(mse_train, 0, 'f', 6)
        );
    qApp->processEvents();
}

// Qt auto-connected slot (not used; UI handled in valueChanged)
// This auto-connected slot is unused; real logic is in another callback.
void MainWindow::on_horizScrollBar_LearningRate_actionTriggered(int) {}

// -----------------------------------------------------------------------------
// Convenience buttons you added — implemented without extra UI dependencies
// Handy buttons on the UI reuse existing functions below.
void MainWindow::on_btn_train_clicked()
{
    on_pushButton_Train_Network_Max_Epochs_clicked(); // start training with one click
}

void MainWindow::on_btn_shuffleTrain_clicked()
{
    shuffleTrainingSet();
    ui->plainTextEdit_results->appendPlainText("Training set shuffled."); // show a small notice
}

void MainWindow::on_slider_lr_valueChanged(int value)
{
    double lr = value / 1000.0; // map [0..500] -> [0..0.5]
    LEARNING_RATE = lr;         // update learning rate
    ui->lcdNumber_LearningRate->display(lr); // show on LCD
}

// Save confusion matrix quickly to default file and show TEST PGC
// Quick action: save confusion matrix and show test accuracy.
void MainWindow::on_btn_saveConfusion_clicked()
{
    if (!patternsLoadedFromFile) {
        ui->plainTextEdit_results->appendPlainText("Load the dataset first.");
        return;
    }

    const QString path = "confusion_matrix.csv";

    int cm[26][26] = {{0}};
    int correct = 0;

    for (int i = NUMBER_OF_TRAINING_PATTERNS; i < NUMBER_OF_PATTERNS; ++i) {
        for (int j = 0; j < INPUT_NEURONS; ++j)  testPattern.f[j]       = letters[i].f[j];
        for (int k = 0; k < OUTPUT_NEURONS; ++k) testPattern.outputs[k] = letters[i].outputs[k];

        double* p = bp->testNetwork(testPattern);
        int pred = bp->action(p);
        int want = 0; for (int k = 0; k < OUTPUT_NEURONS; ++k) if (testPattern.outputs[k] == 1) { want = k; break; }

        cm[want][pred]++; if (pred == want) ++correct; // fill matrix and count correct
    }

    QFile f(path);
    if (f.open(QIODevice::WriteOnly | QIODevice::Text)) {
        QTextStream out(&f);
        out << ","; // first cell empty, align column headers
        for (int c = 0; c < 26; ++c) out << QChar('A' + c) << (c == 25 ? "\n" : ",");
        for (int r = 0; r < 26; ++r) {
            out << QChar('A' + r) << ",";
            for (int c = 0; c < 26; ++c) out << cm[r][c] << (c == 25 ? "\n" : ",");
        }
        f.close();

        // Use 'correct' to compute TEST PGC (removes warning and matches assignment evaluation)
        // Compute test accuracy and append a message.
        double pgc = 100.0 * double(correct) / double(NUMBER_OF_TEST_PATTERNS);
        ui->plainTextEdit_results->appendPlainText(
            QString("Confusion matrix saved: %1    (Test PGC = %2%)").arg(path).arg(pgc, 0, 'f', 2)
            );
    } else {
        ui->plainTextEdit_results->appendPlainText("Cannot write: " + path); // file write failed
    }
}

// Create/clear training log quickly (writes header)
// One-click: clear and recreate the training log with header.
void MainWindow::on_btn_clearLog_clicked()
{
    QFile f("training_log.csv");
    if (f.open(QIODevice::WriteOnly | QIODevice::Text)) {
        QTextStream out(&f);
        out << "timestamp,epoch,SSE,MSE,PGC_train,PGC_test\n";
        f.close();
        ui->plainTextEdit_results->appendPlainText("Log cleared & header written to training_log.csv.");
    } else {
        ui->plainTextEdit_results->appendPlainText("Cannot write training_log.csv");
    }
}

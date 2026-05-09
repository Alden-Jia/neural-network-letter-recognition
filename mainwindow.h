#ifndef MAINWINDOW_H
#define MAINWINDOW_H

#include <QMainWindow>
#include <QDebug>

// -----------------------
// File I/O
#include <QFile>
#include <QTextStream>
#include <QDataStream>
// -----------------------

#include "backpropagation.h"

namespace Ui {
class MainWindow;
}

/**
 * @brief Main window for the Letter Recognition demo app.
 *
 * Responsibilities:
 *  - Load the UCI letter dataset and normalize inputs.
 *  - Initialize/train/test a backprop network (see Backpropagation class).
 *  - Classify a single custom pattern.
 *  - Save/load network weights.
 *  - (New) Shuffle training data, save confusion matrix, write per-epoch logs,
 *         and adjust learning rate via a slider.
 */
class MainWindow : public QMainWindow
{
    Q_OBJECT

public:
    explicit MainWindow(QWidget *parent = 0);
    ~MainWindow();

private slots:
    // ---- Data loading / UI basics ----
    void on_pushButton_Read_File_clicked();
    void on_horizScrollBar_LearningRate_valueChanged(int value);
    void on_horizScrollBar_LearningRate_actionTriggered(int action);

    // ---- Core actions exposed on the UI ----
    void on_pushButton_Classify_Test_Pattern_clicked();
    void on_pushButton_Train_Network_Max_Epochs_clicked();
    void on_pushButton_Initialise_Network_clicked();
    void on_pushButton_Test_All_Patterns_clicked();
    void on_pushButton_Save_Weights_clicked();
    void on_pushButton_Load_Weights_clicked();
    void on_pushButton_testNetOnTrainingSet_clicked();

    // ---- New buttons/controls you added in the UI ----
    void on_btn_train_clicked();          // Start training (uses current max-epochs)
    void on_btn_shuffleTrain_clicked();   // Shuffle training set
    void on_slider_lr_valueChanged(int value); // LR slider: 0..500 -> 0..0.5
    void on_btn_saveConfusion_clicked();  // Export confusion matrix CSV
    void on_btn_clearLog_clicked();       // Clear log + write CSV header

private:
    Ui::MainWindow *ui;

    // Backprop engine (already used throughout your project)
    Backpropagation *bp;

    // -------- Helper methods (implemented in mainwindow.cpp) --------
    /**
     * @brief Append one epoch row to the training log CSV.
     * @param epoch    1-based epoch index
     * @param trainMSE training mean/sum of squared error for the epoch
     * @param trainPGC training % good classification for the epoch
     * @param testMSE  test mean/sum of squared error for the epoch
     * @param testPGC  test % good classification for the epoch
     * @param lr       learning rate used in that epoch
     */
    void appendEpochLog(int epoch,
                        double trainMSE, double trainPGC,
                        double testMSE,  double testPGC,
                        double lr);

    /**
     * @brief Ensure the log file exists and contains a CSV header.
     *        If file is missing or empty, write: epoch,trainMSE,trainPGC,testMSE,testPGC,lr
     */
    void ensureLogHeaderIfMissing();
};

#endif // MAINWINDOW_H

# Palmprint Recognition Using Multispectral LBP Histograms and PCA

## Overview
This project implements a **palmprint recognition system** using multispectral images (Blue, Green, Red, Near Infrared).  
The main steps are:  
1. Compute **MSLBP histograms** from the multispectral images.  
2. Apply **PCA** to reduce histogram dimensions.  
3. Train a **k-NN classifier** for recognition.  
4. Generate **CMC curves** to evaluate recognition performance.  

The dataset contains **100 subjects**, each with **12 palmprint images**, and 4 spectral bands per image (B, G, R, I).  

---

## Repository Structure
licenta/
│
├─ main.py # Computes MSLBP histograms for all images
├─ pca.py # Applies PCA on the histograms and saves PCA-transformed data
├─ classify.py # Trains k-NN classifier and generates CMC curves
├─ app.py # Optional: generates confusion matrices (not part of main project)
├─ PolyU-Pure/ # Dataset folder (not included in repo)
└─ README.md # Project description

The app.py file contains code to generate confusion matrices
for all spectral bands and combined data.
Note: Confusion matrices are not part of the core project, but provided for optional evaluation.

First run main.py to compute histograms, then PCA_proc.py to generate PCA-transformed .txt files and saves the PCA models .mdl. Then run classify.py to train the k-nn classifier and generate the CMC curves

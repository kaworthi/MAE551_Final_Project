# Machine Learning-Based Robotic Positioning Error Compensation

**Author:** Kellen Worthington  
**University:** Arizona State University  
**Course:** MAE 551 - Applied Machine Learning for Mechanical Engineers  
**Semester:** Fall 2026

## Project Overview

This project investigates the application of machine learning
to compensate for end-effector positioning errors in a planar,
two-degree-of-freedom robotic manipulator.

A multilayer perceptron (MLP) neural network is developed and
evaluated against a conventional geometric calibration method
using synthetically generated robot positioning data.

## Experimental Cases

- Case 1: Geometric positioning errors.
- Case 2: Geometric and non-geometric positioning errors.

## Methodology

1. Nominal and reference robot modeling
2. Synthetic dataset generation
3. Conventional geometric calibration
4. MLP development, training, and evaluation
5. End-effector positioning compensation
6. Training data sensitivity analysis

## Repository Structure

- `MATLAB/` - MATLAB scripts, datasets, and saved results.
- `Figures/` - Figures generated during experimentation.
- `Report/` - Final project report.

## Software Requirements

- MATLAB
- Deep Learning Toolbox
- Optimization Toolbox
- Statistics and Machine Learning Toolbox

## Reproducing the Results

Open the MATLAB directory as the current working folder.

Execute the scripts in the following order:

1. Training data generation
2. Geometric calibration
3. MLP development and error prediction
4. Positioning compensation
5. Training data sensitivity analysis

## Results

Refer to the final project report for quantitative results,
experimental comparisons, and discussion.

## Final Report

[Read the final project report](Report/MAE 551 Final Project Report - Kellen Worthington.pdf)

## Acknowledgments

This project was completed as part of MAE 551 at
Arizona State University during the Fall 2026 semester.

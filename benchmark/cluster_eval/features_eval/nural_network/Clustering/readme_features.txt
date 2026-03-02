## Features

- **Neural Network Framework**: Build and train models with a complete layer interface, supporting forward and backward propagation, compilation, training, and prediction.
- **Tensor Operations**: Perform multi-dimensional linear algebra computations with a dedicated Tensor class, including element-wise operations, transpose, and matrix multiplication.
- **Weight Initialization**: Initialize neural network weights and biases using configurable strategies like Xavier, He, and random uniform initialization.
- **Activation Functions**: Leverage a unified set of activation functions (ReLU, Tanh, Sigmoid, Linear, Identity) with forward and derivative computations for training.
- **Loss Functions**: Optimize models with built-in loss functions, including mean squared error for regression and cross-entropy for classification.
- **Optimizer Implementation**: Update model parameters efficiently with gradient-based optimization, featuring a concrete Gradient Descent algorithm.
- **Data Management**: Store and preprocess features, labels, and state with a unified container, supporting category mappings, normalization, and schema information.
- **CSV Dataset Loading**: Load and parse CSV datasets automatically with header detection and type-aware row conversion into structured data objects.
- **Housing Price Prediction Pipeline**: Train and deploy an end-to-end neural network for Egyptian housing price prediction, including data preprocessing and an interactive prediction interface.
- **Error Handling**: Handle training errors gracefully with custom runtime exceptions for invalid configurations and tensor dimension mismatches.
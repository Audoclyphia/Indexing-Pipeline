## Features

- **Data Loading & Parsing**: Automatically detects headers and parses raw CSV files into a structured format, preparing datasets for downstream processing.
- **End-to-End Application Orchestration**: Manages the complete prediction pipeline—from data loading and preprocessing to neural network training, evaluation, and interactive user predictions.
- **Preprocessing State Management**: Stores and manages preprocessing metadata, including category mappings and normalization values, ensuring consistent data transformations.
- **Neural Network Core**: Implements a flexible neural network lifecycle with support for compilation, training, and prediction, including forward and backward propagation.
- **Layered Architecture**: Provides a modular layer system (Input, Dense, and custom layers) that handles forward and backward propagation for building complex models.
- **Activation Functions**: Includes a variety of activation functions (Sigmoid, ReLU, Tanh, Linear) with forward and derivative computations for effective gradient-based training.
- **Optimization & Loss Functions**: Features gradient descent optimization and multiple loss functions (e.g., Mean Squared Error, Cross-Entropy) to tailor model training to specific objectives.
- **Mathematical Foundations**: Offers a Tensor class for multi-dimensional data and linear algebra operations, along with utilities for splitting datasets into training and testing subsets.
- **Data Preprocessing & Normalization**: Handles feature normalization, categorical encoding, and label transformations, with support for reversible scaling to original values.
- **Weight Initialization & Configuration**: Provides strategies like Xavier and RandomUniform for weight initialization, and a NetworkConfig class to define model architecture and training parameters.
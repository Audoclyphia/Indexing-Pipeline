## Features

- **Modular Configuration**: Centralize all neural network settings, including layer definitions, weight initialization strategies, and optimizer choices, alongside training hyperparameters like epochs, batch size, and learning rate.
- **Core Neural Network Engine**: Manage the complete model lifecycle from compilation and training to prediction and evaluation, powered by a foundational tensor class for all mathematical operations.
- **Layered Architecture**: Build models with a standardized layer interface, featuring input layers for data ingestion and fully connected dense layers with forward and backward propagation.
- **Weight Initialization**: Initialize model parameters effectively with a unified interface supporting common strategies such as Xavier, He, and uniform distribution methods.
- **Activation Functions**: Implement non-linear transformations using standard activation functions, including ReLU, Sigmoid, and Tanh, complete with forward and derivative calculations.
- **Optimization & Loss**: Train models using a gradient descent optimizer and compute error with standard loss functions like Mean Squared Error and Cross-Entropy.
- **Robust Error Handling**: Ensure model integrity with a unified error handling system that uses custom exceptions for dimension mismatches, invalid configurations, and training process failures.
- **End-to-End Use Case**: Jumpstart development with a complete example pipeline for predicting Egypt housing prices, covering everything from data ingestion and preprocessing to training and interactive inference.
- **Data Preprocessing Pipeline**: Transform raw datasets into a normalized and encoded format suitable for neural networks, while persisting state for consistent scaling and category mappings during inference.
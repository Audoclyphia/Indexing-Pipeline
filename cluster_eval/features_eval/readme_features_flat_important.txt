## Features

- **Tensor Operations**: Provides a robust `Tensor` class for multi-dimensional data storage with essential linear algebra operations including dot products, addition, subtraction, multiplication, and transposition.
- **Neural Network Core**: Defines a complete architecture with interfaces for activation functions (`ActivationFunction`), loss functions (`LossFunction`), and optimizers (`Optimizer`) to drive model training.
- **Flexible Weight Initialization**: Includes a `WeightInitializer` interface to easily configure and apply different weight initialization strategies for network layers.
- **Error Calculation**: Computes model error with dedicated loss functions that compare predicted outputs against target values, enabling effective training feedback.
- **Robust Exception Handling**: Features custom exceptions like `InvalidConfigurationException` and `DimensionMismatchException` to provide clear diagnostics for setup errors and tensor operation failures.
- **Practical Applications**: Demonstrates real-world utility with use cases such as housing price prediction, including utilities for denormalizing output data to original units.
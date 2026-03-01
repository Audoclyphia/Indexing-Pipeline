## Features

- **Neural Network Core**: Build and train models with a foundational framework that supports forward/backward propagation, loss calculation, and gradient updates via a standardized layer interface.
- **Tensor Operations**: Leverage a core `Tensor` class that implements essential linear algebra, including matrix multiplication, transposition, and element-wise arithmetic for all network computations.
- **Activation & Initialization**: Utilize a suite of activation functions (ReLU, Tanh, Linear) and weight initialization strategies (Xavier, He, Uniform) to configure and optimize your network architecture.
- **Optimization & Loss**: Train models effectively with built-in optimizers like Gradient Descent and a collection of loss functions (MSE, Cross-Entropy) for both regression and classification tasks.
- **Complete ML Pipeline**: Follow an end-to-end workflow from data ingestion and preprocessing to training, evaluation, and prediction, specifically tailored for predicting Egyptian housing prices.
- **Data Handling**: Load and parse CSV datasets with automatic schema inference, and manage preprocessed features, labels, and scaling parameters with a dedicated `Preprocessor` class.
- **Layer & Model Control**: Introspect and debug your neural network with accessor methods for retrieving layer inputs, outputs, and tensor values during runtime.
- **Robust Error Handling**: Write reliable code with a suite of custom runtime exceptions that provide clear feedback for configuration errors and tensor dimension mismatches.
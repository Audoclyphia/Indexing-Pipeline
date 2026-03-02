"""
Neural Network Library Evaluation Dataset — Egypt Housing Price Prediction Repo
================================================================================
10 queries designed to evaluate and compare three clustering algorithms against
the Java neural network library (repo_id: AbanobEssam19/test, path prefix:
Soft-Computing/src/main/java/fcai/sclibrary/).

Clusters regenerated with Louvain (18 clusters, more granular than HDBSCAN).

Coverage map (question → primary cluster(s)):
  Q1  → Cluster_17 (weight initialization strategies)
  Q2  → Cluster_9 + Cluster_7  (all activation functions)
  Q3  → Cluster_6  (loss functions)
  Q4  → Cluster_1 + Cluster_11 (layer data-accessor interface + DenseLayer impl)
  Q5  → Cluster_16 + Cluster_17 + Cluster_1 + Cluster_11 (NeuralNetwork lifecycle)
  Q6  → Cluster_5 + Cluster_11 + Cluster_1 (optimizer + layer backward pass)
  Q7  → Cluster_13 (Tensor linear algebra)
  Q8  → Cluster_10 + Cluster_13 + Cluster_16 (all three custom exceptions)
  Q9  → Cluster_2 + Cluster_0 + Cluster_8 + Cluster_14 (CSV + raw data structures)
  Q10 → Cluster_3 + Cluster_12 + Cluster_4 + Cluster_15 + Cluster_13 (end-to-end)
"""

# Shared path prefix to keep ground_truth_uris readable
_B = "repo://AbanobEssam19/test/Soft-Computing/src/main/java/fcai/sclibrary"

data_samples = [

    # ── Q1 ───────────────────────────────────────────────────────────────────
    {
        "question": (
            "What weight initialization strategies are available in the neural "
            "network library and how do Xavier and RandomUniform implement them?"
        ),
        "ground_truth_uris": [
            # WeightInitializer — abstract interface
            f"{_B}/nn/initialization/WeightInitializer.java#FILE:WeightInitializer.java",
            f"{_B}/nn/initialization/WeightInitializer.java#INTERFACE:WeightInitializer",
            f"{_B}/nn/initialization/WeightInitializer.java#FUNCTION:WeightInitializer.initialize",
            # Xavier — He / fan-in+out init
            f"{_B}/nn/initialization/Xavier.java#FILE:Xavier.java",
            f"{_B}/nn/initialization/Xavier.java#CLASS:Xavier",
            f"{_B}/nn/initialization/Xavier.java#FUNCTION:Xavier.initialize",
            # RandomUniform — configurable uniform range
            f"{_B}/nn/initialization/RandomUniform.java#FILE:RandomUniform.java",
            f"{_B}/nn/initialization/RandomUniform.java#CLASS:RandomUniform",
            f"{_B}/nn/initialization/RandomUniform.java#FUNCTION:RandomUniform.initialize",
            # NetworkConfig lives in same cluster (Cluster_17)
            f"{_B}/nn/config/NetworkConfig.java#FILE:NetworkConfig.java",
            f"{_B}/nn/config/NetworkConfig.java#CLASS:NetworkConfig",
            # NeuralNetwork.compile calls the initializer (Cluster_16)
            f"{_B}/nn/core/NeuralNetwork.java#FUNCTION:NeuralNetwork.compile",
            # Cluster nodes
            "repo://AbanobEssam19/test#CLUSTER:17",
            "repo://AbanobEssam19/test#CLUSTER:16",
        ],
        "grading_notes": (
            "WeightInitializer defines the initialize(int fanIn, int fanOut) interface. "
            "Xavier.initialize() applies the sqrt(6/(fanIn+fanOut)) scaled uniform range "
            "(He variant). RandomUniform.initialize() samples from a configurable [lo, hi) "
            "range with optional seed. NetworkConfig holds the architecture descriptor. "
            "Both initializers are passed to NeuralNetwork.compile() which calls each "
            "Layer.build() to dimension and fill weight matrices."
        ),
    },

    # ── Q2 ───────────────────────────────────────────────────────────────────
    {
        "question": (
            "What activation functions are implemented in the library and how do "
            "they compute the forward pass and derivative for backpropagation?"
        ),
        "ground_truth_uris": [
            # ActivationFunction interface
            f"{_B}/nn/activations/ActivationFunction.java#FILE:ActivationFunction.java",
            f"{_B}/nn/activations/ActivationFunction.java#INTERFACE:ActivationFunction",
            f"{_B}/nn/activations/ActivationFunction.java#FUNCTION:ActivationFunction.forward",
            f"{_B}/nn/activations/ActivationFunction.java#FUNCTION:ActivationFunction.derivative",
            # ReLU
            f"{_B}/nn/activations/ReLU.java#FILE:ReLU.java",
            f"{_B}/nn/activations/ReLU.java#CLASS:ReLU",
            f"{_B}/nn/activations/ReLU.java#FUNCTION:ReLU.forward",
            f"{_B}/nn/activations/ReLU.java#FUNCTION:ReLU.derivative",
            # Sigmoid
            f"{_B}/nn/activations/Sigmoid.java#FILE:Sigmoid.java",
            f"{_B}/nn/activations/Sigmoid.java#CLASS:Sigmoid",
            f"{_B}/nn/activations/Sigmoid.java#FUNCTION:Sigmoid.forward",
            f"{_B}/nn/activations/Sigmoid.java#FUNCTION:Sigmoid.derivative",
            # Tanh
            f"{_B}/nn/activations/Tanh.java#FILE:Tanh.java",
            f"{_B}/nn/activations/Tanh.java#CLASS:Tanh",
            f"{_B}/nn/activations/Tanh.java#FUNCTION:Tanh.forward",
            f"{_B}/nn/activations/Tanh.java#FUNCTION:Tanh.derivative",
            # Linear (identity)
            f"{_B}/nn/activations/Linear.java#FILE:Linear.java",
            f"{_B}/nn/activations/Linear.java#CLASS:Linear",
            f"{_B}/nn/activations/Linear.java#FUNCTION:Linear.forward",
            f"{_B}/nn/activations/Linear.java#FUNCTION:Linear.derivative",
            # Cluster nodes
            "repo://AbanobEssam19/test#CLUSTER:9",
            "repo://AbanobEssam19/test#CLUSTER:7",
        ],
        "grading_notes": (
            "All four implementations (ReLU, Sigmoid, Tanh, Linear) implement the "
            "ActivationFunction interface with forward(Tensor) and derivative(Tensor). "
            "After Louvain clustering, Sigmoid was placed in its own Cluster_7 while "
            "the interface and the other three implementations share Cluster_9. "
            "ReLU: max(0,x); Sigmoid: 1/(1+e^-x); Tanh: (e^x−e^-x)/(e^x+e^-x); "
            "Linear: identity. Derivatives are used during DenseLayer.backward()."
        ),
    },

    # ── Q3 ───────────────────────────────────────────────────────────────────
    {
        "question": (
            "How does the library compute training loss using mean squared error "
            "and cross-entropy, and what is their shared interface?"
        ),
        "ground_truth_uris": [
            # LossFunction — interface
            f"{_B}/nn/loss/LossFunction.java#FILE:LossFunction.java",
            f"{_B}/nn/loss/LossFunction.java#INTERFACE:LossFunction",
            f"{_B}/nn/loss/LossFunction.java#FUNCTION:LossFunction.computeError",
            # MeanSquaredError
            f"{_B}/nn/loss/MeanSquaredError.java#FILE:MeanSquaredError.java",
            f"{_B}/nn/loss/MeanSquaredError.java#CLASS:MeanSquaredError",
            f"{_B}/nn/loss/MeanSquaredError.java#FUNCTION:MeanSquaredError.computeError",
            # CrossEntropy
            f"{_B}/nn/loss/CrossEntropy.java#FILE:CrossEntropy.java",
            f"{_B}/nn/loss/CrossEntropy.java#CLASS:CrossEntropy",
            f"{_B}/nn/loss/CrossEntropy.java#FUNCTION:CrossEntropy.computeError",
            # NeuralNetwork uses loss in evaluateMSE (Cluster_16)
            f"{_B}/nn/core/NeuralNetwork.java#FUNCTION:NeuralNetwork.evaluateMSE",
            # Cluster nodes
            "repo://AbanobEssam19/test#CLUSTER:6",
            "repo://AbanobEssam19/test#CLUSTER:16",
        ],
        "grading_notes": (
            "LossFunction defines computeError(Tensor predictions, Tensor targets) "
            "returning a scalar double. MeanSquaredError averages squared element "
            "differences — used for regression (housing prices). CrossEntropy applies "
            "−Σ y·log(ŷ) for classification. NeuralNetwork.evaluateMSE() (Cluster_16) "
            "calls the configured loss function over a validation set."
        ),
    },

    # ── Q4 ───────────────────────────────────────────────────────────────────
    {
        "question": (
            "How does the Layer interface expose input data, output data, and "
            "output size so that the network can inspect layer state during "
            "forward propagation?"
        ),
        "ground_truth_uris": [
            # Layer interface — accessor methods
            f"{_B}/nn/layers/Layer.java#FILE:Layer.java",
            f"{_B}/nn/layers/Layer.java#INTERFACE:Layer",
            f"{_B}/nn/layers/Layer.java#FUNCTION:Layer.getInputData",
            f"{_B}/nn/layers/Layer.java#FUNCTION:Layer.getOutputData",
            f"{_B}/nn/layers/Layer.java#FUNCTION:Layer.getOutputSize",
            # DenseLayer — concrete getter implementations
            f"{_B}/nn/layers/DenseLayer.java#FILE:DenseLayer.java",
            f"{_B}/nn/layers/DenseLayer.java#CLASS:DenseLayer",
            f"{_B}/nn/layers/DenseLayer.java#FUNCTION:DenseLayer.getInputData",
            f"{_B}/nn/layers/DenseLayer.java#FUNCTION:DenseLayer.getOutputData",
            f"{_B}/nn/layers/DenseLayer.java#FUNCTION:DenseLayer.getOutputSize",
            # InputLayer — passthrough implementation
            f"{_B}/nn/layers/InputLayer.java#FILE:InputLayer.java",
            f"{_B}/nn/layers/InputLayer.java#CLASS:InputLayer",
            f"{_B}/nn/layers/InputLayer.java#FUNCTION:InputLayer.getInputData",
            f"{_B}/nn/layers/InputLayer.java#FUNCTION:InputLayer.getOutputData",
            f"{_B}/nn/layers/InputLayer.java#FUNCTION:InputLayer.getOutputSize",
            # Cluster nodes
            "repo://AbanobEssam19/test#CLUSTER:1",
            "repo://AbanobEssam19/test#CLUSTER:11",
        ],
        "grading_notes": (
            "The Layer interface (Cluster_1) declares getInputData(), getOutputData(), "
            "and getOutputSize() so any consumer can inspect cached tensors after each "
            "forward call without knowing the concrete layer type. InputLayer (also "
            "Cluster_1) passes the raw input tensor through unchanged. DenseLayer "
            "(Cluster_11 — its own cluster after Louvain) stores input/output tensors "
            "during forward() for later use in backward()."
        ),
    },

    # ── Q5 ───────────────────────────────────────────────────────────────────
    {
        "question": (
            "How does the NeuralNetwork compile its layer topology and run the "
            "training loop, including forward propagation and loss evaluation?"
        ),
        "ground_truth_uris": [
            # NeuralNetwork — core class
            f"{_B}/nn/core/NeuralNetwork.java#FILE:NeuralNetwork.java",
            f"{_B}/nn/core/NeuralNetwork.java#CLASS:NeuralNetwork",
            f"{_B}/nn/core/NeuralNetwork.java#FUNCTION:NeuralNetwork.compile",
            f"{_B}/nn/core/NeuralNetwork.java#FUNCTION:NeuralNetwork.train",
            f"{_B}/nn/core/NeuralNetwork.java#FUNCTION:NeuralNetwork.predict",
            f"{_B}/nn/core/NeuralNetwork.java#FUNCTION:NeuralNetwork.evaluateMSE",
            # TrainingConfig — hyperparameters passed to train()
            f"{_B}/nn/config/TrainingConfig.java#FILE:TrainingConfig.java",
            f"{_B}/nn/config/TrainingConfig.java#CLASS:TrainingConfig",
            # NetworkConfig — topology descriptor
            f"{_B}/nn/config/NetworkConfig.java#FILE:NetworkConfig.java",
            f"{_B}/nn/config/NetworkConfig.java#CLASS:NetworkConfig",
            # Layer build — called during compile()
            f"{_B}/nn/layers/Layer.java#FUNCTION:Layer.build",
            f"{_B}/nn/layers/DenseLayer.java#FUNCTION:DenseLayer.build",
            f"{_B}/nn/layers/InputLayer.java#FUNCTION:InputLayer.build",
            f"{_B}/nn/layers/DenseLayer.java#FUNCTION:DenseLayer.forward",
            f"{_B}/nn/layers/InputLayer.java#FUNCTION:InputLayer.forward",
            # InvalidConfigurationException is in Cluster_16
            f"{_B}/nn/exceptions/InvalidConfigurationException.java#CLASS:InvalidConfigurationException",
            # Cluster nodes
            "repo://AbanobEssam19/test#CLUSTER:16",
            "repo://AbanobEssam19/test#CLUSTER:17",
            "repo://AbanobEssam19/test#CLUSTER:1",
            "repo://AbanobEssam19/test#CLUSTER:11",
        ],
        "grading_notes": (
            "NeuralNetwork.compile(NetworkConfig, TrainingConfig, WeightInitializer, "
            "LossFunction) chains layers by calling Layer.build(prevOutputSize) to "
            "dimension weights (Cluster_1 for InputLayer, Cluster_11 for DenseLayer), "
            "raising InvalidConfigurationException on bad config (Cluster_16). "
            "train() runs epochs: predict() chains forward() calls, the loss function "
            "computes error, backward() accumulates gradients, updateParameters() applies "
            "the optimizer. evaluateMSE() measures loss on held-out data."
        ),
    },

    # ── Q6 ───────────────────────────────────────────────────────────────────
    {
        "question": (
            "How does the gradient descent optimizer update weights and biases "
            "in each layer during backpropagation?"
        ),
        "ground_truth_uris": [
            # Optimizer interface
            f"{_B}/nn/optimizers/Optimizer.java#FILE:Optimizer.java",
            f"{_B}/nn/optimizers/Optimizer.java#INTERFACE:Optimizer",
            f"{_B}/nn/optimizers/Optimizer.java#FUNCTION:Optimizer.update",
            # GradientDescent — concrete implementation
            f"{_B}/nn/optimizers/GradientDescent.java#FILE:GradientDescent.java",
            f"{_B}/nn/optimizers/GradientDescent.java#CLASS:GradientDescent",
            f"{_B}/nn/optimizers/GradientDescent.java#FUNCTION:GradientDescent.update",
            # Layer methods that call the optimizer
            f"{_B}/nn/layers/Layer.java#FUNCTION:Layer.backward",
            f"{_B}/nn/layers/Layer.java#FUNCTION:Layer.updateParameters",
            f"{_B}/nn/layers/DenseLayer.java#FUNCTION:DenseLayer.backward",
            f"{_B}/nn/layers/DenseLayer.java#FUNCTION:DenseLayer.updateParameters",
            f"{_B}/nn/layers/InputLayer.java#FUNCTION:InputLayer.backward",
            f"{_B}/nn/layers/InputLayer.java#FUNCTION:InputLayer.updateParameters",
            # Cluster nodes
            "repo://AbanobEssam19/test#CLUSTER:5",
            "repo://AbanobEssam19/test#CLUSTER:11",
            "repo://AbanobEssam19/test#CLUSTER:1",
        ],
        "grading_notes": (
            "Optimizer.update(Tensor weights, Tensor gradients, float lr) is the interface "
            "contract (Cluster_5). GradientDescent.update() subtracts lr * gradient "
            "element-wise. DenseLayer.backward() (Cluster_11) computes dL/dW, dL/db, dL/dX "
            "via chain rule using Tensor ops, then updateParameters() delegates to the "
            "optimizer. InputLayer.backward() (Cluster_1) propagates the gradient upstream "
            "but has no learnable parameters."
        ),
    },

    # ── Q7 ───────────────────────────────────────────────────────────────────
    {
        "question": (
            "What linear algebra operations does the Tensor class provide and "
            "how are they used in neural network computations like matrix "
            "multiplication and element-wise arithmetic?"
        ),
        "ground_truth_uris": [
            # Tensor — all operations
            f"{_B}/nn/core/Tensor.java#FILE:Tensor.java",
            f"{_B}/nn/core/Tensor.java#CLASS:Tensor",
            f"{_B}/nn/core/Tensor.java#FUNCTION:Tensor.dot",
            f"{_B}/nn/core/Tensor.java#FUNCTION:Tensor.add",
            f"{_B}/nn/core/Tensor.java#FUNCTION:Tensor.subtract",
            f"{_B}/nn/core/Tensor.java#FUNCTION:Tensor.multiply",
            f"{_B}/nn/core/Tensor.java#FUNCTION:Tensor.transpose",
            f"{_B}/nn/core/Tensor.java#FUNCTION:Tensor.get",
            # DimensionMismatchException is co-clustered with Tensor in Cluster_13
            f"{_B}/nn/exceptions/DimensionMismatchException.java#FILE:DimensionMismatchException.java",
            f"{_B}/nn/exceptions/DimensionMismatchException.java#CLASS:DimensionMismatchException",
            # Cluster node
            "repo://AbanobEssam19/test#CLUSTER:13",
        ],
        "grading_notes": (
            "Tensor wraps a 2-D double[][] array. dot() performs matrix multiplication "
            "(X·W) used in DenseLayer.forward(). add() and subtract() are element-wise, "
            "used for bias addition and gradient accumulation. multiply() (Hadamard product) "
            "applies activation derivatives during backprop. transpose() flips rows/cols for "
            "∂L/∂W = Xᵀ·δ. DimensionMismatchException (co-located in Cluster_13) is thrown "
            "when shape constraints are violated."
        ),
    },

    # ── Q8 ───────────────────────────────────────────────────────────────────
    {
        "question": (
            "What custom exceptions does the neural network library define and "
            "when are they raised during training or configuration?"
        ),
        "ground_truth_uris": [
            # DimensionMismatchException
            f"{_B}/nn/exceptions/DimensionMismatchException.java#FILE:DimensionMismatchException.java",
            f"{_B}/nn/exceptions/DimensionMismatchException.java#CLASS:DimensionMismatchException",
            f"{_B}/nn/exceptions/DimensionMismatchException.java#FUNCTION:DimensionMismatchException.DimensionMismatchException",
            # InvalidConfigurationException
            f"{_B}/nn/exceptions/InvalidConfigurationException.java#FILE:InvalidConfigurationException.java",
            f"{_B}/nn/exceptions/InvalidConfigurationException.java#CLASS:InvalidConfigurationException",
            f"{_B}/nn/exceptions/InvalidConfigurationException.java#FUNCTION:InvalidConfigurationException.InvalidConfigurationException",
            # TrainingException
            f"{_B}/nn/exceptions/TrainingException.java#FILE:TrainingException.java",
            f"{_B}/nn/exceptions/TrainingException.java#CLASS:TrainingException",
            f"{_B}/nn/exceptions/TrainingException.java#FUNCTION:TrainingException.TrainingException",
            # Where they are thrown
            f"{_B}/nn/core/NeuralNetwork.java#FUNCTION:NeuralNetwork.compile",
            f"{_B}/nn/core/NeuralNetwork.java#FUNCTION:NeuralNetwork.train",
            f"{_B}/nn/core/Tensor.java#FUNCTION:Tensor.dot",
            # Cluster nodes (three different clusters after Louvain split)
            "repo://AbanobEssam19/test#CLUSTER:10",
            "repo://AbanobEssam19/test#CLUSTER:13",
            "repo://AbanobEssam19/test#CLUSTER:16",
        ],
        "grading_notes": (
            "Louvain placed the three exceptions in three separate clusters: "
            "TrainingException (Cluster_10, standalone) wraps failures inside train(). "
            "DimensionMismatchException (Cluster_13, co-located with Tensor) is thrown "
            "by Tensor.dot()/add() on shape mismatches. InvalidConfigurationException "
            "(Cluster_16, co-located with NeuralNetwork) is raised in compile() for "
            "invalid NetworkConfig or TrainingConfig."
        ),
    },

    # ── Q9 ───────────────────────────────────────────────────────────────────
    {
        "question": (
            "How does the dataset loading pipeline read a CSV file and represent "
            "raw tabular data including column types, rows, and the full dataset?"
        ),
        "ground_truth_uris": [
            # DataLoader — CSV parsing engine
            f"{_B}/usecases/EgyptHousingPricesPrediction/Dataset/DataLoader.java#FILE:DataLoader.java",
            f"{_B}/usecases/EgyptHousingPricesPrediction/Dataset/DataLoader.java#CLASS:DataLoader",
            f"{_B}/usecases/EgyptHousingPricesPrediction/Dataset/DataLoader.java#FUNCTION:DataLoader.load",
            f"{_B}/usecases/EgyptHousingPricesPrediction/Dataset/DataLoader.java#FUNCTION:DataLoader.parseRow",
            f"{_B}/usecases/EgyptHousingPricesPrediction/Dataset/DataLoader.java#FUNCTION:DataLoader.isHeaderRow",
            # ColumnType — data type enum
            f"{_B}/usecases/EgyptHousingPricesPrediction/Dataset/ColumnType.java#FILE:ColumnType.java",
            f"{_B}/usecases/EgyptHousingPricesPrediction/Dataset/ColumnType.java#CLASS:ColumnType",
            # DataRow — single parsed record
            f"{_B}/usecases/EgyptHousingPricesPrediction/Dataset/DataRow.java#FILE:DataRow.java",
            f"{_B}/usecases/EgyptHousingPricesPrediction/Dataset/DataRow.java#CLASS:DataRow",
            f"{_B}/usecases/EgyptHousingPricesPrediction/Dataset/DataRow.java#FUNCTION:DataRow.get",
            # RawDataset — collection of rows
            f"{_B}/usecases/EgyptHousingPricesPrediction/Dataset/RawDataset.java#FILE:RawDataset.java",
            f"{_B}/usecases/EgyptHousingPricesPrediction/Dataset/RawDataset.java#CLASS:RawDataset",
            # Cluster nodes (four separate clusters after Louvain)
            "repo://AbanobEssam19/test#CLUSTER:2",
            "repo://AbanobEssam19/test#CLUSTER:0",
            "repo://AbanobEssam19/test#CLUSTER:8",
            "repo://AbanobEssam19/test#CLUSTER:14",
        ],
        "grading_notes": (
            "Louvain split the raw-data layer into four clusters: DataLoader (Cluster_2) "
            "opens the CSV, calls isHeaderRow() to auto-detect the header, then parseRow() "
            "to build typed DataRow objects (Cluster_0). ColumnType enum (Cluster_14, its own "
            "cluster) drives type coercion. All rows are collected into RawDataset (Cluster_8, "
            "its own cluster) which exposes the row list and schema for downstream Preprocessor."
        ),
    },

    # ── Q10 ──────────────────────────────────────────────────────────────────
    {
        "question": (
            "How does the end-to-end Egypt housing price prediction application "
            "preprocess raw data, train the network, and interactively predict "
            "prices given user input?"
        ),
        "ground_truth_uris": [
            # Main — application entry point and interactive menu
            f"{_B}/usecases/EgyptHousingPricesPrediction/Main.java#FILE:Main.java",
            f"{_B}/usecases/EgyptHousingPricesPrediction/Main.java#CLASS:Main",
            f"{_B}/usecases/EgyptHousingPricesPrediction/Main.java#FUNCTION:Main.main",
            f"{_B}/usecases/EgyptHousingPricesPrediction/Main.java#FUNCTION:Main.runPredictionMenu",
            f"{_B}/usecases/EgyptHousingPricesPrediction/Main.java#FUNCTION:Main.buildFeatureVector",
            f"{_B}/usecases/EgyptHousingPricesPrediction/Main.java#FUNCTION:Main.denormalizePrice",
            f"{_B}/usecases/EgyptHousingPricesPrediction/Main.java#FUNCTION:Main.formatEGP",
            f"{_B}/usecases/EgyptHousingPricesPrediction/Main.java#FUNCTION:Main.mseDenormalized",
            f"{_B}/usecases/EgyptHousingPricesPrediction/Main.java#FUNCTION:Main.maeDenormalized",
            f"{_B}/usecases/EgyptHousingPricesPrediction/Main.java#FUNCTION:Main.normalizeNumeric",
            f"{_B}/usecases/EgyptHousingPricesPrediction/Main.java#FUNCTION:Main.readCategory",
            f"{_B}/usecases/EgyptHousingPricesPrediction/Main.java#FUNCTION:Main.readDouble",
            f"{_B}/usecases/EgyptHousingPricesPrediction/Main.java#FUNCTION:Main.readInt",
            # Preprocessor — fit/transform pipeline
            f"{_B}/usecases/EgyptHousingPricesPrediction/Preprocessing/Preprocessor.java#FILE:Preprocessor.java",
            f"{_B}/usecases/EgyptHousingPricesPrediction/Preprocessing/Preprocessor.java#CLASS:Preprocessor",
            f"{_B}/usecases/EgyptHousingPricesPrediction/Preprocessing/Preprocessor.java#FUNCTION:Preprocessor.fit",
            f"{_B}/usecases/EgyptHousingPricesPrediction/Preprocessing/Preprocessor.java#FUNCTION:Preprocessor.transform",
            f"{_B}/usecases/EgyptHousingPricesPrediction/Preprocessing/Preprocessor.java#FUNCTION:Preprocessor.deNormalization",
            # PreprocessingState — stored fit parameters
            f"{_B}/usecases/EgyptHousingPricesPrediction/Preprocessing/PreprocessingState.java#CLASS:PreprocessingState",
            f"{_B}/usecases/EgyptHousingPricesPrediction/Preprocessing/PreprocessingState.java#FUNCTION:PreprocessingState.getCategoryMaps",
            f"{_B}/usecases/EgyptHousingPricesPrediction/Preprocessing/PreprocessingState.java#FUNCTION:PreprocessingState.getMinValues",
            f"{_B}/usecases/EgyptHousingPricesPrediction/Preprocessing/PreprocessingState.java#FUNCTION:PreprocessingState.getMaxValues",
            # ProcessedDataset — features + labels tensors
            f"{_B}/usecases/EgyptHousingPricesPrediction/Preprocessing/ProcessedDataset.java#CLASS:ProcessedDataset",
            f"{_B}/usecases/EgyptHousingPricesPrediction/Preprocessing/ProcessedDataset.java#FUNCTION:ProcessedDataset.getFeatures",
            f"{_B}/usecases/EgyptHousingPricesPrediction/Preprocessing/ProcessedDataset.java#FUNCTION:ProcessedDataset.getLabels",
            f"{_B}/usecases/EgyptHousingPricesPrediction/Preprocessing/ProcessedDataset.java#FUNCTION:ProcessedDataset.getState",
            # Train-test split
            f"{_B}/usecases/EgyptHousingPricesPrediction/Preprocessing/Split.java#CLASS:Split",
            f"{_B}/usecases/EgyptHousingPricesPrediction/Preprocessing/Split.java#FUNCTION:Split.trainTestSplit",
            # Cluster nodes
            "repo://AbanobEssam19/test#CLUSTER:3",
            "repo://AbanobEssam19/test#CLUSTER:12",
            "repo://AbanobEssam19/test#CLUSTER:4",
            "repo://AbanobEssam19/test#CLUSTER:15",
            "repo://AbanobEssam19/test#CLUSTER:13",
        ],
        "grading_notes": (
            "main() loads the CSV via DataLoader, calls Preprocessor.fit() (Cluster_12) to "
            "compute min/max and category mappings stored in PreprocessingState (Cluster_4), "
            "then transform() produces a ProcessedDataset (Cluster_15, features Tensor + label "
            "Tensor). Split.trainTestSplit() (Cluster_13, co-located with Tensor) divides the "
            "data. The NeuralNetwork is compiled and trained, with mseDenormalized/"
            "maeDenormalized reporting metrics in original EGP scale. runPredictionMenu() "
            "(Cluster_3) prompts for house attributes, buildFeatureVector() constructs a "
            "normalised input, predict() runs it through the network, then denormalizePrice() "
            "+ formatEGP() renders the result in Egyptian pounds."
        ),
    },
]

import sys
from pathlib import Path

# Add project root to Python path (go up 3 levels: datasets -> evals -> rag_eval -> Indexing-pipeline)
project_root = Path(__file__).resolve().parent.parent.parent.parent
sys.path.insert(0, str(project_root))

from mcp_test.tools.kg_tools import KG_tools

data_samples = [
    {
        "question": "What is the project use case?",
        "ground_truth_uris": [
            "repo://AbanobEssam19/test/Soft-Computing/src/main/java/fcai/sclibrary/usecases/EgyptHousingPricesPrediction/Main.java#FILE:Main.java",
            "repo://AbanobEssam19/test/Soft-Computing/src/main/java/fcai/sclibrary/usecases/EgyptHousingPricesPrediction/Main.java#CLASS:Main",
            "repo://AbanobEssam19/test/Soft-Computing/src/main/java/fcai/sclibrary/usecases/EgyptHousingPricesPrediction#MODULE:EgyptHousingPricesPrediction"
        ],
        "ground_truth_summaries": [
            "Main application for Egypt housing price prediction using neural networks",
            "Main application class for Egypt housing price prediction with training, evaluation, and interactive prediction menu"
        ],
        "grading_notes": "The project use case is Egypt housing price prediction using neural networks"
    },
    {
        "question": "What activation functions are available in the neural network library?",
        "ground_truth_uris": [
            "repo://AbanobEssam19/test/Soft-Computing/src/main/java/fcai/sclibrary/nn/activations/Sigmoid.java#CLASS:Sigmoid",
            "repo://AbanobEssam19/test/Soft-Computing/src/main/java/fcai/sclibrary/nn/activations/ReLU.java#CLASS:ReLU",
            "repo://AbanobEssam19/test/Soft-Computing/src/main/java/fcai/sclibrary/nn/activations/Tanh.java#CLASS:Tanh",
            "repo://AbanobEssam19/test/Soft-Computing/src/main/java/fcai/sclibrary/nn/activations/Linear.java#CLASS:Linear",
            "repo://AbanobEssam19/test/Soft-Computing/src/main/java/fcai/sclibrary/nn/activations/ActivationFunction.java#INTERFACE:ActivationFunction"
        ],
        "ground_truth_summaries": [
            "Implements sigmoid activation function for binary classification",
            "Implements Rectified Linear Unit (ReLU) activation function",
            "Implements hyperbolic tangent (tanh) activation function",
            "Implements linear activation function (identity function)",
            "Defines the contract for activation functions used in neural networks"
        ],
        "grading_notes": "Available activation functions include Sigmoid, ReLU, Tanh, and Linear, all implementing the ActivationFunction interface"
    },
    {
        "question": "How does the data preprocessing work for housing price prediction?",
        "ground_truth_uris": [
            "repo://AbanobEssam19/test/Soft-Computing/src/main/java/fcai/sclibrary/usecases/EgyptHousingPricesPrediction/Preprocessing/Preprocessor.java#CLASS:Preprocessor",
            "repo://AbanobEssam19/test/Soft-Computing/src/main/java/fcai/sclibrary/usecases/EgyptHousingPricesPrediction/Preprocessing/Preprocessor.java#FUNCTION:Preprocessor.fit",
            "repo://AbanobEssam19/test/Soft-Computing/src/main/java/fcai/sclibrary/usecases/EgyptHousingPricesPrediction/Preprocessing/Preprocessor.java#FUNCTION:Preprocessor.transform",
            "repo://AbanobEssam19/test/Soft-Computing/src/main/java/fcai/sclibrary/usecases/EgyptHousingPricesPrediction/Preprocessing/PreprocessingState.java#CLASS:PreprocessingState"
        ],
        "ground_truth_summaries": [
            "Preprocess raw housing data by normalizing numeric features, encoding categorical variables, and applying log transformation to price labels",
            "Preprocesses and normalizes raw housing dataset for neural network training",
            "Transform raw housing dataset by normalizing numeric features and encoding categorical variables for machine learning",
            "Store preprocessing state including category mappings and normalization values"
        ],
        "grading_notes": "Preprocessing includes normalization of numeric features, encoding categorical variables, and log transformation of price labels, with state stored for later use"
    },
    {
        "question": "What loss functions are implemented in the library?",
        "ground_truth_uris": [
            "repo://AbanobEssam19/test/Soft-Computing/src/main/java/fcai/sclibrary/nn/loss/LossFunction.java#INTERFACE:LossFunction",
            "repo://AbanobEssam19/test/Soft-Computing/src/main/java/fcai/sclibrary/nn/loss/MeanSquaredError.java#CLASS:MeanSquaredError",
            "repo://AbanobEssam19/test/Soft-Computing/src/main/java/fcai/sclibrary/nn/loss/CrossEntropy.java#CLASS:CrossEntropy"
        ],
        "ground_truth_summaries": [
            "Defines an interface for loss functions to compute prediction error",
            "Implements mean squared error loss function for regression tasks",
            "Implements cross-entropy loss function for neural network training"
        ],
        "grading_notes": "The library implements Mean Squared Error for regression and Cross Entropy for classification tasks"
    },
    {
        "question": "How is the neural network trained?",
        "ground_truth_uris": [
            "repo://AbanobEssam19/test/Soft-Computing/src/main/java/fcai/sclibrary/nn/core/NeuralNetwork.java#FUNCTION:NeuralNetwork.train",
            "repo://AbanobEssam19/test/Soft-Computing/src/main/java/fcai/sclibrary/nn/core/NeuralNetwork.java#CLASS:NeuralNetwork",
            "repo://AbanobEssam19/test/Soft-Computing/src/main/java/fcai/sclibrary/nn/config/TrainingConfig.java#CLASS:TrainingConfig"
        ],
        "ground_truth_summaries": [
            "Train neural network using forward propagation, loss calculation, and backpropagation with gradient descent",
            "Core neural network class handling training, prediction, and evaluation",
            "Configures training parameters like epochs, batch size, and learning rate"
        ],
        "grading_notes": "Training uses forward propagation, loss calculation, and backpropagation with gradient descent, configured by TrainingConfig parameters"
    },
    {
        "question": "What weight initialization strategies are available?",
        "ground_truth_uris": [
            "repo://AbanobEssam19/test/Soft-Computing/src/main/java/fcai/sclibrary/nn/initialization/WeightInitializer.java#INTERFACE:WeightInitializer",
            "repo://AbanobEssam19/test/Soft-Computing/src/main/java/fcai/sclibrary/nn/initialization/Xavier.java#CLASS:Xavier",
            "repo://AbanobEssam19/test/Soft-Computing/src/main/java/fcai/sclibrary/nn/initialization/RandomUniform.java#CLASS:RandomUniform"
        ],
        "ground_truth_summaries": [
            "Defines an interface for weight initialization strategies in neural networks",
            "Implements Xavier/He weight initialization for neural network layers",
            "Initializes neural network weights using uniform random distribution"
        ],
        "grading_notes": "Weight initialization strategies include Xavier/He initialization and Random Uniform distribution"
    },
    {
        "question": "How does the dataset loading work?",
        "ground_truth_uris": [
            "repo://AbanobEssam19/test/Soft-Computing/src/main/java/fcai/sclibrary/usecases/EgyptHousingPricesPrediction/Dataset/DataLoader.java#CLASS:DataLoader",
            "repo://AbanobEssam19/test/Soft-Computing/src/main/java/fcai/sclibrary/usecases/EgyptHousingPricesPrediction/Dataset/DataLoader.java#FUNCTION:DataLoader.load",
            "repo://AbanobEssam19/test/Soft-Computing/src/main/java/fcai/sclibrary/usecases/EgyptHousingPricesPrediction/Dataset/RawDataset.java#CLASS:RawDataset"
        ],
        "ground_truth_summaries": [
            "Load and parse housing dataset from CSV file with automatic header detection and schema validation",
            "Loads and parses dataset from file for housing price prediction",
            "Data structure for storing raw dataset with headers, schema, and rows"
        ],
        "grading_notes": "DataLoader loads and parses CSV files with automatic header detection and data type conversion into RawDataset structure"
    },
    {
        "question": "What types of layers are supported in the neural network?",
        "ground_truth_uris": [
            "repo://AbanobEssam19/test/Soft-Computing/src/main/java/fcai/sclibrary/nn/layers/Layer.java#INTERFACE:Layer",
            "repo://AbanobEssam19/test/Soft-Computing/src/main/java/fcai/sclibrary/nn/layers/DenseLayer.java#CLASS:DenseLayer",
            "repo://AbanobEssam19/test/Soft-Computing/src/main/java/fcai/sclibrary/nn/layers/InputLayer.java#CLASS:InputLayer"
        ],
        "ground_truth_summaries": [
            "Defines the core layer interface for neural network operations",
            "Fully connected neural network layer with weights, biases, activation functions, and backpropagation capabilities",
            "Neural network input layer that passes data through without transformation"
        ],
        "grading_notes": "The library supports Dense (fully connected) layers and Input layers, both implementing the Layer interface"
    },
    {
        "question": "How are tensor operations performed?",
        "ground_truth_uris": [
            "repo://AbanobEssam19/test/Soft-Computing/src/main/java/fcai/sclibrary/nn/core/Tensor.java#CLASS:Tensor",
            "repo://AbanobEssam19/test/Soft-Computing/src/main/java/fcai/sclibrary/nn/core/Tensor.java#FUNCTION:Tensor.dot",
            "repo://AbanobEssam19/test/Soft-Computing/src/main/java/fcai/sclibrary/nn/core/Tensor.java#FUNCTION:Tensor.add",
            "repo://AbanobEssam19/test/Soft-Computing/src/main/java/fcai/sclibrary/nn/core/Tensor.java#FUNCTION:Tensor.multiply",
            "repo://AbanobEssam19/test/Soft-Computing/src/main/java/fcai/sclibrary/nn/core/Tensor.java#FUNCTION:Tensor.transpose"
        ],
        "ground_truth_summaries": [
            "Represents a mathematical tensor with operations for neural network computations",
            "Performs matrix dot product operation between two tensors",
            "Performs element-wise addition of two tensors with broadcasting support",
            "Performs element-wise multiplication of two tensors",
            "Transposes a tensor by swapping its rows and columns"
        ],
        "grading_notes": "Tensor class provides operations like dot product, element-wise addition, multiplication, subtraction, and transpose"
    },
    {
        "question": "How is the dataset split for training and testing?",
        "ground_truth_uris": [
            "repo://AbanobEssam19/test/Soft-Computing/src/main/java/fcai/sclibrary/usecases/EgyptHousingPricesPrediction/Preprocessing/Split.java#CLASS:Split",
            "repo://AbanobEssam19/test/Soft-Computing/src/main/java/fcai/sclibrary/usecases/EgyptHousingPricesPrediction/Preprocessing/Split.java#FUNCTION:Split.trainTestSplit"
        ],
        "ground_truth_summaries": [
            "Split dataset into training and testing sets with random shuffling for model evaluation",
            "Splits dataset into training and testing subsets for model evaluation"
        ],
        "grading_notes": "The Split class provides trainTestSplit function that randomly shuffles and divides data into training and testing sets"
    },
    {
        "question": "What optimization algorithms are available?",
        "ground_truth_uris": [
            "repo://AbanobEssam19/test/Soft-Computing/src/main/java/fcai/sclibrary/nn/optimizers/Optimizer.java#INTERFACE:Optimizer",
            "repo://AbanobEssam19/test/Soft-Computing/src/main/java/fcai/sclibrary/nn/optimizers/GradientDescent.java#CLASS:GradientDescent",
            "repo://AbanobEssam19/test/Soft-Computing/src/main/java/fcai/sclibrary/nn/optimizers/GradientDescent.java#FUNCTION:GradientDescent.update"
        ],
        "ground_truth_summaries": [
            "Defines the interface for optimization algorithms used in neural network training",
            "Implements gradient descent optimization algorithm",
            "Updates neural network parameters using gradient descent optimization"
        ],
        "grading_notes": "The library implements Gradient Descent optimizer with learning rate configuration for parameter updates"
    },
    {
        "question": "What exceptions can be thrown during neural network operations?",
        "ground_truth_uris": [
            "repo://AbanobEssam19/test/Soft-Computing/src/main/java/fcai/sclibrary/nn/exceptions/DimensionMismatchException.java#CLASS:DimensionMismatchException",
            "repo://AbanobEssam19/test/Soft-Computing/src/main/java/fcai/sclibrary/nn/exceptions/InvalidConfigurationException.java#CLASS:InvalidConfigurationException",
            "repo://AbanobEssam19/test/Soft-Computing/src/main/java/fcai/sclibrary/nn/exceptions/TrainingException.java#CLASS:TrainingException"
        ],
        "ground_truth_summaries": [
            "Handles dimension mismatch errors in tensor operations",
            "Defines an exception class for invalid neural network configuration errors",
            "Provides exception handling for training-related errors in neural network operations"
        ],
        "grading_notes": "Custom exceptions include DimensionMismatchException for tensor operations, InvalidConfigurationException for network setup, and TrainingException for training errors"
    },
    {
        "question": "How does the interactive prediction menu work?",
        "ground_truth_uris": [
            "repo://AbanobEssam19/test/Soft-Computing/src/main/java/fcai/sclibrary/usecases/EgyptHousingPricesPrediction/Main.java#FUNCTION:Main.runPredictionMenu",
            "repo://AbanobEssam19/test/Soft-Computing/src/main/java/fcai/sclibrary/usecases/EgyptHousingPricesPrediction/Main.java#FUNCTION:Main.readInt",
            "repo://AbanobEssam19/test/Soft-Computing/src/main/java/fcai/sclibrary/usecases/EgyptHousingPricesPrediction/Main.java#FUNCTION:Main.readCategory"
        ],
        "ground_truth_summaries": [
            "Interactive menu system for users to input house features and get price predictions",
            "Reads and validates integer input from user with error handling",
            "Reads and validates user input for category selection from available options"
        ],
        "grading_notes": "The prediction menu allows users to input house features interactively with validation, then returns predicted prices"
    },
    {
        "question": "How is model evaluation performed?",
        "ground_truth_uris": [
            "repo://AbanobEssam19/test/Soft-Computing/src/main/java/fcai/sclibrary/nn/core/NeuralNetwork.java#FUNCTION:NeuralNetwork.evaluateMSE",
            "repo://AbanobEssam19/test/Soft-Computing/src/main/java/fcai/sclibrary/usecases/EgyptHousingPricesPrediction/Main.java#FUNCTION:Main.mseDenormalized",
            "repo://AbanobEssam19/test/Soft-Computing/src/main/java/fcai/sclibrary/usecases/EgyptHousingPricesPrediction/Main.java#FUNCTION:Main.maeDenormalized"
        ],
        "ground_truth_summaries": [
            "Calculates mean squared error between predicted and true values",
            "Calculate Mean Squared Error in denormalized EGP currency by reversing preprocessing transformations",
            "Calculate Mean Absolute Error in denormalized EGP currency by reversing preprocessing transformations"
        ],
        "grading_notes": "Model evaluation uses MSE (Mean Squared Error) and MAE (Mean Absolute Error) metrics, with denormalization to show results in original EGP currency"
    },
    {
        "question": "How does backpropagation work in dense layers?",
        "ground_truth_uris": [
            "repo://AbanobEssam19/test/Soft-Computing/src/main/java/fcai/sclibrary/nn/layers/DenseLayer.java#FUNCTION:DenseLayer.backward",
            "repo://AbanobEssam19/test/Soft-Computing/src/main/java/fcai/sclibrary/nn/layers/DenseLayer.java#FUNCTION:DenseLayer.updateParameters"
        ],
        "ground_truth_summaries": [
            "Performs backward propagation to compute gradients for dense layer parameters",
            "Updates layer parameters (weights and biases) using an optimizer"
        ],
        "grading_notes": "Backpropagation computes gradients for weights and biases, then updates parameters using an optimizer"
    }
]


def main():
    all_nodes = KG_tools.get_all_nodes()
    if all_nodes["status"] == "fail":
        print("Failed to retrieve nodes:", all_nodes["error"])
        return
    
    nodes_uris = []
    for node in all_nodes["nodes"]:
        # print(node)
        nodes_uris.append(node["uri"])
    
    all_nodes_with_details = KG_tools.get_node_details(nodes_uris)
    if all_nodes_with_details["status"] == "fail":
        print("Failed to retrieve node details:", all_nodes_with_details["error"])
        return
    
    print("=======NODES======")
    for node in all_nodes_with_details["nodes"]:
        print(node)
    
    query_result = KG_tools.kg_vector_search("what are the classes that implement the layer interface")
    if query_result["status"] == "fail":
        print("Failed to perform vector search:", query_result["error"])
        return
    
    print("=======QUERY Summary RESULT======")
    # print(query_result["results"]["summary_purpose"])
    for node in query_result["results"]:
        print(node['uri']+": "+node['summary'])


if __name__ == "__main__":
    main()

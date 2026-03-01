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
            "repo://AbanobEssam19/test/Soft-Computing/src/main/java/fcai/sclibrary/usecases/EgyptHousingPricesPrediction/Main.java#FUNCTION:Main.main"
        ],
        "grading_notes": "The project use case is Egypt housing price prediction using neural networks"
    },
    {
        "question": "What activation functions are available in the neural network library?",
        "ground_truth_uris": [
            "repo://AbanobEssam19/test/Soft-Computing/src/main/java/fcai/sclibrary/nn/activations/ActivationFunction.java#INTERFACE:ActivationFunction",
            "repo://AbanobEssam19/test/Soft-Computing/src/main/java/fcai/sclibrary/nn/activations/Sigmoid.java#CLASS:Sigmoid",
            "repo://AbanobEssam19/test/Soft-Computing/src/main/java/fcai/sclibrary/nn/activations/ReLU.java#CLASS:ReLU",
            "repo://AbanobEssam19/test/Soft-Computing/src/main/java/fcai/sclibrary/nn/activations/Tanh.java#CLASS:Tanh",
            "repo://AbanobEssam19/test/Soft-Computing/src/main/java/fcai/sclibrary/nn/activations/Linear.java#CLASS:Linear"
        ],
        "grading_notes": "Available activation functions include Sigmoid, ReLU, Tanh, and Linear, all implementing the ActivationFunction interface"
    },
    {
        "question": "How does the data preprocessing work for housing price prediction?",
        "ground_truth_uris": [
            "repo://AbanobEssam19/test/Soft-Computing/src/main/java/fcai/sclibrary/usecases/EgyptHousingPricesPrediction/Preprocessing/Preprocessor.java#CLASS:Preprocessor",
            "repo://AbanobEssam19/test/Soft-Computing/src/main/java/fcai/sclibrary/usecases/EgyptHousingPricesPrediction/Preprocessing/Preprocessor.java#FUNCTION:Preprocessor.fit",
            "repo://AbanobEssam19/test/Soft-Computing/src/main/java/fcai/sclibrary/usecases/EgyptHousingPricesPrediction/Preprocessing/Preprocessor.java#FUNCTION:Preprocessor.transform",
            "repo://AbanobEssam19/test/Soft-Computing/src/main/java/fcai/sclibrary/usecases/EgyptHousingPricesPrediction/Preprocessing/Preprocessor.java#FUNCTION:Preprocessor.deNormalization",
            "repo://AbanobEssam19/test/Soft-Computing/src/main/java/fcai/sclibrary/usecases/EgyptHousingPricesPrediction/Preprocessing/PreprocessingState.java#CLASS:PreprocessingState",
            "repo://AbanobEssam19/test/Soft-Computing/src/main/java/fcai/sclibrary/usecases/EgyptHousingPricesPrediction/Preprocessing/ProcessedDataset.java#CLASS:ProcessedDataset"
        ],
        "grading_notes": "Preprocessing includes normalization of numeric features, encoding categorical variables, and log transformation of price labels, with state stored for later use"
    },
    {
        "question": "What loss functions are implemented in the library?",
        "ground_truth_uris": [
            "repo://AbanobEssam19/test/Soft-Computing/src/main/java/fcai/sclibrary/nn/loss/LossFunction.java#INTERFACE:LossFunction",
            "repo://AbanobEssam19/test/Soft-Computing/src/main/java/fcai/sclibrary/nn/loss/MeanSquaredError.java#CLASS:MeanSquaredError",
            "repo://AbanobEssam19/test/Soft-Computing/src/main/java/fcai/sclibrary/nn/loss/CrossEntropy.java#CLASS:CrossEntropy",
            "repo://AbanobEssam19/test/Soft-Computing/src/main/java/fcai/sclibrary/nn/loss/MeanSquaredError.java#FUNCTION:MeanSquaredError.computeError",
            "repo://AbanobEssam19/test/Soft-Computing/src/main/java/fcai/sclibrary/nn/loss/CrossEntropy.java#FUNCTION:CrossEntropy.computeError"
        ],
        "grading_notes": "The library implements Mean Squared Error for regression and Cross Entropy for classification tasks, both implementing the LossFunction interface"
    },
    {
        "question": "How is the neural network trained?",
        "ground_truth_uris": [
            "repo://AbanobEssam19/test/Soft-Computing/src/main/java/fcai/sclibrary/nn/core/NeuralNetwork.java#FUNCTION:NeuralNetwork.train",
            "repo://AbanobEssam19/test/Soft-Computing/src/main/java/fcai/sclibrary/nn/core/NeuralNetwork.java#CLASS:NeuralNetwork",
            "repo://AbanobEssam19/test/Soft-Computing/src/main/java/fcai/sclibrary/nn/config/TrainingConfig.java#CLASS:TrainingConfig",
            "repo://AbanobEssam19/test/Soft-Computing/src/main/java/fcai/sclibrary/nn/core/NeuralNetwork.java#FUNCTION:NeuralNetwork.compile"
        ],
        "grading_notes": "Training uses forward propagation, loss calculation, and backpropagation with gradient descent, configured by TrainingConfig parameters and initialized via compile"
    },
    {
        "question": "What weight initialization strategies are available?",
        "ground_truth_uris": [
            "repo://AbanobEssam19/test/Soft-Computing/src/main/java/fcai/sclibrary/nn/initialization/WeightInitializer.java#INTERFACE:WeightInitializer",
            "repo://AbanobEssam19/test/Soft-Computing/src/main/java/fcai/sclibrary/nn/initialization/Xavier.java#CLASS:Xavier",
            "repo://AbanobEssam19/test/Soft-Computing/src/main/java/fcai/sclibrary/nn/initialization/RandomUniform.java#CLASS:RandomUniform",
            "repo://AbanobEssam19/test/Soft-Computing/src/main/java/fcai/sclibrary/nn/initialization/Xavier.java#FUNCTION:Xavier.initialize",
            "repo://AbanobEssam19/test/Soft-Computing/src/main/java/fcai/sclibrary/nn/initialization/RandomUniform.java#FUNCTION:RandomUniform.initialize"
        ],
        "grading_notes": "Weight initialization strategies include Xavier/He initialization and Random Uniform distribution, both implementing the WeightInitializer interface"
    },
    {
        "question": "How does the dataset loading work?",
        "ground_truth_uris": [
            "repo://AbanobEssam19/test/Soft-Computing/src/main/java/fcai/sclibrary/usecases/EgyptHousingPricesPrediction/Dataset/DataLoader.java#CLASS:DataLoader",
            "repo://AbanobEssam19/test/Soft-Computing/src/main/java/fcai/sclibrary/usecases/EgyptHousingPricesPrediction/Dataset/DataLoader.java#FUNCTION:DataLoader.load",
            "repo://AbanobEssam19/test/Soft-Computing/src/main/java/fcai/sclibrary/usecases/EgyptHousingPricesPrediction/Dataset/DataLoader.java#FUNCTION:DataLoader.isHeaderRow",
            "repo://AbanobEssam19/test/Soft-Computing/src/main/java/fcai/sclibrary/usecases/EgyptHousingPricesPrediction/Dataset/DataLoader.java#FUNCTION:DataLoader.parseRow",
            "repo://AbanobEssam19/test/Soft-Computing/src/main/java/fcai/sclibrary/usecases/EgyptHousingPricesPrediction/Dataset/RawDataset.java#CLASS:RawDataset",
            "repo://AbanobEssam19/test/Soft-Computing/src/main/java/fcai/sclibrary/usecases/EgyptHousingPricesPrediction/Dataset/DataRow.java#CLASS:DataRow"
        ],
        "grading_notes": "DataLoader loads and parses CSV files with automatic header detection and row parsing into RawDataset and DataRow structures"
    },
    {
        "question": "What types of layers are supported in the neural network?",
        "ground_truth_uris": [
            "repo://AbanobEssam19/test/Soft-Computing/src/main/java/fcai/sclibrary/nn/layers/Layer.java#INTERFACE:Layer",
            "repo://AbanobEssam19/test/Soft-Computing/src/main/java/fcai/sclibrary/nn/layers/DenseLayer.java#CLASS:DenseLayer",
            "repo://AbanobEssam19/test/Soft-Computing/src/main/java/fcai/sclibrary/nn/layers/InputLayer.java#CLASS:InputLayer",
            "repo://AbanobEssam19/test/Soft-Computing/src/main/java/fcai/sclibrary/nn/layers/DenseLayer.java#FILE:DenseLayer.java",
            "repo://AbanobEssam19/test/Soft-Computing/src/main/java/fcai/sclibrary/nn/layers/InputLayer.java#FILE:InputLayer.java"
        ],
        "grading_notes": "The library supports Dense (fully connected) layers and Input layers, both implementing the Layer interface"
    },
    {
        "question": "How are tensor operations performed?",
        "ground_truth_uris": [
            "repo://AbanobEssam19/test/Soft-Computing/src/main/java/fcai/sclibrary/nn/core/Tensor.java#CLASS:Tensor",
            "repo://AbanobEssam19/test/Soft-Computing/src/main/java/fcai/sclibrary/nn/core/Tensor.java#FUNCTION:Tensor.dot",
            "repo://AbanobEssam19/test/Soft-Computing/src/main/java/fcai/sclibrary/nn/core/Tensor.java#FUNCTION:Tensor.add",
            "repo://AbanobEssam19/test/Soft-Computing/src/main/java/fcai/sclibrary/nn/core/Tensor.java#FUNCTION:Tensor.subtract",
            "repo://AbanobEssam19/test/Soft-Computing/src/main/java/fcai/sclibrary/nn/core/Tensor.java#FUNCTION:Tensor.multiply",
            "repo://AbanobEssam19/test/Soft-Computing/src/main/java/fcai/sclibrary/nn/core/Tensor.java#FUNCTION:Tensor.transpose"
        ],
        "grading_notes": "Tensor class provides operations like dot product, element-wise addition, subtraction, multiplication, and transpose"
    },
    {
        "question": "How is the dataset split for training and testing?",
        "ground_truth_uris": [
            "repo://AbanobEssam19/test/Soft-Computing/src/main/java/fcai/sclibrary/usecases/EgyptHousingPricesPrediction/Preprocessing/Split.java#CLASS:Split",
            "repo://AbanobEssam19/test/Soft-Computing/src/main/java/fcai/sclibrary/usecases/EgyptHousingPricesPrediction/Preprocessing/Split.java#FUNCTION:Split.trainTestSplit",
            "repo://AbanobEssam19/test/Soft-Computing/src/main/java/fcai/sclibrary/usecases/EgyptHousingPricesPrediction/Preprocessing/Split.java#FILE:Split.java"
        ],
        "grading_notes": "The Split class provides trainTestSplit function that randomly shuffles and divides data into training and testing sets"
    },
    {
        "question": "What optimization algorithms are available?",
        "ground_truth_uris": [
            "repo://AbanobEssam19/test/Soft-Computing/src/main/java/fcai/sclibrary/nn/optimizers/Optimizer.java#INTERFACE:Optimizer",
            "repo://AbanobEssam19/test/Soft-Computing/src/main/java/fcai/sclibrary/nn/optimizers/GradientDescent.java#CLASS:GradientDescent",
            "repo://AbanobEssam19/test/Soft-Computing/src/main/java/fcai/sclibrary/nn/optimizers/GradientDescent.java#FUNCTION:GradientDescent.update",
            "repo://AbanobEssam19/test/Soft-Computing/src/main/java/fcai/sclibrary/nn/optimizers/Optimizer.java#FUNCTION:Optimizer.update"
        ],
        "grading_notes": "The library implements Gradient Descent optimizer with learning rate configuration for parameter updates via the Optimizer interface"
    },
    {
        "question": "What exceptions can be thrown during neural network operations?",
        "ground_truth_uris": [
            "repo://AbanobEssam19/test/Soft-Computing/src/main/java/fcai/sclibrary/nn/exceptions/DimensionMismatchException.java#CLASS:DimensionMismatchException",
            "repo://AbanobEssam19/test/Soft-Computing/src/main/java/fcai/sclibrary/nn/exceptions/InvalidConfigurationException.java#CLASS:InvalidConfigurationException",
            "repo://AbanobEssam19/test/Soft-Computing/src/main/java/fcai/sclibrary/nn/exceptions/TrainingException.java#CLASS:TrainingException",
            "repo://AbanobEssam19/test/Soft-Computing/src/main/java/fcai/sclibrary/nn/exceptions/DimensionMismatchException.java#FILE:DimensionMismatchException.java",
            "repo://AbanobEssam19/test/Soft-Computing/src/main/java/fcai/sclibrary/nn/exceptions/InvalidConfigurationException.java#FILE:InvalidConfigurationException.java",
            "repo://AbanobEssam19/test/Soft-Computing/src/main/java/fcai/sclibrary/nn/exceptions/TrainingException.java#FILE:TrainingException.java"
        ],
        "grading_notes": "Custom exceptions include DimensionMismatchException for tensor operations, InvalidConfigurationException for network setup, and TrainingException for training errors"
    },
    {
        "question": "How does the interactive prediction menu work?",
        "ground_truth_uris": [
            "repo://AbanobEssam19/test/Soft-Computing/src/main/java/fcai/sclibrary/usecases/EgyptHousingPricesPrediction/Main.java#FUNCTION:Main.runPredictionMenu",
            "repo://AbanobEssam19/test/Soft-Computing/src/main/java/fcai/sclibrary/usecases/EgyptHousingPricesPrediction/Main.java#FUNCTION:Main.readInt",
            "repo://AbanobEssam19/test/Soft-Computing/src/main/java/fcai/sclibrary/usecases/EgyptHousingPricesPrediction/Main.java#FUNCTION:Main.readCategory",
            "repo://AbanobEssam19/test/Soft-Computing/src/main/java/fcai/sclibrary/usecases/EgyptHousingPricesPrediction/Main.java#FUNCTION:Main.readDouble",
            "repo://AbanobEssam19/test/Soft-Computing/src/main/java/fcai/sclibrary/usecases/EgyptHousingPricesPrediction/Main.java#FUNCTION:Main.buildFeatureVector",
            "repo://AbanobEssam19/test/Soft-Computing/src/main/java/fcai/sclibrary/usecases/EgyptHousingPricesPrediction/Main.java#FUNCTION:Main.normalizeNumeric"
        ],
        "grading_notes": "The prediction menu allows users to input house features interactively via readInt, readDouble, and readCategory with validation, builds a feature vector, normalizes inputs, then returns predicted prices"
    },
    {
        "question": "How is model evaluation performed?",
        "ground_truth_uris": [
            "repo://AbanobEssam19/test/Soft-Computing/src/main/java/fcai/sclibrary/nn/core/NeuralNetwork.java#FUNCTION:NeuralNetwork.evaluateMSE",
            "repo://AbanobEssam19/test/Soft-Computing/src/main/java/fcai/sclibrary/usecases/EgyptHousingPricesPrediction/Main.java#FUNCTION:Main.mseDenormalized",
            "repo://AbanobEssam19/test/Soft-Computing/src/main/java/fcai/sclibrary/usecases/EgyptHousingPricesPrediction/Main.java#FUNCTION:Main.maeDenormalized",
            "repo://AbanobEssam19/test/Soft-Computing/src/main/java/fcai/sclibrary/usecases/EgyptHousingPricesPrediction/Main.java#FUNCTION:Main.denormalizePrice",
            "repo://AbanobEssam19/test/Soft-Computing/src/main/java/fcai/sclibrary/usecases/EgyptHousingPricesPrediction/Main.java#FUNCTION:Main.formatEGP"
        ],
        "grading_notes": "Model evaluation uses MSE (Mean Squared Error) and MAE (Mean Absolute Error) metrics, with denormalization to show results in original EGP currency via formatEGP"
    },
    {
        "question": "How does backpropagation work in dense layers?",
        "ground_truth_uris": [
            "repo://AbanobEssam19/test/Soft-Computing/src/main/java/fcai/sclibrary/nn/layers/DenseLayer.java#FUNCTION:DenseLayer.backward",
            "repo://AbanobEssam19/test/Soft-Computing/src/main/java/fcai/sclibrary/nn/layers/DenseLayer.java#FUNCTION:DenseLayer.updateParameters",
            "repo://AbanobEssam19/test/Soft-Computing/src/main/java/fcai/sclibrary/nn/layers/DenseLayer.java#CLASS:DenseLayer",
            "repo://AbanobEssam19/test/Soft-Computing/src/main/java/fcai/sclibrary/nn/layers/DenseLayer.java#FUNCTION:DenseLayer.forward"
        ],
        "grading_notes": "Backpropagation in DenseLayer computes gradients for weights and biases via the backward method, then updates parameters using an optimizer via updateParameters"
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
    
    print("=======QUERY RESULT======")
    print(query_result["results"])
    # for node in query_result["results"]:
        # print(node)


if __name__ == "__main__":
    main()

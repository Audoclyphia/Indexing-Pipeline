import sys
from pathlib import Path

# Add project root to Python path (go up 3 levels: datasets -> evals -> rag_eval -> Indexing-pipeline)
project_root = Path(__file__).resolve().parent.parent.parent.parent
sys.path.insert(0, str(project_root))

from mcp_test.tools.kg_tools import KG_tools

data_samples = [
    {
        "question": "forward propagation through dense layers with activation functions",
        "ground_truth_uris": [
            "repo://AbanobEssam19/test/Soft-Computing/src/main/java/fcai/sclibrary/nn/layers/DenseLayer.java#FILE:DenseLayer.java",
            "repo://AbanobEssam19/test/Soft-Computing/src/main/java/fcai/sclibrary/nn/layers/DenseLayer.java#FUNCTION:DenseLayer.forward",
            "repo://AbanobEssam19/test/Soft-Computing/src/main/java/fcai/sclibrary/nn/core/NeuralNetwork.java#FILE:NeuralNetwork.java",
            "repo://AbanobEssam19/test/Soft-Computing/src/main/java/fcai/sclibrary/nn/core/NeuralNetwork.java#FUNCTION:NeuralNetwork.predict",
            "repo://AbanobEssam19/test/Soft-Computing/src/main/java/fcai/sclibrary/nn/activations/ReLU.java#FILE:ReLU.java",
            "repo://AbanobEssam19/test/Soft-Computing/src/main/java/fcai/sclibrary/nn/activations/ReLU.java#CLASS:ReLU",
            "repo://AbanobEssam19/test/Soft-Computing/src/main/java/fcai/sclibrary/nn/activations/Sigmoid.java#FILE:Sigmoid.java",
            "repo://AbanobEssam19/test/Soft-Computing/src/main/java/fcai/sclibrary/nn/activations/Sigmoid.java#CLASS:Sigmoid",
            "repo://AbanobEssam19/test/Soft-Computing/src/main/java/fcai/sclibrary/nn/activations/Tanh.java#FILE:Tanh.java",
            "repo://AbanobEssam19/test/Soft-Computing/src/main/java/fcai/sclibrary/nn/activations/Tanh.java#CLASS:Tanh",
            "repo://AbanobEssam19/test/Soft-Computing/src/main/java/fcai/sclibrary/nn/activations/Linear.java#FILE:Linear.java",
            "repo://AbanobEssam19/test/Soft-Computing/src/main/java/fcai/sclibrary/nn/activations/Linear.java#CLASS:Linear",
            "repo://AbanobEssam19/test/Soft-Computing/src/main/java/fcai/sclibrary/nn/activations/ActivationFunction.java#FILE:ActivationFunction.java",
            "repo://AbanobEssam19/test/Soft-Computing/src/main/java/fcai/sclibrary/nn/activations/ActivationFunction.java#INTERFACE:ActivationFunction",
            "repo://AbanobEssam19/test/Soft-Computing/src/main/java/fcai/sclibrary/nn/layers/Layer.java#FILE:Layer.java",
            "repo://AbanobEssam19/test/Soft-Computing/src/main/java/fcai/sclibrary/nn/layers/Layer.java#FUNCTION:Layer.forward",
            "repo://AbanobEssam19/test#CLUSTER:1",
            "repo://AbanobEssam19/test#CLUSTER:10"
        ],
        "grading_notes": "Forward propagation applies X·W + b transformation followed by activation function in dense layers, orchestrated by NeuralNetwork.predict()"
    },
    {
        "question": "backpropagation and gradient computation in dense layer",
        "ground_truth_uris": [
            "repo://AbanobEssam19/test/Soft-Computing/src/main/java/fcai/sclibrary/nn/layers/DenseLayer.java#FILE:DenseLayer.java",
            "repo://AbanobEssam19/test/Soft-Computing/src/main/java/fcai/sclibrary/nn/layers/DenseLayer.java#FUNCTION:DenseLayer.backward",
            "repo://AbanobEssam19/test/Soft-Computing/src/main/java/fcai/sclibrary/nn/layers/DenseLayer.java#FUNCTION:DenseLayer.updateParameters",
            "repo://AbanobEssam19/test/Soft-Computing/src/main/java/fcai/sclibrary/nn/optimizers/Optimizer.java#FILE:Optimizer.java",
            "repo://AbanobEssam19/test/Soft-Computing/src/main/java/fcai/sclibrary/nn/optimizers/Optimizer.java#INTERFACE:Optimizer",
            "repo://AbanobEssam19/test/Soft-Computing/src/main/java/fcai/sclibrary/nn/optimizers/GradientDescent.java#FILE:GradientDescent.java",
            "repo://AbanobEssam19/test/Soft-Computing/src/main/java/fcai/sclibrary/nn/optimizers/GradientDescent.java#FUNCTION:GradientDescent.update",
            "repo://AbanobEssam19/test/Soft-Computing/src/main/java/fcai/sclibrary/nn/layers/Layer.java#FILE:Layer.java",
            "repo://AbanobEssam19/test/Soft-Computing/src/main/java/fcai/sclibrary/nn/layers/Layer.java#FUNCTION:Layer.backward",
            "repo://AbanobEssam19/test/Soft-Computing/src/main/java/fcai/sclibrary/nn/activations/ActivationFunction.java#FILE:ActivationFunction.java",
            "repo://AbanobEssam19/test/Soft-Computing/src/main/java/fcai/sclibrary/nn/activations/ActivationFunction.java#FUNCTION:ActivationFunction.derivative",
            "repo://AbanobEssam19/test#CLUSTER:7",
            "repo://AbanobEssam19/test#CLUSTER:10"
        ],
        "grading_notes": "Backpropagation computes weight and bias gradients using chain rule, then updates parameters via optimizer"
    },
    {
        "question": "weight initialization strategies Xavier and random uniform",
        "ground_truth_uris": [
            "repo://AbanobEssam19/test/Soft-Computing/src/main/java/fcai/sclibrary/nn/initialization/Xavier.java#FILE:Xavier.java",
            "repo://AbanobEssam19/test/Soft-Computing/src/main/java/fcai/sclibrary/nn/initialization/Xavier.java#CLASS:Xavier",
            "repo://AbanobEssam19/test/Soft-Computing/src/main/java/fcai/sclibrary/nn/initialization/Xavier.java#FUNCTION:Xavier.initialize",
            "repo://AbanobEssam19/test/Soft-Computing/src/main/java/fcai/sclibrary/nn/initialization/RandomUniform.java#FILE:RandomUniform.java",
            "repo://AbanobEssam19/test/Soft-Computing/src/main/java/fcai/sclibrary/nn/initialization/RandomUniform.java#CLASS:RandomUniform",
            "repo://AbanobEssam19/test/Soft-Computing/src/main/java/fcai/sclibrary/nn/initialization/RandomUniform.java#FUNCTION:RandomUniform.initialize",
            "repo://AbanobEssam19/test/Soft-Computing/src/main/java/fcai/sclibrary/nn/initialization/WeightInitializer.java#FILE:WeightInitializer.java",
            "repo://AbanobEssam19/test/Soft-Computing/src/main/java/fcai/sclibrary/nn/initialization/WeightInitializer.java#INTERFACE:WeightInitializer",
            "repo://AbanobEssam19/test/Soft-Computing/src/main/java/fcai/sclibrary/nn/core/NeuralNetwork.java#FILE:NeuralNetwork.java",
            "repo://AbanobEssam19/test/Soft-Computing/src/main/java/fcai/sclibrary/nn/core/NeuralNetwork.java#FUNCTION:NeuralNetwork.compile",
            "repo://AbanobEssam19/test#CLUSTER:4",
            "repo://AbanobEssam19/test#CLUSTER:12"
        ],
        "grading_notes": "Xavier/He and RandomUniform initialization strategies are called during network compilation to initialize layer weights"
    },
    {
        "question": "loss function computation MSE and cross-entropy",
        "ground_truth_uris": [
            "repo://AbanobEssam19/test/Soft-Computing/src/main/java/fcai/sclibrary/nn/loss/MeanSquaredError.java#FILE:MeanSquaredError.java",
            "repo://AbanobEssam19/test/Soft-Computing/src/main/java/fcai/sclibrary/nn/loss/MeanSquaredError.java#CLASS:MeanSquaredError",
            "repo://AbanobEssam19/test/Soft-Computing/src/main/java/fcai/sclibrary/nn/loss/MeanSquaredError.java#FUNCTION:MeanSquaredError.computeError",
            "repo://AbanobEssam19/test/Soft-Computing/src/main/java/fcai/sclibrary/nn/loss/CrossEntropy.java#FILE:CrossEntropy.java",
            "repo://AbanobEssam19/test/Soft-Computing/src/main/java/fcai/sclibrary/nn/loss/CrossEntropy.java#CLASS:CrossEntropy",
            "repo://AbanobEssam19/test/Soft-Computing/src/main/java/fcai/sclibrary/nn/loss/CrossEntropy.java#FUNCTION:CrossEntropy.computeError",
            "repo://AbanobEssam19/test/Soft-Computing/src/main/java/fcai/sclibrary/nn/loss/LossFunction.java#FILE:LossFunction.java",
            "repo://AbanobEssam19/test/Soft-Computing/src/main/java/fcai/sclibrary/nn/loss/LossFunction.java#INTERFACE:LossFunction",
            "repo://AbanobEssam19/test/Soft-Computing/src/main/java/fcai/sclibrary/nn/core/NeuralNetwork.java#FILE:NeuralNetwork.java",
            "repo://AbanobEssam19/test/Soft-Computing/src/main/java/fcai/sclibrary/nn/core/NeuralNetwork.java#FUNCTION:NeuralNetwork.evaluateMSE",
            "repo://AbanobEssam19/test#CLUSTER:6"
        ],
        "grading_notes": "MSE and CrossEntropy loss functions compute prediction error, used by NeuralNetwork.evaluateMSE() for model evaluation"
    },
    {
        "question": "network compilation layer topology validation and wiring",
        "ground_truth_uris": [
            "repo://AbanobEssam19/test/Soft-Computing/src/main/java/fcai/sclibrary/nn/core/NeuralNetwork.java#FILE:NeuralNetwork.java",
            "repo://AbanobEssam19/test/Soft-Computing/src/main/java/fcai/sclibrary/nn/core/NeuralNetwork.java#FUNCTION:NeuralNetwork.compile",
            "repo://AbanobEssam19/test/Soft-Computing/src/main/java/fcai/sclibrary/nn/layers/InputLayer.java#FILE:InputLayer.java",
            "repo://AbanobEssam19/test/Soft-Computing/src/main/java/fcai/sclibrary/nn/layers/InputLayer.java#CLASS:InputLayer",
            "repo://AbanobEssam19/test/Soft-Computing/src/main/java/fcai/sclibrary/nn/layers/Layer.java#FILE:Layer.java",
            "repo://AbanobEssam19/test/Soft-Computing/src/main/java/fcai/sclibrary/nn/layers/Layer.java#FUNCTION:Layer.build",
            "repo://AbanobEssam19/test/Soft-Computing/src/main/java/fcai/sclibrary/nn/layers/DenseLayer.java#FILE:DenseLayer.java",
            "repo://AbanobEssam19/test/Soft-Computing/src/main/java/fcai/sclibrary/nn/layers/DenseLayer.java#FUNCTION:DenseLayer.build",
            "repo://AbanobEssam19/test/Soft-Computing/src/main/java/fcai/sclibrary/nn/layers/InputLayer.java#FUNCTION:InputLayer.build",
            "repo://AbanobEssam19/test/Soft-Computing/src/main/java/fcai/sclibrary/nn/exceptions/InvalidConfigurationException.java#FILE:InvalidConfigurationException.java",
            "repo://AbanobEssam19/test/Soft-Computing/src/main/java/fcai/sclibrary/nn/exceptions/InvalidConfigurationException.java#CLASS:InvalidConfigurationException",
            "repo://AbanobEssam19/test/Soft-Computing/src/main/java/fcai/sclibrary/nn/initialization/WeightInitializer.java#FILE:WeightInitializer.java",
            "repo://AbanobEssam19/test/Soft-Computing/src/main/java/fcai/sclibrary/nn/initialization/WeightInitializer.java#INTERFACE:WeightInitializer",
            "repo://AbanobEssam19/test/Soft-Computing/src/main/java/fcai/sclibrary/nn/config/NetworkConfig.java#FILE:NetworkConfig.java",
            "repo://AbanobEssam19/test/Soft-Computing/src/main/java/fcai/sclibrary/nn/config/NetworkConfig.java#CLASS:NetworkConfig",
            "repo://AbanobEssam19/test#CLUSTER:5",
            "repo://AbanobEssam19/test#CLUSTER:12",
            "repo://AbanobEssam19/test#CLUSTER:13"
        ],
        "grading_notes": "Network compilation validates InputLayer-first topology, wires layer input sizes via build(), and initializes weights"
    },
    {
        "question": "training loop epochs gradient descent optimizer parameter update",
        "ground_truth_uris": [
            "repo://AbanobEssam19/test/Soft-Computing/src/main/java/fcai/sclibrary/nn/core/NeuralNetwork.java#FILE:NeuralNetwork.java",
            "repo://AbanobEssam19/test/Soft-Computing/src/main/java/fcai/sclibrary/nn/core/NeuralNetwork.java#FUNCTION:NeuralNetwork.train",
            "repo://AbanobEssam19/test/Soft-Computing/src/main/java/fcai/sclibrary/nn/optimizers/GradientDescent.java#FILE:GradientDescent.java",
            "repo://AbanobEssam19/test/Soft-Computing/src/main/java/fcai/sclibrary/nn/optimizers/GradientDescent.java#CLASS:GradientDescent",
            "repo://AbanobEssam19/test/Soft-Computing/src/main/java/fcai/sclibrary/nn/optimizers/GradientDescent.java#FUNCTION:GradientDescent.update",
            "repo://AbanobEssam19/test/Soft-Computing/src/main/java/fcai/sclibrary/nn/config/TrainingConfig.java#FILE:TrainingConfig.java",
            "repo://AbanobEssam19/test/Soft-Computing/src/main/java/fcai/sclibrary/nn/config/TrainingConfig.java#CLASS:TrainingConfig",
            "repo://AbanobEssam19/test#CLUSTER:7",
            "repo://AbanobEssam19/test#CLUSTER:10",
            "repo://AbanobEssam19/test#CLUSTER:12"
        ],
        "grading_notes": "Training loop iterates through epochs performing forward/backward passes and parameter updates via gradient descent optimizer"
    },
    {
        "question": "CSV data loading schema parsing numeric and categorical columns",
        "ground_truth_uris": [
            "repo://AbanobEssam19/test/Soft-Computing/src/main/java/fcai/sclibrary/usecases/EgyptHousingPricesPrediction/Dataset/DataLoader.java#FILE:DataLoader.java",
            "repo://AbanobEssam19/test/Soft-Computing/src/main/java/fcai/sclibrary/usecases/EgyptHousingPricesPrediction/Dataset/DataLoader.java#CLASS:DataLoader",
            "repo://AbanobEssam19/test/Soft-Computing/src/main/java/fcai/sclibrary/usecases/EgyptHousingPricesPrediction/Dataset/DataLoader.java#FUNCTION:DataLoader.load",
            "repo://AbanobEssam19/test/Soft-Computing/src/main/java/fcai/sclibrary/usecases/EgyptHousingPricesPrediction/Dataset/DataLoader.java#FUNCTION:DataLoader.parseRow",
            "repo://AbanobEssam19/test/Soft-Computing/src/main/java/fcai/sclibrary/usecases/EgyptHousingPricesPrediction/Dataset/ColumnType.java#FILE:ColumnType.java",
            "repo://AbanobEssam19/test/Soft-Computing/src/main/java/fcai/sclibrary/usecases/EgyptHousingPricesPrediction/Dataset/ColumnType.java#CLASS:ColumnType",
            "repo://AbanobEssam19/test/Soft-Computing/src/main/java/fcai/sclibrary/usecases/EgyptHousingPricesPrediction/Dataset/RawDataset.java#FILE:RawDataset.java",
            "repo://AbanobEssam19/test/Soft-Computing/src/main/java/fcai/sclibrary/usecases/EgyptHousingPricesPrediction/Dataset/RawDataset.java#CLASS:RawDataset",
            "repo://AbanobEssam19/test/Soft-Computing/src/main/java/fcai/sclibrary/usecases/EgyptHousingPricesPrediction/Dataset/DataRow.java#FILE:DataRow.java",
            "repo://AbanobEssam19/test/Soft-Computing/src/main/java/fcai/sclibrary/usecases/EgyptHousingPricesPrediction/Dataset/DataRow.java#CLASS:DataRow",
            "repo://AbanobEssam19/test/Soft-Computing/src/main/java/fcai/sclibrary/usecases/EgyptHousingPricesPrediction/Dataset/DataLoader.java#FUNCTION:DataLoader.isHeaderRow"
        ],
        "grading_notes": "DataLoader parses CSV files with schema-driven column type detection, header auto-detection, and structured data storage"
    },
    {
        "question": "data preprocessing normalization min-max scaling log-transform",
        "ground_truth_uris": [
            "repo://AbanobEssam19/test/Soft-Computing/src/main/java/fcai/sclibrary/usecases/EgyptHousingPricesPrediction/Preprocessing/Preprocessor.java#FILE:Preprocessor.java",
            "repo://AbanobEssam19/test/Soft-Computing/src/main/java/fcai/sclibrary/usecases/EgyptHousingPricesPrediction/Preprocessing/Preprocessor.java#CLASS:Preprocessor",
            "repo://AbanobEssam19/test/Soft-Computing/src/main/java/fcai/sclibrary/usecases/EgyptHousingPricesPrediction/Preprocessing/Preprocessor.java#FUNCTION:Preprocessor.fit",
            "repo://AbanobEssam19/test/Soft-Computing/src/main/java/fcai/sclibrary/usecases/EgyptHousingPricesPrediction/Preprocessing/Preprocessor.java#FUNCTION:Preprocessor.transform",
            "repo://AbanobEssam19/test/Soft-Computing/src/main/java/fcai/sclibrary/usecases/EgyptHousingPricesPrediction/Preprocessing/Preprocessor.java#FUNCTION:Preprocessor.deNormalization",
            "repo://AbanobEssam19/test/Soft-Computing/src/main/java/fcai/sclibrary/usecases/EgyptHousingPricesPrediction/Preprocessing/PreprocessingState.java#FILE:PreprocessingState.java",
            "repo://AbanobEssam19/test/Soft-Computing/src/main/java/fcai/sclibrary/usecases/EgyptHousingPricesPrediction/Preprocessing/PreprocessingState.java#CLASS:PreprocessingState",
            "repo://AbanobEssam19/test#CLUSTER:0"
        ],
        "grading_notes": "Preprocessing applies min-max normalization to [0,1] range, log-transform to price labels, and stores state for denormalization"
    },
    {
        "question": "train test split shuffling and tensor conversion for housing prediction",
        "ground_truth_uris": [
            "repo://AbanobEssam19/test/Soft-Computing/src/main/java/fcai/sclibrary/usecases/EgyptHousingPricesPrediction/Preprocessing/Split.java#FILE:Split.java",
            "repo://AbanobEssam19/test/Soft-Computing/src/main/java/fcai/sclibrary/usecases/EgyptHousingPricesPrediction/Preprocessing/Split.java#CLASS:Split",
            "repo://AbanobEssam19/test/Soft-Computing/src/main/java/fcai/sclibrary/usecases/EgyptHousingPricesPrediction/Preprocessing/Split.java#FUNCTION:Split.trainTestSplit",
            "repo://AbanobEssam19/test/Soft-Computing/src/main/java/fcai/sclibrary/usecases/EgyptHousingPricesPrediction/Preprocessing/ProcessedDataset.java#FILE:ProcessedDataset.java",
            "repo://AbanobEssam19/test/Soft-Computing/src/main/java/fcai/sclibrary/usecases/EgyptHousingPricesPrediction/Preprocessing/ProcessedDataset.java#CLASS:ProcessedDataset",
            "repo://AbanobEssam19/test/Soft-Computing/src/main/java/fcai/sclibrary/nn/core/Tensor.java#FILE:Tensor.java",
            "repo://AbanobEssam19/test/Soft-Computing/src/main/java/fcai/sclibrary/nn/core/Tensor.java#CLASS:Tensor",
            "repo://AbanobEssam19/test#CLUSTER:2",
            "repo://AbanobEssam19/test#CLUSTER:3"
        ],
        "grading_notes": "Train-test split performs seeded shuffle, index-based partitioning, and converts data to Tensor format for neural network training"
    },
    {
        "question": "end-to-end housing price prediction pipeline network architecture evaluation",
        "ground_truth_uris": [
            "repo://AbanobEssam19/test/Soft-Computing/src/main/java/fcai/sclibrary/usecases/EgyptHousingPricesPrediction/Main.java#FILE:Main.java",
            "repo://AbanobEssam19/test/Soft-Computing/src/main/java/fcai/sclibrary/usecases/EgyptHousingPricesPrediction/Main.java#CLASS:Main",
            "repo://AbanobEssam19/test/Soft-Computing/src/main/java/fcai/sclibrary/usecases/EgyptHousingPricesPrediction/Main.java#FUNCTION:Main.main",
            "repo://AbanobEssam19/test/Soft-Computing/src/main/java/fcai/sclibrary/usecases/EgyptHousingPricesPrediction/Main.java#FUNCTION:Main.mseDenormalized",
            "repo://AbanobEssam19/test/Soft-Computing/src/main/java/fcai/sclibrary/usecases/EgyptHousingPricesPrediction/Main.java#FUNCTION:Main.maeDenormalized",
            "repo://AbanobEssam19/test/Soft-Computing/src/main/java/fcai/sclibrary/usecases/EgyptHousingPricesPrediction/Main.java#FUNCTION:Main.runPredictionMenu",
            "repo://AbanobEssam19/test/Soft-Computing/src/main/java/fcai/sclibrary/usecases/EgyptHousingPricesPrediction/Main.java#FUNCTION:Main.denormalizePrice",
            "repo://AbanobEssam19/test/Soft-Computing/src/main/java/fcai/sclibrary/nn/core/NeuralNetwork.java#FILE:NeuralNetwork.java",
            "repo://AbanobEssam19/test/Soft-Computing/src/main/java/fcai/sclibrary/nn/core/NeuralNetwork.java#CLASS:NeuralNetwork",
            "repo://AbanobEssam19/test/Soft-Computing/src/main/java/fcai/sclibrary/nn/layers/DenseLayer.java#FILE:DenseLayer.java",
            "repo://AbanobEssam19/test/Soft-Computing/src/main/java/fcai/sclibrary/nn/layers/DenseLayer.java#CLASS:DenseLayer",
            "repo://AbanobEssam19/test#CLUSTER:0",
            "repo://AbanobEssam19/test#CLUSTER:11",
            "repo://AbanobEssam19/test#CLUSTER:12"
        ],
        "grading_notes": "End-to-end pipeline loads CSV data, preprocesses features, builds 16→8→1 network with ReLU/Sigmoid, trains, evaluates MSE/MAE in EGP, and provides interactive prediction CLI"
    },
    {
        "question": "project use case purpose application domain functionality",
        "ground_truth_uris": [
            "repo://AbanobEssam19/test/Soft-Computing/src/main/java/fcai/sclibrary/usecases/EgyptHousingPricesPrediction/Main.java#FILE:Main.java",
            "repo://AbanobEssam19/test/Soft-Computing/src/main/java/fcai/sclibrary/usecases/EgyptHousingPricesPrediction/Main.java#CLASS:Main",
            "repo://AbanobEssam19/test/Soft-Computing/src/main/java/fcai/sclibrary/usecases/EgyptHousingPricesPrediction/Main.java#FUNCTION:Main.main",
            "repo://AbanobEssam19/test/Soft-Computing/src/main/java/fcai/sclibrary/nn/core/NeuralNetwork.java#FILE:NeuralNetwork.java",
            "repo://AbanobEssam19/test/Soft-Computing/src/main/java/fcai/sclibrary/nn/core/NeuralNetwork.java#CLASS:NeuralNetwork",
            "repo://AbanobEssam19/test/Soft-Computing/src/main/java/fcai/sclibrary/usecases/EgyptHousingPricesPrediction/Dataset/DataLoader.java#FILE:DataLoader.java",
            "repo://AbanobEssam19/test/Soft-Computing/src/main/java/fcai/sclibrary/usecases/EgyptHousingPricesPrediction/Dataset/DataLoader.java#CLASS:DataLoader",
            "repo://AbanobEssam19/test/Soft-Computing/src/main/java/fcai/sclibrary/usecases/EgyptHousingPricesPrediction/Preprocessing/Preprocessor.java#FILE:Preprocessor.java",
            "repo://AbanobEssam19/test/Soft-Computing/src/main/java/fcai/sclibrary/usecases/EgyptHousingPricesPrediction/Preprocessing/Preprocessor.java#CLASS:Preprocessor",
            "repo://AbanobEssam19/test#CLUSTER:0",
            "repo://AbanobEssam19/test#CLUSTER:11",
            "repo://AbanobEssam19/test#CLUSTER:12"
        ],
        "grading_notes": "Project is a neural network library for Egypt housing price prediction, implementing data loading, preprocessing, training, and evaluation functionality"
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

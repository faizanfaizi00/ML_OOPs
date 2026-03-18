from abc import ABC, abstractmethod


class ModelConfig:
    """
    Stores configuration settings for a model.
    Demonstrates instance attributes and a magic method (__repr__).
    """

    def __init__(self, model_name, learning_rate=0.01, epochs=10):
        # Instance attributes
        self.model_name = model_name
        self.learning_rate = learning_rate
        self.epochs = epochs

    def __repr__(self):
        """
        Magic method used to display configuration information.
        """
        return f"[Config] {self.model_name} | lr={self.learning_rate} | epochs={self.epochs}"


class BaseModel(ABC):
    """
    Abstract base class for all models.
    Demonstrates abstraction and a class attribute.
    """

    model_count = 0  # Class attribute (shared across all models)

    def __init__(self, config: ModelConfig):
        """
        Composition: BaseModel HAS-A ModelConfig object.
        """
        self.config = config
        BaseModel.model_count += 1

    @abstractmethod
    def train(self, data):
        """Train the model on the provided data."""
        pass

    @abstractmethod
    def evaluate(self, data):
        """Evaluate the model on the provided data."""
        pass


class LinearRegressionModel(BaseModel):
    """
    Concrete model that inherits from BaseModel.
    Demonstrates single inheritance and method overriding.
    """

    def __init__(self, learning_rate=0.01, epochs=10):
        # Create config object
        config = ModelConfig("LinearRegression", learning_rate, epochs)

        # super() calls parent constructor
        super().__init__(config)

    def train(self, data):
        """Simulate training a linear regression model."""
        print(f"--- Training {self.config.model_name} ---")
        print(
            f"{self.config.model_name}: Training on {len(data)} samples "
            f"for {self.config.epochs} epochs (lr={self.config.learning_rate})"
        )

    def evaluate(self, data):
        """Simulate evaluating the model."""
        print(f"{self.config.model_name}: Evaluation MSE = 0.042\n")


class NeuralNetworkModel(BaseModel):
    """
    Another concrete model that inherits from BaseModel.
    Demonstrates additional attributes (layers).
    """

    def __init__(self, layers, learning_rate=0.001, epochs=20):
        config = ModelConfig("NeuralNetwork", learning_rate, epochs)

        # Call parent constructor using super()
        super().__init__(config)

        # Additional instance attribute
        self.layers = layers

    def train(self, data):
        """Simulate training a neural network."""
        print(f"--- Training {self.config.model_name} ---")
        print(
            f"{self.config.model_name} {self.layers}: Training on {len(data)} samples "
            f"for {self.config.epochs} epochs (lr={self.config.learning_rate})"
        )

    def evaluate(self, data):
        """Simulate evaluating the neural network."""
        print(f"{self.config.model_name}: Evaluation Accuracy = 91.5%\n")


class DataLoader:
    """
    Independent class that stores a dataset.
    Demonstrates aggregation when used by Trainer.
    """

    def __init__(self, dataset):
        self.dataset = dataset

    def get_data(self):
        """Return dataset."""
        return self.dataset


class Trainer:
    """
    Controls the training pipeline.
    Demonstrates polymorphism.
    """

    def __init__(self, model: BaseModel, loader: DataLoader):
        # Aggregation: Trainer USES DataLoader externally
        self.model = model
        self.loader = loader

    def run(self):
        """
        Run training pipeline.
        Works with any BaseModel (polymorphism).
        """
        data = self.loader.get_data()

        self.model.train(data)
        self.model.evaluate(data)


# ----------------------------
# Main Program
# ----------------------------



    # Create models
lr_model = LinearRegressionModel()
nn_model = NeuralNetworkModel([64, 32, 1])

# Print configs
print(lr_model.config)
print(nn_model.config)

# Show how many models were created
print(f"\nModels created: {BaseModel.model_count}\n")

# Create dataset
loader = DataLoader([1, 2, 3, 4, 5])

# Train models using Trainer
trainer1 = Trainer(lr_model, loader)
trainer1.run()

trainer2 = Trainer(nn_model, loader)
trainer2.run()
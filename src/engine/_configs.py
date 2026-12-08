import os
from pathlib import Path
from typing import Literal, Optional, Dict, Tuple, Any
import yaml
import torch.nn as nn
from  torch.cuda import is_available
from pydantic import BaseModel, Field, field_validator, model_validator

ROOT_DIR = Path(__file__).resolve().parent.parent
DEVICE = "cuda" if is_available() else "cpu"

class PreprocessingConfig(BaseModel):
    samples_dir: str = Field(description="Dataset dir.")
    cache_dir: Optional[str] = Field(description="Cache dir")
    debug_save_pmfs_as_img: bool = Field(default=False,
                                        description= "Saves the processed pmf`s as images for a fast validation of the data.")
    # fine_tune_or_train_cnn: bool = Field(default=False,
    #                                     description= """Set to True when fine-tuning the CNN backbone end-to-end (raw inputs required).
    #                                                     Set to False when training only the classification model on frozen feature maps.
    #                                                     If True, saves the PMF (raw inputs) to disk instead of extracted feature maps.""")


    @field_validator("samples_dir")
    @classmethod
    def validate_samples_dir(cls, value: str) -> str:
        path = ROOT_DIR / value if not os.path.isabs(value) else Path(value)
        if not path.exists():
            raise ValueError(f"Diretório de amostras não encontrado: {path}")
        return str(path)

class TrainingSetup(BaseModel):
    max_epochs: int = Field(default=500, gt=0,
                            description= "Maximum number of Epochs")
    learning_rate: float = Field(default=1e-4, gt=0.0, le=1.0,
                                description= "The learning rate of the model. Value is defined by the WandB sweep. Default is only used for debug purposes.")
    learning_rate_patience: int = Field(default=None, ge=0,
                                        description= "Number of Epochs before reducing the learning rate after reaching a plateau.")
    early_stopping_patience: Optional[int] = Field(default=10,
                                                    description= "Number of Epochs before early stopping the training after reaching a plateau")
    loss_function: Literal["cross_entropy", "mse", "lsf"] = Field(description= "The cost function used on training")

    @model_validator(mode="after")
    def compute_early_stopping(self):
        if self.early_stopping_patience is None:
            self.early_stopping_patience = 2 * self.learning_rate_patience + 1
        return self

    def get_loss_module(self) -> nn.Module:
        from .losses import LSFLoss
        available_losses = {
                            "cross_entropy": nn.CrossEntropyLoss,
                            "mse": nn.MSELoss,
                            "lsf": LSFLoss
                            }
        return available_losses[self.loss_function]()

class ExperimentConfig(BaseModel):
    analyte: Literal[
                    "alkalinity",
                    "bisulfite",
                    "chloride",
                    "sulfate",
                    "phosphate",
                    "iron2",
                    "iron3",
                    "ph",
                    "redox"
                    ] = Field(description="The analyte.")

    task: Literal["classification", "regression", "LSF"]= Field(description="The task.")

    use_torchvision_model: bool = Field(description="Use a base model from torchvision. If false, will use a MABID pretrained model.")

    torchvision_model_pretrained: bool = Field(description="Use the weights from the original model or train from scratch.")

    classifier_model: Optional[Literal["DynamicClassifier",
                              "DynamicClassifierv2",
                              "DynamicClassifierv3",
                              "SqueezeNetClassifier",
                              "VGGClassifier"
                            ]] = Field(default=None,
                                        description="The classifier architecture used for predicting the device.")

    regressor_model: Optional[Literal["DynamicRegressor",
                             "DynamicRegressorv2",
                             "DynamicRegressorv3",
                             "SqueezeNetRegressor",
                             "VGGRegressor"
                            ]]= Field(default=None,
                                        description="The regressor architecture used for predict analyte`s concentration.")

    feature_extractor: Literal["squeezenet",
                               "vgg11",
                               "vgg11_bn",
                               "vgg16",
                               "vgg16_bn",
                               "vgg19",
                               "resnet18",
                               "resnet50"
                            ] = Field(description="The architecture used for extracting features from input images. The CNN module.")

    fine_tune_or_train_cnn: bool = Field(description= "Indicates if the CNN module used for extract features maps will be fine-tuned or not")

    return_node: Optional[str] = Field(default=None,
                                        description="The node from the CNN model used for colecting the feature maps. Set to none to use the last CNN block.")

    processing_device: Literal["cpu", "cuda"] = Field(default="cpu",
                                                    description= "The processing device used for training a model (cuda or cpu)")

    # Sub-configs
    preprocessing: PreprocessingConfig
    model: TrainingSetup

    # Sweep parameters (WandB)
    batch_size: int = Field(default=32, gt=0,
                            description= "Batch size. Value is defined by the WandB sweep. Default is only used for debug purposes.")
    gradient_clip: float = Field(default=0.5, ge=0.0,
                                description= "Gradient Clip. Value is defined by the WandB sweep. Default is only used for debug purposes.")

    @classmethod
    def from_yaml(cls, settings_filename: str = "settings.yaml") -> "ExperimentConfig":
        settings_path = ROOT_DIR / settings_filename
        if not settings_path.exists():
            raise FileNotFoundError(f"Arquivo não encontrado: {settings_path}")

        with open(settings_path, "r", encoding="utf-8") as f:
            raw_settings = yaml.load(f, Loader=yaml.FullLoader)

        # Maping and final structure
        analyte = raw_settings["analyte"]
        cache_dir = ROOT_DIR / "cache_dir" / analyte

        merged = {
                "analyte": analyte,
                "task": raw_settings.get("task"),
                "classifier_model": raw_settings.get("classifier_model"),
                "regressor_model": raw_settings.get("regressor_model"),
                "use_torchvision_model": raw_settings.get("feature_extraction").get("use_torchvision_model"),
                "torchvision_model_pretrained": raw_settings.get("feature_extraction").get("torchvision_model_pretrained"),
                "feature_extractor": raw_settings.get("feature_extraction").get("feature_extractor", "squeezenet"),
                "fine_tune_or_train_cnn": raw_settings.get("feature_extraction").get("fine_tune_or_train_cnn", False),
                "return_node": raw_settings.get("feature_extraction").get("return_node"),
                "preprocessing": {
                    "samples_dir": raw_settings.get("samples_dir"),
                    "cache_dir": str(cache_dir),
                    "debug_save_pmfs_as_img": raw_settings.get("debug_save_pmfs_as_img", False),
                                },
                "model": raw_settings.get("model", {}),
                "processing_device": DEVICE
                }

        return cls.model_validate(merged)

    def update_from_wandb(self, wandb_configs: Dict[str, Any]) -> "ExperimentConfig":
        """Updates WandB`s hyperparemeters in runtine ."""
        current_data = self.model_dump()

        for key, value in wandb_configs.items():
            if key in current_data:
                current_data[key] = value
            elif key in current_data["model"]:
                current_data["model"][key] = value

        # Forces the recalculation of the learning rate patience if the sweep changed its value.
        if "learning_rate_patience" in wandb_configs and "early_stopping_patience" not in wandb_configs:
            current_data["model"]["early_stopping_patience"] = None

        return ExperimentConfig.model_validate(current_data)

    def get_classifier_architecture(self) -> Tuple[str, bool]:
        # Lazy initialization
        from .models import DynamicClassifier, DynamicClassifierv2, DynamicClassifierv3, SqueezeNetClassifier, VGGClassifier

        mapping = {
            "DynamicClassifier": {"model": DynamicClassifier, "requires_flatten": True},
            "DynamicClassifierv2": {"model": DynamicClassifierv2, "requires_flatten": True},
            "DynamicClassifierv3": {"model": DynamicClassifierv3, "requires_flatten": True},
            "SqueezeNetClassifier": {"model": SqueezeNetClassifier, "requires_flatten": False},
            "VGGClassifier": {"model" : VGGClassifier, "requires_flatten": True},
        }
        chosen = mapping[self.classifier_model]
        return (chosen["model"], chosen["requires_flatten"])

    def get_regressor_architecture(self):
        # Lazy initialization
        from .models import DynamicRegressor, DynamicRegressorv2, DynamicRegressorv3, SqueezeNetRegressor, VGGRegressor

        mapping = {
                    "DynamicRegressor": {"model": DynamicRegressor, "requires_flatten": True},
                    "DynamicRegressorv2": {"model": DynamicRegressorv2, "requires_flatten": True},
                    "DynamicRegressorv3": {"model": DynamicRegressorv3, "requires_flatten": True},
                    "SqueezeNetRegressor": {"model": SqueezeNetRegressor, "requires_flatten": False},
                    "VGGRegressor": {"model" : VGGRegressor, "requires_flatten": True},
                }
        chosen = mapping[self.regressor_model]
        return (chosen["model"], chosen["requires_flatten"])

    # validates the config setup.
    @model_validator(mode="after")
    def validate_experiment_consistency(self) -> "ExperimentConfig":
        # 1. Task vs architectures
        if self.task == "classification" and self.classifier_model is None:
            raise ValueError("For task = 'classification', 'classifier_model' must be defined.")

        if self.task == "regression" and self.regressor_model is None:
            raise ValueError("For task = 'regression', 'regressor_model' must be defined.")

        if self.task == "LSF":
            if self.classifier_model is None or self.regressor_model is None:
                raise ValueError(
                    "For task = 'LSF', both 'classifier_model' and 'regressor_model' must be defined."
                )
            if not self.fine_tune_or_train_cnn:
                raise ValueError(
                    "For task = 'LSF', 'fine_tune_or_train_cnn' must be True for optimze the CNN latent space."
                )

        # 2. Task vs loss
        expected_loss = {
            "classification": "cross_entropy",
            "regression": "mse",
            "LSF": "lsf",
        }
        if self.model.loss_function != expected_loss[self.task]:
            raise ValueError(
                f"Incompatible loss function: task='{self.task}' expects loss_function='{expected_loss[self.task]}', "
                f"but got '{self.model.loss_function}'."
            )

        # 3. Allowed Backbone when using MABID`s model (use_torchvision_model=False)
        if not self.use_torchvision_model and self.feature_extractor not in {"squeezenet", "vgg11"}:
            raise ValueError(
                f"When use_torchvision_model=False (MABID), 'feature_extractor' only accepts "
                f"'squeezenet' or 'vgg11' (got: '{self.feature_extractor}')."
            )

        return self

class DatasetMetadata(BaseModel):
    num_classes: int
    num_samples: int
    in_channels: int
    height: int
    width: int
    datatype: str
    min: float
    max: float
    mean: float
    median: float
    std: float
    mad: float

    @classmethod
    def from_yaml(cls, *filenames: str) -> "DatasetMetadata":
        merged_data = {}
        for filename in filenames:
            path = ROOT_DIR / ".." / "processed_dataset" / filename
            with open(path, "r", encoding="utf-8") as f:
                data = yaml.load(f, Loader=yaml.FullLoader) or {}
                merged_data.update(data)
        return cls.model_validate(merged_data)
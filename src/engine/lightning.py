import torch, os, yaml
from torch.optim import SGD, Adam
from torch.optim.lr_scheduler import ReduceLROnPlateau
from pytorch_lightning import LightningDataModule, LightningModule
from torch.utils.data import random_split, DataLoader, TensorDataset
from torch import Generator
from torch.nn import ModuleDict
from torchmetrics import Accuracy, F1Score, Precision, Recall, MeanAbsoluteError, MeanAbsolutePercentageError, MeanSquaredError, MetricCollection
from typing import Any, Dict, List, Tuple, Optional
from .models import *
from math import ceil
from MABIDs import chemical_analysis as ca
import numpy as np
import matplotlib
matplotlib.use("Agg")  # renders plots only in memory
import matplotlib.pyplot as plt
import wandb
from sklearn.metrics import confusion_matrix, ConfusionMatrixDisplay
from tqdm import tqdm
from ._configs import *

try:
    with open(os.path.join(os.path.dirname(__file__), "..", "cellphone_devices.yaml"), "r") as f:
        cellphone_devices = yaml.load(f, Loader=yaml.FullLoader)
except:
    cellphone_devices = {} # Lazy Initialization

_SEED = 42

class Preprocessing():
    def __init__(self, analyte: str, samples_dir: str, cache_dir: str, cellphone_devices: Dict[str, Dict[str, int]], use_torchvision_model: bool, torchvision_model_pretrained: bool, feature_extractor_backbone: str, processing_device: str = "cpu", return_node: Optional[str] = None, debug_save_pmfs_as_img: Optional[bool] = False, save_raw_pmfs: Optional[bool] = False):
        self.analyte = analyte
        self.samples_dir = samples_dir
        self.cache_dir = cache_dir
        self.cellphone_devices = cellphone_devices
        self.save_path = os.path.join(os.path.dirname(__file__), "..")
        self.debug_save_pmfs_as_img = debug_save_pmfs_as_img
        self.save_raw_pmfs = save_raw_pmfs  # If fine-tuning / training a cnn model, raw inputs are required. Therefore, the pmfs are saved rather than the feature maps.
        self._processing_device = processing_device
        self._fe_configs = {
            "analyte": self.analyte,
            "use_torchvision_model": use_torchvision_model,
            "torchvision_model_pretrained": torchvision_model_pretrained,
            "feature_extractor_backbone": feature_extractor_backbone,
            "freeze_cnn_weights": True,
            "return_node": return_node,
            "processing_device": self._processing_device
        }
        self.feature_extractor = None  # Lazy init the feature extractor.

    def _lazy_init_feature_extractor(self, sample_tensor: torch.Tensor):
        """Discovers the in channel from a real sample (B, C, H, W)."""
        in_channels = sample_tensor.shape[1]
        self.feature_extractor = FeatureExtractor(**self._fe_configs, in_channels=in_channels)
        self.feature_extractor.eval()

    def _compute_stats(self, processed_samples: ca.ProcessedSampleDataset) -> dict[str, float]:
        len_dataset = len(processed_samples)
        # ~60% ~20% ~20%.
        n_train = ceil(0.6 * len_dataset)
        n_val = ceil(0.2 * len_dataset)
        n_test = len_dataset - n_train - n_val

        train_set, _, _ = random_split(processed_samples, [n_train, n_val, n_test], generator=Generator().manual_seed(_SEED),)

        train_values = np.array([sample.sample.get("correctedTheoreticalValue") for sample in train_set if sample.sample.get("correctedTheoreticalValue") is not None], dtype=np.float32,)

        return {
            "min": float(np.min(train_values)),
            "max": float(np.max(train_values)),
            "mean": float(np.mean(train_values)),
            "median": float(np.median(train_values)),
            "std": float(np.std(train_values)),
            "mad": float(np.median(np.abs(train_values - float(np.median(train_values))))),
        }

    def prepare_samples_dataset(self):
        processed_samples, reduction_level = self.process_samples()

        self.feature_extraction(processed_samples, reduction_level, self.debug_save_pmfs_as_img)

    def process_samples(self):
        preprocessing = {
                    "alkalinity":{"dataset": ca.alkalinity.AlkalinitySampleDataset, "processed_dataset": ca.alkalinity.ProcessedAlkalinitySampleDataset, "reduction_level": 0.05},
                    "chloride": {"dataset": ca.chloride.ChlorideSampleDataset, "processed_dataset": ca.chloride.ProcessedChlorideSampleDataset, "reduction_level": 0.10},
                    "sulfate": {"dataset": ca.sulfate.SulfateSampleDataset, "processed_dataset": ca.sulfate.ProcessedSulfateSampleDataset, "reduction_level": 0.10},
                    "phosphate": {"dataset": ca.phosphate.PhosphateSampleDataset, "processed_dataset": ca.phosphate.ProcessedPhosphateSampleDataset, "reduction_level": 0.10},
                    "bisulfite": {"dataset": ca.bisulfite2d.Bisulfite2DSampleDataset, "processed_dataset": ca.bisulfite2d.ProcessedBisulfite2DSampleDataset, "reduction_level": 0.10},
                    "iron2": {"dataset": ca.iron2.Iron2SampleDataset, "processed_dataset": ca.iron2.ProcessedIron2SampleDataset, "reduction_level": 0.10},
                    "iron3": {"dataset": ca.iron3.Iron3SampleDataset, "processed_dataset": ca.iron3.ProcessedIron3SampleDataset, "reduction_level": 0.10},
                    "ph": {"dataset": ca.ph.PhSampleDataset, "processed_dataset": ca.ph.ProcessedPhSampleDataset, "reduction_level": 0.10},
                    "redox": {"dataset": ca.redox.RedoxSampleDataset, "processed_dataset": ca.redox.ProcessedRedoxSampleDataset, "reduction_level": 0.10},
                    }

        pca_paths = {
                    "bisulfite": ca.bisulfite2d.PCA_STATS,
                    "chloride": ca.chloride.PCA_STATS,
                    "iron2": ca.iron2.PCA_STATS,
                    "iron3": ca.iron3.PCA_STATS,
                    "phosphate": ca.phosphate.PCA_STATS,
                }

        sample_dataset = preprocessing[self.analyte]["dataset"]
        processed_dataset = preprocessing[self.analyte]["processed_dataset"]
        reduction_level = preprocessing[self.analyte]["reduction_level"]

        # samples preprocessing
        samples = sample_dataset(
                                base_dirs = self.samples_dir,
                                progress_bar = True,
                                skip_blank_samples = True,
                                skip_incomplete_samples = True,
                                skip_inference_sample= True,
                                skip_training_sample = False,
                                verbose = True
            )
        if self.analyte in pca_paths: # does have PCA
            with np.load(pca_paths[self.analyte]) as pca_data:
                lab_mean = pca_data["lab_mean"]
                lab_sorted_eigenvectors = pca_data["lab_sorted_eigenvectors"]

            processed_samples = processed_dataset(
                    dataset = samples,
                    cache_dir = self.cache_dir,
                    num_augmented_samples = 0,
                    progress_bar = True,
                    transform = None,
                    lab_mean= lab_mean,
                    lab_sorted_eigenvectors = lab_sorted_eigenvectors)

        else: # doenst have PCA
            processed_samples = processed_dataset(
                dataset = samples,
                cache_dir = self.cache_dir,
                num_augmented_samples = 0,
                progress_bar = True,
                transform = None, )

        assert len(samples) == len(processed_samples), "samples and processed samples missmatch size"

        return processed_samples, reduction_level

    def feature_extraction(self, processed_samples, reduction_level, debug_save_pmfs_as_img):
        if debug_save_pmfs_as_img:
            pmfs_as_img = {"original_pmf": [],
                                "roi_pmf": [],
                        "resized_roi_pmf": []}
        # Gets the cellphone labes and saves.
        processed_sample = processed_samples
        current_samples_devices = sorted({i.sample.get("device")["model"].lower() for i in processed_samples})
        self.cellphone_devices[self.analyte] = {model: idx for idx, model in enumerate(current_samples_devices, start=0)}
        devices_yaml_path = os.path.join(os.path.dirname(__file__), "..", "cellphone_devices.yaml")
        with open(devices_yaml_path, "w", encoding="utf-8") as f:
            yaml.dump(self.cellphone_devices, f, sort_keys=False, allow_unicode=True)

        # Computes statistical values from training samples.
        stats = self._compute_stats(processed_samples)
        # Computes the ROI based on the reduction level of each analyte.
        print("computing the calibrated PMF ROI")
        input_roi, input_range = processed_samples.compute_calibrated_pmf_roi(reduction_level)
        in_x, out_x, in_y, out_y = input_roi[0][0], input_roi[0][1], input_roi[1][0], input_roi[1][1]
        # Extract features with selected backbone.
        features = []
        labels = []
        concentration = []
        shape = None
        num_classes = len(current_samples_devices)
        for processed_sample in tqdm(processed_samples, desc = 'extracting features'):
            # Process the input X (pmf).
            original_pmf = processed_sample.calibrated_pmf
            roi_pmf = original_pmf[in_x:out_x, in_y:out_y]
            pmf_tensor = torch.tensor(roi_pmf, dtype=torch.float32)
            #TODO adaptar o resize do chemical analysis
            #TODO definir input size como variavel a ser informada, dependendo do modelo neural
            pmf_tensor_resized = torch.nn.functional.interpolate(pmf_tensor.unsqueeze(0).unsqueeze(0), size=(511, 511), mode='bilinear', align_corners=False).to(self._processing_device)
            # Saves the extracted feature maps instead of the PMF (raw inputs) or ...
            if not self.save_raw_pmfs:
                # Lazy init the feature extractor with the first sample.
                if self.feature_extractor is None:
                    self._lazy_init_feature_extractor(pmf_tensor_resized)
                # Extract the features.
                with torch.no_grad():
                    extracted = self.feature_extractor(pmf_tensor_resized.squeeze(0))
                    feature_tensor = extracted.get("feature") if isinstance(extracted, dict) else extracted
                    processed_item = feature_tensor.squeeze(0).detach().cpu().numpy()
                metadata_datatype = "preprocessed_pmf_feature_maps"
            # ... saves the PMF (raw inputs) instead of extracted feature maps.
            else:
                processed_item = pmf_tensor_resized.squeeze(0).cpu().numpy()
                metadata_datatype = "preprocessed_pmf_raw_data"

            features.append(processed_item)
            data_shape = processed_item.shape
            # Process the output y...
            # ... for classification
            sample_device = processed_sample.sample.get("device")["model"].lower()
            sample_device_idx = self.cellphone_devices[f"{self.analyte}"].get(sample_device)
            labels.append(sample_device_idx)
            # ... for regression
            analyte_concentration = processed_sample.sample.get("correctedTheoreticalValue")
            concentration.append(analyte_concentration)
            # Assures samples have same shape.
            if shape != None:
                assert shape == data_shape
            else:
                shape = data_shape
            if debug_save_pmfs_as_img:
                pmfs_as_img["original_pmf"].append(original_pmf)
                pmfs_as_img["roi_pmf"].append(roi_pmf)
                pmfs_as_img["resized_roi_pmf"].append(pmf_tensor_resized.squeeze().to("cpu"))

        # Saves the processed data as memmaps.
        save_path = os.path.join(os.path.dirname(__file__), "..", "..", "processed_dataset")
        os.makedirs(save_path, exist_ok=True)
        x_save_path = os.path.join(save_path, f"{self.analyte}_processed_samples.dat")
        y_classes_save_path = os.path.join(save_path, f"{self.analyte}_labels.dat")
        y_concentration_save_path = os.path.join(save_path, f"{self.analyte}_concentrations.dat")
        N, C, H, W = len(processed_samples), data_shape[-3], data_shape[-2], data_shape[-1]
        x_memmap = np.memmap(x_save_path, dtype = np.float32, mode = 'w+', shape = (N, C, H, W))
        y_labels_memmap = np.memmap(y_classes_save_path, dtype = np.int64, mode = 'w+', shape = (N))
        y_concentration_memmap = np.memmap(y_concentration_save_path, dtype = np.float32, mode = 'w+', shape = (N))
        # Write data on memmap obj.
        for i in tqdm(range(N), desc= 'saving data'):
            x_memmap[i] = features[i]
            y_labels_memmap[i] = labels[i]
            y_concentration_memmap[i] = concentration[i]

        x_memmap.flush()
        y_labels_memmap.flush()
        y_concentration_memmap.flush()

        # Saves data metadata (num classes, num samples, num feature maps (channels), height, width).
        with open(os.path.join(save_path, f"{self.analyte}_metadata.yaml"), "w", encoding="utf-8") as f:
            data = {
                    "num_classes": num_classes,
                    "num_samples": N,
                    "in_channels": C,
                    "height": H,
                    "width": W,
                    "datatype": metadata_datatype,
                }

            yaml.dump(data, f, sort_keys=False, allow_unicode=True)

        # Saves data stats (min, max, mean, median, std, mad).
        with open(os.path.join(save_path, f"{self.analyte}_stats.yaml"), "w", encoding="utf-8") as f:
            data = {
                    "min": stats["min"],
                    "max": stats["max"],
                    "mean": stats["mean"],
                    "median": stats["median"],
                    "std": stats["std"],
                    "mad": stats["mad"],
                }

            yaml.dump(data, f, sort_keys=False, allow_unicode=True)

        # Saves pmfs as image for debuging.
        if debug_save_pmfs_as_img:
            assert (len(pmfs_as_img["original_pmf"]) == len(pmfs_as_img["roi_pmf"])) & (len(pmfs_as_img["original_pmf"]) == len(pmfs_as_img["resized_roi_pmf"])) & (len(pmfs_as_img["roi_pmf"]) == len(pmfs_as_img["resized_roi_pmf"]))

            output_dir = os.path.join(os.path.dirname(__file__), "..", "..", "debug", f"{self.analyte}_pmfs")
            os.makedirs(output_dir, exist_ok=True)
            for i in range(len(pmfs_as_img["original_pmf"])):
                original = pmfs_as_img["original_pmf"][i]
                roi = pmfs_as_img["roi_pmf"][i]
                resized = pmfs_as_img["resized_roi_pmf"][i]

                fig, axes = plt.subplots(1, 3, figsize=(12, 4))

                axes[0].imshow(original, cmap="viridis")
                axes[0].set_title(f"Original ({original.shape[0]} x {original.shape[1]})")
                axes[0].axis("off")

                axes[1].imshow(roi, cmap="viridis")
                axes[1].set_title(f"ROI ({roi.shape[0]} x {roi.shape[1]})")
                axes[1].axis("off")

                axes[2].imshow(resized, cmap="viridis")
                axes[2].set_title(f"Resized ROI ({resized.shape[0]} x {resized.shape[1]})")
                axes[2].axis("off")

                file_path = os.path.join(output_dir, f"pmf_{i}.png")
                plt.savefig(file_path, bbox_inches="tight")

                plt.close(fig)


class Dataset(LightningDataModule):
    def __init__(self, experiment_configs: ExperimentConfig, **kwargs ):
        super().__init__()
        self.analyte = experiment_configs.analyte
        self.experiment_configs = experiment_configs
        self._processing_device = experiment_configs.processing_device

    def prepare_data(self):
        try:
            load_path =  os.path.join(os.path.dirname(__file__), "..", "..", "processed_dataset")
            with open(os.path.join(load_path, f"{self.analyte}_metadata.yaml"), "r") as f:
                metadata = yaml.load(f, Loader=yaml.FullLoader)
            self.num_classes, N, C, H, W = metadata["num_classes"], metadata["num_samples"], metadata["in_channels"], metadata["height"], metadata["width"]
            X = np.memmap(os.path.join(load_path, f"{self.analyte}_processed_samples.dat"), dtype=np.float32, mode='r', shape=(N, C, H, W))
            if self.experiment_configs.task == "classification":
                y_label = np.memmap(os.path.join(load_path, f"{self.analyte}_labels.dat"), dtype=np.int64, mode='r', shape=(N))
            elif self.experiment_configs.task == "regression":
                y_concentration = np.memmap(os.path.join(load_path, f"{self.analyte}_concentrations.dat"), dtype=np.float32, mode='r', shape=(N))
            elif self.experiment_configs.task == "LSF":
                y_label = np.memmap(os.path.join(load_path, f"{self.analyte}_labels.dat"), dtype=np.int64, mode='r', shape=(N))
                y_concentration = np.memmap(os.path.join(load_path, f"{self.analyte}_concentrations.dat"), dtype=np.float32, mode='r', shape=(N))

        except FileNotFoundError:
            import shutil
            analyte = self.experiment_configs.analyte
            samples_dir = self.experiment_configs.preprocessing.samples_dir
            cache_dir = self.experiment_configs.preprocessing.cache_dir
            use_torchvision_model = self.experiment_configs.use_torchvision_model
            torchvision_model_pretrained = self.experiment_configs.torchvision_model_pretrained
            feature_extractor = self.experiment_configs.feature_extractor
            return_node = self.experiment_configs.return_node
            save_raw_pmfs = self.experiment_configs.fine_tune_or_train_cnn
            save_pmf_as_img = self.experiment_configs.preprocessing.debug_save_pmfs_as_img
            # Empty cache dir from previous sweep.
            try:
                if os.path.exists(cache_dir):
                    print("Clearing Cache.")
                    shutil.rmtree(cache_dir)

                os.makedirs(cache_dir, exist_ok=False)

            except OSError as e:
                raise RuntimeError(f"Could not prepare cache directory {cache_dir}") from e

            preprocessing = Preprocessing(
                                          analyte=analyte,
                                          samples_dir=samples_dir,
                                          cache_dir=cache_dir,
                                          cellphone_devices=cellphone_devices,
                                          use_torchvision_model=use_torchvision_model,
                                          torchvision_model_pretrained=torchvision_model_pretrained,
                                          feature_extractor_backbone=feature_extractor,
                                          return_node=return_node,
                                          debug_save_pmfs_as_img=save_pmf_as_img,
                                          save_raw_pmfs=save_raw_pmfs,
                                          processing_device=self._processing_device
                                        )
            preprocessing.prepare_samples_dataset()

            load_path =  os.path.join(os.path.dirname(__file__), "..", "..", "processed_dataset") #torch.load(self.saved_samples_path)
            with open(os.path.join(load_path, f"{self.analyte}_metadata.yaml"), "r") as f:
                metadata = yaml.load(f, Loader=yaml.FullLoader)
            self.num_classes, N, C, H, W = metadata["num_classes"], metadata["num_samples"], metadata["in_channels"], metadata["height"], metadata["width"]
            X = np.memmap(os.path.join(load_path, f"{self.analyte}_processed_samples.dat"), dtype=np.float32, mode='r', shape=(N, C, H, W))
            if self.experiment_configs.task == "classification":
                y_label = np.memmap(os.path.join(load_path, f"{self.analyte}_labels.dat"), dtype=np.int64, mode='r', shape=(N))
            elif self.experiment_configs.task == "regression":
                y_concentration = np.memmap(os.path.join(load_path, f"{self.analyte}_concentrations.dat"), dtype=np.float32, mode='r', shape=(N))
            elif self.experiment_configs.task == "LSF":
                y_label = np.memmap(os.path.join(load_path, f"{self.analyte}_labels.dat"), dtype=np.int64, mode='r', shape=(N))
                y_concentration = np.memmap(os.path.join(load_path, f"{self.analyte}_concentrations.dat"), dtype=np.float32, mode='r', shape=(N))

        sample_extracted_features = torch.from_numpy(X).to(self._processing_device)
        if self.experiment_configs.task == "classification":
            true_class_value = torch.tensor(y_label, dtype=torch.long).to(self._processing_device)
            self.dataset = TensorDataset(sample_extracted_features, true_class_value)
        elif self.experiment_configs.task == "regression":
            true_concentration_value = torch.tensor(y_concentration, dtype=torch.float32).to(self._processing_device)
            self.dataset = TensorDataset(sample_extracted_features, true_concentration_value)
        elif self.experiment_configs.task == "LSF":
            true_class_value = torch.tensor(y_label, dtype=torch.long).to(self._processing_device)
            true_concentration_value = torch.tensor(y_concentration, dtype=torch.float32).to(self._processing_device)
            self.dataset = TensorDataset(sample_extracted_features, true_class_value, true_concentration_value)


    def setup(self, stage:str):
        len_dataset = len(self.dataset)
        # ~60% ~20% ~20%.
        n_train = ceil(0.6*len_dataset)
        n_val = ceil(0.2*len_dataset)
        n_test = len_dataset - n_train - n_val

        train_set, val_set, test_set = random_split(self.dataset, [n_train, n_val, n_test], generator = Generator().manual_seed(_SEED))

        self.dataset_train = train_set
        self.dataset_val = val_set
        self.dataset_test = test_set

    def train_dataloader(self):
        return DataLoader(self.dataset_train, batch_size = self.experiment_configs.batch_size,  shuffle=True, drop_last=True)#, num_workers= 2, pin_memory=True, , persistent_workers=True)

    def val_dataloader(self):
        return DataLoader(self.dataset_val, batch_size = self.experiment_configs.batch_size, shuffle=False)#, num_workers= 2, pin_memory=True, drop_last=False, persistent_workers=True)

    def test_dataloader(self):
        return DataLoader(self.dataset_test, batch_size=1,  shuffle=False)#, num_workers= 2, pin_memory=True, drop_last=False, persistent_workers=True)

class BaseLightningModule(LightningModule):
    def __init__(self, *,  experiment_configs: ExperimentConfig, data_module: Dataset, dataset_metadata: DatasetMetadata, **kwargs: Any):
            super().__init__(**kwargs)
            self.task = experiment_configs.task
            self.criterion = experiment_configs.model.get_loss_module()
            self.learning_rate = experiment_configs.model.learning_rate
            self.learning_rate_patience = experiment_configs.model.learning_rate_patience
            self.early_stopping_patience = experiment_configs.model.early_stopping_patience
            self.fine_tune_or_train_cnn = experiment_configs.fine_tune_or_train_cnn
            self.in_channels = dataset_metadata.in_channels
            self.num_classes = dataset_metadata.num_classes
            self.training_mad = dataset_metadata.mad
            self.training_median = dataset_metadata.median
            self.L, self.b, self.k, self.x0 = 1.0, 1.0, 1.0, 0.0 # 1, 1, 12, 0.5 #L, b, k, x0
            self.experiment_configs = experiment_configs
            self._processing_device = experiment_configs.processing_device

            if self.fine_tune_or_train_cnn:
                self.feature_extractor = FeatureExtractor(
                                                        analyte=experiment_configs.analyte,
                                                        use_torchvision_model=experiment_configs.use_torchvision_model,
                                                        torchvision_model_pretrained=experiment_configs.torchvision_model_pretrained,
                                                        feature_extractor_backbone=experiment_configs.feature_extractor,
                                                        freeze_cnn_weights=False,
                                                        return_node=experiment_configs.return_node,
                                                        in_channels=self.in_channels,
                                                        processing_device=self._processing_device
                                                        )
                # Dummy forward pass to get the input dim.
                with torch.no_grad():
                    dummy_input = torch.zeros(1, 511, 511).to(self._processing_device)
                    dummy_features = self.feature_extractor(dummy_input)
                    # Adaptative pool used in Dynamic MLP. The shape will be collapsed from (B, C, H, W) to (B, C, 1, 1). So the input dim is the C.
                    if experiment_configs.use_torchvision_model:
                        self.in_channels = dummy_features.shape[0] # torchvision models returns (C, H, W)
                    else:
                        self.in_channels = dummy_features.shape[1] # MABIDS models returns (1, C, H, W)
            else:
                self.feature_extractor = torch.nn.Identity()
                self.in_channels = self.in_channels

            if self.task == "classification":
                classifier_cls, _ = experiment_configs.get_classifier_architecture()
                DynamicSequential = type(f"{classifier_cls.__name__}", (torch.nn.Sequential,), {})
                self.model = DynamicSequential(OrderedDict([
                                                            ("classifier", classifier_cls(input_dim=self.in_channels, num_classes=self.num_classes)),
                                                            ("output", ModelOutput(model="classifier")),
                                                            ]))
                self.metrics = ModuleDict({mode_name: MetricCollection({
                                                                        "acc": Accuracy(task="multiclass", num_classes=self.num_classes, average="macro"),
                                                                        "precision": Precision(task="multiclass", num_classes=self.num_classes, average="macro"),
                                                                        "recall": Recall(task="multiclass", num_classes=self.num_classes, average="macro"),
                                                                        "F1-score": F1Score(task="multiclass", num_classes=self.num_classes, average="macro")
                                                                        }) for mode_name in ["Train", "Val", "Test"]})
                assert isinstance(self.criterion, nn.CrossEntropyLoss), "Verify if chosen loss handles the prediction with logits."

            if self.task == "regression":
                regressor_cls, _ = experiment_configs.get_regressor_architecture()
                DynamicSequential = type(f"{regressor_cls.__name__}", (torch.nn.Sequential,), {})
                self.model = torch.nn.Sequential(OrderedDict([
                                                            ("regressor", regressor_cls(input_dim=self.in_channels, output_dim=1)),
                                                            ("normalization", GeneralizedLogistic(L=self.L, b=self.b, k=self.k, x0=self.x0)),
                                                            ("output", ModelOutput(model="regressor", training_median=self.training_median, training_mad=self.training_mad)),
                                                            ]))
                self.metrics = ModuleDict({mode_name: MetricCollection({
                                                                        "MAE": MeanAbsoluteError(),
                                                                        "MAPE": MeanAbsolutePercentageError(),
                                                                        "MSE": MeanSquaredError(),}) for mode_name in ["Train", "Val", "Test"]})

            #TODO corrigir as metricas e verificar como elas serao calculadas no LSF
            if self.task == "LSF":
                assert self.in_channels % 2 == 0, f"The latent space vector must be an even value. Current: {self.in_channels}."

                classifier_cls, _ = experiment_configs.get_classifier_architecture()
                regressor_cls, _ = experiment_configs.get_regressor_architecture()

                DynamicSequentialClassification = type(f"{classifier_cls.__name__}", (torch.nn.Sequential,), {})
                DynamicSequentialRegression = type(f"{regressor_cls.__name__}", (torch.nn.Sequential,), {})
                DynamicSequentialLSF = type(f"LSF({regressor_cls.__name__}_{classifier_cls.__name__})", (torch.nn.Sequential,), {})

                classifier_model = DynamicSequentialClassification(OrderedDict([
                                                                            ("classifier", classifier_cls(input_dim=self.in_channels // 2, num_classes=self.num_classes)),
                                                                            ("output", ModelOutput(model="classifier")),
                                                                            ]))

                regressor_model = DynamicSequentialRegression(OrderedDict([
                                                                        ("regressor", regressor_cls(input_dim=self.in_channels // 2, output_dim=1)),
                                                                        ("normalization", GeneralizedLogistic(L=self.L, b=self.b, k=self.k, x0=self.x0)),
                                                                        ("output", ModelOutput(model="regressor", training_median=self.training_median, training_mad=self.training_mad)),
                                                                        ]))

                lsf_model = LSFModel(classifier_model=classifier_model, regressor_model=regressor_model)

                self.model =  DynamicSequentialLSF(OrderedDict([
                                                                ("lsf", lsf_model),
                                                                ("output", ModelOutput(model="lsf", training_median=self.training_median, training_mad=self.training_mad)),
                                                                ]))



                self.metrics = None
                """ModuleDict({mode_name: MetricCollection({
                                                                        "acc": Accuracy(task="multiclass", num_classes=self.num_classes, average="macro"),
                                                                        "precision": Precision(task="multiclass", num_classes=self.num_classes, average="macro"),
                                                                        "recall": Recall(task="multiclass", num_classes=self.num_classes, average="macro"),
                                                                        "F1-score": F1Score(task="multiclass", num_classes=self.num_classes, average="macro")
                                                                        }) for mode_name in ["Train", "Val", "Test"]})"""


            self._inference_time = {"predictions": [], "targets": []}

    def configure_optimizers(self):
        if self.fine_tune_or_train_cnn:
            # Identifies parameters belonging to the backbone
            backbone_params = list(self.feature_extractor.parameters())
            backbone_ids = set(id(p) for p in backbone_params)

            # Filters only trainable parameters
            backbone_trainable = [p for p in backbone_params if p.requires_grad]
            head_trainable = [p for p in self.parameters() if id(p) not in backbone_ids and p.requires_grad]

            # Groups with different learning rates
            is_pretrained_backbone = ((not self.experiment_configs.use_torchvision_model) or bool(self.experiment_configs.torchvision_model_pretrained))
            backbone_lr = self.learning_rate * 0.1 if is_pretrained_backbone else self.learning_rate

            optimizer_grouped_parameters = [
                {"params": backbone_trainable, "lr": backbone_lr},
                {"params": head_trainable, "lr": self.learning_rate},
            ]
            self.optimizer = torch.optim.Adam(optimizer_grouped_parameters)
        else:
            trainable_params = [p for p in self.parameters() if p.requires_grad]
            self.optimizer = torch.optim.Adam(trainable_params, lr=self.learning_rate)

        self.reduce_lr_on_plateau = ReduceLROnPlateau(
            self.optimizer,
            mode='min',
            patience=self.learning_rate_patience
        )
        return {
            "optimizer": self.optimizer,
            "lr_scheduler": {
                "scheduler": self.reduce_lr_on_plateau,
                "monitor": "Loss/Val"
            }
        }

    def forward(self, x: Any):
        # if self.experiment_configs.use_torchvision_model:
        #     x = x   # required shape (C, 1, H, W)
        # else:
        #     x = x.squeeze(1)   # required shape (C, H, W)
        if self.fine_tune_or_train_cnn and not self.experiment_configs.use_torchvision_model:
        # Remove o canal unitário (B, 1, H, W) -> (B, H, W) apenas se o checkpoint MABID esperar entrada 3D
            if x.ndim == 4 and x.size(1) == 1:
                x = x.squeeze(1)
        features = self.feature_extractor(x)
        predicted_value, logits = self.model(features)
        return predicted_value, logits

    def _normalize_target(self, target: torch.Tensor) -> torch.Tensor:
        return ((target - self.training_median) / (2.5758 * 1.4826 * self.training_mad) + 1.0) * 0.5

    # Defines basics operations for train, validadion and test.
    def _any_step(self, batch: Tuple[torch.Tensor, ...], stage: str) -> torch.Tensor:
        X, *y = batch
        predicted_value, logits = self(X)

        if self.task == "classification":
            loss = self._classification_step(predicted_class = predicted_value, logits = logits, y = y, stage = stage)
        elif self.task == "regression":
            loss = self._regression_step(predicted_real_concentration = predicted_value, logits = logits, y = y, stage = stage)
        elif self.task == "LSF":
            loss = self._lsf_step(predictions = predicted_value, logits = logits, y = y, stage = stage, batch_size=X.size(0))
        else:
            raise ValueError(f"Unsupported task: {self.task}")

        self.log(f"Loss/{stage}", loss, prog_bar=True, batch_size=X.size(0))
        return loss

    def _classification_step(self, predicted_class, logits: torch.Tensor, y: list[torch.Tensor],  stage: str,) -> torch.Tensor:
        _ = predicted_class # cross entropy handles the prediction with internal softmax (argmax(softmax(logits))).
        target_class = y[0].long().view(-1)
        loss = self.criterion(logits, target_class)
        self.metrics[stage].update(logits, target_class)
        return loss

    def _regression_step(self, predicted_real_concentration: torch.Tensor, logits: torch.Tensor, y: list[torch.Tensor], stage: str,) -> torch.Tensor:
        target_value = y[0].float().view(-1)
        target_normalized_value = self._normalize_target(target_value)
        # Loss on the normalized space [0, 1]
        loss = self.criterion(logits, target_normalized_value)
        # Métrics (MAE, MAPE, MSE) evaluated at real scale
        self.metrics[stage].update(predicted_real_concentration, target_value)
        return loss

    def _lsf_step(self, predictions: dict[str, torch.Tensor], logits:  dict[str, torch.Tensor], y: list[torch.Tensor],  stage: str, batch_size: int,) -> torch.Tensor:
        target_class = y[0].long().view(-1)  # classes.
        target_value = y[1].float().view(-1) # concentration real value.
        target_normalized_value = self._normalize_target(target_value) # concentration real value normalized.

        loss_dict = self.criterion(
                                    logits_reg_for_F = logits["logits_reg_for_F"],          # logits from regressor model with z_reg
                                    logits_reg_for_F_bar = logits["logits_reg_for_F_bar"],  # logits from regressor model with z_class
                                    logits_clf_for_G = logits["logits_clf_for_G"],          # logits from classifier model with z_clas
                                    logits_clf_for_G_bar = logits["logits_clf_for_G_bar"],  # logits from classifier model with z_reg
                                    regressor_normalized_targets = target_normalized_value,      # regressor normalized targets
                                    classifier_targets =  target_class                           # classifier classes
                                )

        # Log each individual term to track the separation in the latent space.
        for term in ("F", "F_bar", "G", "G_bar"):
            self.log(f"Loss/{stage}_{term}", loss_dict[term], prog_bar=False, batch_size=batch_size)

        # Metrics are evaluated only on the main branches (F and G), never on the cross branches (F_bar and G_bar).
        self.metrics[stage]["clf"].update(predictions["predicted_class_z_clf"], target_class)
        self.metrics[stage]["reg"].update(predictions["predicted_real_value_z_reg"], target_value)

        return loss_dict["total"]

    def on_train_epoch_start(self):
        """Prevents the extractor from reactivating BatchNorm and Dropout if the weights are frozen."""
        if not self.fine_tune_or_train_cnn:
            self.feature_extractor.eval()

    def training_step(self, batch: List[torch.Tensor]):
        return self._any_step(batch, "Train")

    def validation_step(self, batch: List[torch.Tensor]):
        return self._any_step(batch, "Val")

    def test_step(self, batch: List[torch.Tensor]):
        X, y = batch[0], batch[1]
        logits = self(X)
        preds = torch.argmax(logits, dim=1)

        metrics = self.metrics["Test"]
        metrics.update(logits, y)

        self._inference_time["predictions"].extend(preds.detach().cpu().tolist())
        self._inference_time["targets"].extend(y.detach().cpu().tolist())

    def _any_epoch_end(self, stage: str):
        # Calculates metrics.
        metrics: MetricCollection = self.metrics[stage]
        self.log_dict({f'{metric_name}/{stage}/Epoch': value for metric_name, value in metrics.compute().items()}, on_step=False, on_epoch=True) # logs metrics on epoch end
        metrics.reset()

    def on_train_epoch_end(self):
        self._any_epoch_end("Train")

    def on_validation_epoch_end(self):
        self._any_epoch_end("Val")

    def on_test_epoch_end(self):
        self._any_epoch_end("Test")

    def on_train_end(self):
        self.eval()
        self.trainer.test(model=self, datamodule=self.trainer.datamodule, ckpt_path="best")

        preds   = np.array(self._inference_time["predictions"])
        targets = np.array(self._inference_time["targets"])

        cm = confusion_matrix(targets, preds)
        fig, ax = plt.subplots(figsize=(8, 6))
        disp = ConfusionMatrixDisplay(confusion_matrix=cm)
        disp.plot(ax=ax, colorbar=True, cmap="Blues")
        ax.set_title("Confusion Matrix — Best Model (Test Set)")
        plt.tight_layout()

        self.logger.experiment.log({"confusion_matrix/Test/BestModel": wandb.Image(fig)})
        plt.savefig("confusion_matrix_best_model.png", dpi=150)
        plt.close(fig)

        self._inference_time = {"predictions": [], "targets": []} # resets
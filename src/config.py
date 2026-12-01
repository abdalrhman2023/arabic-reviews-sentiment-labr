"""Central configuration for Arabic Reviews Sentiment Analysis (LABR)."""

from dataclasses import dataclass, field
from pathlib import Path
from typing import Dict, List


PROJECT_ROOT = Path(__file__).resolve().parent.parent
DATA_DIR = PROJECT_ROOT / "data"
RESULTS_DIR = PROJECT_ROOT / "results"
NOTEBOOKS_DIR = PROJECT_ROOT / "notebooks"
SAVED_MODEL_DIR = PROJECT_ROOT / "saved_model"

TRAIN_SPLIT_PATH = DATA_DIR / "train_split.csv"
VAL_SPLIT_PATH = DATA_DIR / "val_split.csv"
TEST_SPLIT_PATH = DATA_DIR / "test_split.csv"

CLASS_DIST_PLOT_PATH = RESULTS_DIR / "class_distribution.png"
LENGTH_DIST_PLOT_PATH = RESULTS_DIR / "review_length_distribution.png"
BASELINE_METRICS_PATH = RESULTS_DIR / "baseline_metrics.json"


@dataclass(frozen=True)
class ProjectConfig:
    dataset_name: str = "mohamedadaly/labr"
    seed: int = 42
    num_classes: int = 3  # Set to 5 for 5-class sentiment (1..5 stars -> 0..4)
    train_ratio: float = 0.80
    val_ratio: float = 0.10
    test_ratio: float = 0.10
    max_length: int = 128

    label_names_3: Dict[int, str] = field(
        default_factory=lambda: {
            0: "Negative",
            1: "Neutral",
            2: "Positive",
        }
    )
    label_names_5: Dict[int, str] = field(
        default_factory=lambda: {
            0: "1 Star",
            1: "2 Stars",
            2: "3 Stars",
            3: "4 Stars",
            4: "5 Stars",
        }
    )

    @property
    def label_names(self) -> Dict[int, str]:
        if self.num_classes == 3:
            return self.label_names_3
        if self.num_classes == 5:
            return self.label_names_5
        raise ValueError(f"Unsupported num_classes={self.num_classes}. Expected 3 or 5.")

    @property
    def target_names(self) -> List[str]:
        return [self.label_names[i] for i in range(self.num_classes)]


CONFIG = ProjectConfig()

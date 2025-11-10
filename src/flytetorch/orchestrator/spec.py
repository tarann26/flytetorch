"""TrainingSpec dataclass for declarative training job configuration."""

from dataclasses import asdict, dataclass, field
from typing import Any

VALID_BACKENDS = {"nccl", "gloo", "mpi"}


@dataclass
class ResourceRequirements:
    """Resource requirements for each training worker."""
    gpus: int = 1
    cpus: int = 4
    memory_gb: float = 16.0


@dataclass
class TrainingSpec:
    """Declarative specification for a distributed training job."""
    job_name: str
    model_name: str
    dataset_path: str
    num_workers: int
    backend: str = "nccl"
    batch_size: int = 32
    learning_rate: float = 0.001
    max_epochs: int = 100
    checkpoint_dir: str = "./checkpoints"
    resources: ResourceRequirements = field(default_factory=ResourceRequirements)
    extra_config: dict[str, Any] = field(default_factory=dict)

    def validate(self) -> None:
        """Validate the training spec fields.

        Raises:
            ValueError: If any field has an invalid value.
        """
        if self.num_workers < 1:
            raise ValueError(f"num_workers must be >= 1, got {self.num_workers}")
        if self.backend not in VALID_BACKENDS:
            raise ValueError(
                f"backend must be one of {VALID_BACKENDS}, got '{self.backend}'"
            )
        if self.batch_size < 1:
            raise ValueError(f"batch_size must be >= 1, got {self.batch_size}")
        if self.learning_rate <= 0:
            raise ValueError(f"learning_rate must be > 0, got {self.learning_rate}")
        if self.max_epochs < 1:
            raise ValueError(f"max_epochs must be >= 1, got {self.max_epochs}")

    def to_dict(self) -> dict[str, Any]:
        """Serialize the spec to a dictionary."""
        return asdict(self)

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> "TrainingSpec":
        """Create a TrainingSpec from a dictionary.

        Raises:
            ValueError: If required fields are missing or invalid.
        """
        required_fields = {"job_name", "model_name", "dataset_path", "num_workers"}
        missing = required_fields - set(data.keys())
        if missing:
            raise ValueError(f"Missing required fields: {missing}")

        resources_data = data.get("resources")
        if isinstance(resources_data, dict):
            resources = ResourceRequirements(**resources_data)
        else:
            resources = ResourceRequirements()

        return cls(
            job_name=data["job_name"],
            model_name=data["model_name"],
            dataset_path=data["dataset_path"],
            num_workers=data["num_workers"],
            backend=data.get("backend", "nccl"),
            batch_size=data.get("batch_size", 32),
            learning_rate=data.get("learning_rate", 0.001),
            max_epochs=data.get("max_epochs", 100),
            checkpoint_dir=data.get("checkpoint_dir", "./checkpoints"),
            resources=resources,
            extra_config=data.get("extra_config", {}),
        )

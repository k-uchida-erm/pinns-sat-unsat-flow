"""
Problem configuration base class and loader.

Provides a unified interface for loading problem configurations from YAML files.
Supports 1D/2D homogeneous and 1D layered (Bandai-style) problems.
"""
from dataclasses import dataclass, field
from typing import List, Dict, Any, Optional
from pathlib import Path
import yaml


@dataclass
class DomainConfig:
    """Domain spatial and temporal bounds."""
    x: List[float] = field(default_factory=lambda: [0.0, 0.01])
    y: List[float] = field(default_factory=lambda: [0.0, 0.0])
    z: List[float] = field(default_factory=lambda: [0.0, 0.40])
    t: List[float] = field(default_factory=lambda: [0.0, 8.0])
    # Optional grid/scaling settings (e.g., num_cells, assume_physical, offsets)
    grid: Dict[str, Any] = field(default_factory=dict)
    # "up" means top at z_max; "down" means top at z_min
    z_positive: str = "up"


@dataclass
class SoilLayerConfig:
    """Single soil layer parameters."""
    name: str = "global"
    z_min: Optional[float] = None
    z_max: Optional[float] = None
    x_min: Optional[float] = None
    x_max: Optional[float] = None
    y_min: Optional[float] = None
    y_max: Optional[float] = None
    theta_r: float = 0.06
    theta_s: float = 0.40
    alpha: float = 100.0
    n: float = 2.0
    Ks: float = 0.36
    Ss: float = 0.0


@dataclass
class SoilConfig:
    """Soil configuration with multiple layers."""
    layers: List[SoilLayerConfig] = field(default_factory=list)
    
    @property
    def is_layered(self) -> bool:
        return len(self.layers) > 1
    
    @property
    def default_params(self) -> SoilLayerConfig:
        """Return default/first layer params for single-layer case."""
        if self.layers:
            return self.layers[0]
        return SoilLayerConfig()


@dataclass  
class BoundaryConditionConfig:
    """Single boundary condition."""
    type: str  # "Dirichlet" or "Neumann"
    position: str  # "top", "bottom", "left", "right"
    value_type: str = "constant"  # "constant", "head", "theta", "flux"
    value: float = 0.0
    name: str = ""
    x_range: Optional[List[float]] = None
    y_range: Optional[List[float]] = None
    z_range: Optional[List[float]] = None


@dataclass
class ModelConfig:
    """Neural network model configuration."""
    type: str = "single"  # "single" or "layered"
    layers: List[int] = field(default_factory=lambda: [4, 64, 64, 64, 1])
    activation: str = "tanh"
    # Optional JAX-PI style extras (passed to model)
    fourier_emb: Dict[str, Any] = field(default_factory=dict)
    weight_fact: Dict[str, Any] = field(default_factory=dict)
    modified_mlp: Optional[bool] = None


@dataclass
class TrainingConfig:
    """Training hyperparameters."""
    epochs: int = 2000
    batch_size: int = 4096
    learning_rate: float = 0.001
    validation_ratio: float = 0.15
    test_ratio: float = 0.1
    max_grad_norm: float = 1.0
    # Loss weights
    pde_weight: float = 1.0
    bc_weight: float = 1.0
    ic_weight: float = 1.0
    obs_weight: float = 1.0
    interface_weight: float = 1.0
    # Experimental features (not used in default experiments).
    # Put experimental knobs under `training.experimental` in YAML.
    experimental: Dict[str, Any] = field(default_factory=dict)


@dataclass
class OptimizerConfig:
    """Optimizer settings."""
    type: str = "adam"
    beta1: float = 0.9
    beta2: float = 0.999
    eps: float = 1e-8
    weight_decay: float = 0.0
    scheduler_type: str = "step"
    scheduler_gamma: float = 0.9
    scheduler_step_size: int = 2000


@dataclass
class ReproducibilityConfig:
    """Reproducibility settings."""
    seed: int = 42
    deterministic: bool = True


@dataclass
class ObservationConfig:
    """Observation loss settings."""
    mode: str = "psi"
    huber_beta: float = 1.0
    weights: Dict[str, float] = field(default_factory=lambda: {"psi": 1.0, "theta": 1.0})


@dataclass
class ProblemConfig:
    """Complete problem configuration."""
    name: str = "default"
    type: str = "1d_homogeneous"  # "1d_homogeneous", "2d_homogeneous", "1d_layered"
    dimensions: int = 1  # Active spatial dimensions (1, 2, or 3)
    
    domain: DomainConfig = field(default_factory=DomainConfig)
    soil: SoilConfig = field(default_factory=SoilConfig)
    boundary_conditions: List[BoundaryConditionConfig] = field(default_factory=list)
    model: ModelConfig = field(default_factory=ModelConfig)
    training: TrainingConfig = field(default_factory=TrainingConfig)
    optimizer: OptimizerConfig = field(default_factory=OptimizerConfig)
    reproducibility: ReproducibilityConfig = field(default_factory=ReproducibilityConfig)
    observation: ObservationConfig = field(default_factory=ObservationConfig)
    
    # Data paths
    data_path: str = "data/dataset.nc"
    output_dir: str = "result"
    # Optional sampling settings
    sampling: Dict[str, Any] = field(default_factory=dict)
    # Optional interface sampling settings
    interface: Dict[str, Any] = field(default_factory=dict)
    # Optional initial condition override settings (defaults to dataset t=0)
    initial_condition: Dict[str, Any] = field(default_factory=dict)
    
    @classmethod
    def from_yaml(cls, path: str) -> "ProblemConfig":
        """Load configuration from YAML file.
        
        Automatically loads configs/_base.yaml first and merges with problem-specific config.
        """
        config_path = Path(path)
        # Search for a _base.yaml in the same directory or any parent directory.
        # This allows configs to be organized in subfolders (e.g., configs/experiments/)
        # while still inheriting from configs/_base.yaml.
        base_path: Optional[Path] = None
        for parent in [config_path.parent, *config_path.parent.parents]:
            candidate = parent / "_base.yaml"
            if candidate.exists():
                base_path = candidate
                break
        
        # Load base config if exists
        base_data = {}
        if base_path is not None and base_path.exists():
            with open(base_path, "r") as f:
                base_data = yaml.safe_load(f) or {}
        
        # Load problem-specific config
        with open(path, 'r') as f:
            problem_data = yaml.safe_load(f) or {}
        
        # Deep merge: problem_data overrides base_data
        data = cls._deep_merge(base_data, problem_data)
        
        return cls.from_dict(data)
    
    @staticmethod
    def _deep_merge(base: Dict[str, Any], override: Dict[str, Any]) -> Dict[str, Any]:
        """Deep merge two dictionaries. Override takes precedence."""
        result = base.copy()
        for key, value in override.items():
            if key in result and isinstance(result[key], dict) and isinstance(value, dict):
                result[key] = ProblemConfig._deep_merge(result[key], value)
            else:
                result[key] = value
        return result
    
    @classmethod
    def from_dict(cls, data: Dict[str, Any]) -> "ProblemConfig":
        """Create config from dictionary."""
        config = cls()
        
        # Basic fields
        config.name = data.get('name', 'default')
        config.type = data.get('type', '1d_homogeneous')
        config.dimensions = data.get('dimensions', 1)
        config.data_path = data.get('data_path', 'data/dataset.nc')
        config.output_dir = data.get('output_dir', 'result')
        
        # Domain
        if 'domain' in data:
            d = data['domain']
            config.domain = DomainConfig(
                x=d.get('x', [0.0, 0.01]),
                y=d.get('y', [0.0, 0.0]),
                z=d.get('z', [0.0, 0.40]),
                t=d.get('t', [0.0, 8.0]),
                grid=d.get('grid', {}),
                z_positive=d.get('z_positive', 'up')
            )
        
        # Soil layers
        if 'soil' in data:
            layers = []
            for layer_data in data['soil'].get('layers', []):
                layers.append(SoilLayerConfig(**layer_data))
            config.soil = SoilConfig(layers=layers)
        
        # Boundary conditions
        if 'boundary_conditions' in data:
            bcs = []
            for bc_data in data['boundary_conditions']:
                bcs.append(BoundaryConditionConfig(
                    type=bc_data['type'],
                    position=bc_data['position'],
                    value_type=bc_data.get('value_type', 'constant'),
                    value=bc_data.get('value', 0.0),
                    name=bc_data.get('name', ''),
                    x_range=bc_data.get('x_range'),
                    y_range=bc_data.get('y_range'),
                    z_range=bc_data.get('z_range')
                ))
            config.boundary_conditions = bcs
        
        # Model
        if 'model' in data:
            m = data['model']
            config.model = ModelConfig(
                type=m.get('type', 'single'),
                layers=m.get('layers', [4, 64, 64, 64, 1]),
                activation=m.get('activation', 'tanh'),
                fourier_emb=m.get('fourier_emb', {}),
                weight_fact=m.get('weight_fact', {}),
                modified_mlp=m.get('modified_mlp')
            )
        
        # Training
        if 'training' in data:
            t = data['training']
            weights = t.get('weights', {})
            experimental = dict(t.get('experimental') or {})
            # Backward-compatible: accept legacy top-level keys and map into experimental.
            if 'adaptive_weights' in t and 'adaptive_weights' not in experimental:
                experimental['adaptive_weights'] = t.get('adaptive_weights')
            if 'causality' in t and 'causality' not in experimental:
                experimental['causality'] = t.get('causality')
            config.training = TrainingConfig(
                epochs=t.get('epochs', 2000),
                batch_size=t.get('batch_size', 4096),
                learning_rate=t.get('learning_rate', 0.001),
                validation_ratio=t.get('validation_ratio', 0.15),
                test_ratio=t.get('test_ratio', 0.1),
                max_grad_norm=t.get('max_grad_norm', 1.0),
                pde_weight=weights.get('pde', 1.0),
                bc_weight=weights.get('bc', 1.0),
                ic_weight=weights.get('ic', 1.0),
                obs_weight=weights.get('obs', 1.0),
                interface_weight=weights.get('interface', 1.0),
                experimental=experimental,
            )
        
        # Optimizer
        if 'optimizer' in data:
            o = data['optimizer']
            scheduler = o.get('scheduler', {})
            config.optimizer = OptimizerConfig(
                type=o.get('type', 'adam'),
                beta1=o.get('beta1', 0.9),
                beta2=o.get('beta2', 0.999),
                eps=o.get('eps', 1e-8),
                weight_decay=o.get('weight_decay', 0.0),
                scheduler_type=scheduler.get('type', 'step'),
                scheduler_gamma=scheduler.get('gamma', 0.9),
                scheduler_step_size=scheduler.get('step_size', 2000)
            )
        
        # Reproducibility
        if 'reproducibility' in data:
            r = data['reproducibility']
            config.reproducibility = ReproducibilityConfig(
                seed=r.get('seed', 42),
                deterministic=r.get('deterministic', True)
            )
        
        # Observation settings
        if 'observation' in data:
            obs = data['observation']
            config.observation = ObservationConfig(
                mode=obs.get('mode', 'psi'),
                huber_beta=obs.get('huber_beta', 1.0),
                weights=obs.get('weights', {"psi": 1.0, "theta": 1.0})
            )
        
        # Sampling settings
        if 'sampling' in data and isinstance(data['sampling'], dict):
            config.sampling = data['sampling']
        
        # Interface settings
        if 'interface' in data and isinstance(data['interface'], dict):
            config.interface = data['interface']

        # Initial condition override settings
        if 'initial_condition' in data and isinstance(data['initial_condition'], dict):
            config.initial_condition = data['initial_condition']
        
        return config
    
    def to_dict(self) -> Dict[str, Any]:
        """Convert config to dictionary."""
        data = {
            'name': self.name,
            'type': self.type,
            'dimensions': self.dimensions,
            'data_path': self.data_path,
            'output_dir': self.output_dir,
            'domain': {
                'x': self.domain.x,
                'y': self.domain.y,
                'z': self.domain.z,
                't': self.domain.t,
                'grid': self.domain.grid,
                'z_positive': self.domain.z_positive
            },
            'soil': {
                'layers': [
                    {
                        'name': layer.name,
                        'z_min': layer.z_min, 'z_max': layer.z_max,
                        'x_min': layer.x_min, 'x_max': layer.x_max,
                        'y_min': layer.y_min, 'y_max': layer.y_max,
                        'theta_r': layer.theta_r, 'theta_s': layer.theta_s,
                        'alpha': layer.alpha, 'n': layer.n,
                        'Ks': layer.Ks, 'Ss': layer.Ss
                    }
                    for layer in self.soil.layers
                ]
            },
            'boundary_conditions': [
                {
                    'type': bc.type,
                    'position': bc.position,
                    'value_type': bc.value_type,
                    'value': bc.value,
                    'name': bc.name,
                    'x_range': bc.x_range,
                    'y_range': bc.y_range,
                    'z_range': bc.z_range
                }
                for bc in self.boundary_conditions
            ],
            'model': {
                'type': self.model.type,
                'layers': self.model.layers,
                'activation': self.model.activation,
                'modified_mlp': self.model.modified_mlp
            },
            'training': {
                'epochs': self.training.epochs,
                'batch_size': self.training.batch_size,
                'learning_rate': self.training.learning_rate,
                'validation_ratio': self.training.validation_ratio,
                'test_ratio': self.training.test_ratio,
                'max_grad_norm': self.training.max_grad_norm,
                'weights': {
                    'pde': self.training.pde_weight,
                    'bc': self.training.bc_weight,
                    'ic': self.training.ic_weight,
                    'obs': self.training.obs_weight,
                    'interface': self.training.interface_weight
                },
            },
            'optimizer': {
                'type': self.optimizer.type,
                'beta1': self.optimizer.beta1,
                'beta2': self.optimizer.beta2,
                'eps': self.optimizer.eps,
                'weight_decay': self.optimizer.weight_decay,
                'scheduler': {
                    'type': self.optimizer.scheduler_type,
                    'gamma': self.optimizer.scheduler_gamma,
                    'step_size': self.optimizer.scheduler_step_size
                }
            },
            'reproducibility': {
                'seed': self.reproducibility.seed,
                'deterministic': self.reproducibility.deterministic
            },
            'observation': {
                'mode': self.observation.mode,
                'huber_beta': self.observation.huber_beta,
                'weights': self.observation.weights
            },
        }
        # Only include non-default/explicit knobs to keep saved configs focused.
        if self.model.fourier_emb:
            data['model']['fourier_emb'] = self.model.fourier_emb
        if self.model.weight_fact:
            data['model']['weight_fact'] = self.model.weight_fact
        if self.training.experimental:
            data['training']['experimental'] = self.training.experimental
        if self.sampling:
            data['sampling'] = self.sampling
        if self.interface:
            data['interface'] = self.interface
        if self.initial_condition:
            data['initial_condition'] = self.initial_condition
        return data
    
    def save_yaml(self, path: str) -> None:
        """Save configuration to YAML file."""
        with open(path, 'w') as f:
            yaml.dump(self.to_dict(), f, default_flow_style=False, allow_unicode=True)
    
    @property
    def is_layered(self) -> bool:
        """Check if this is a layered problem."""
        return self.model.type == "layered" or self.soil.is_layered
    
    @property
    def active_dims(self) -> List[int]:
        """Return list of active spatial dimensions (0=x, 1=y, 2=z)."""
        if self.type == "1d_homogeneous" or self.type == "1d_layered":
            return [2]  # z only
        elif self.type == "2d_homogeneous":
            return [0, 2]  # x and z
        else:
            return [0, 1, 2]  # all

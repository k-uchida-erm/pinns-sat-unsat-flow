"""PINN model (JAX-PI style).

Based on Wang et al. (2023) "An Expert's Guide to Training PINNs".

Core model used in main experiments:
- Standard MLP (tanh)

Experimental / optional features (disabled by default; not used in main experiments):
- Random Fourier Feature Embeddings (Tancik et al., 2020)
- Random Weight Factorization (RWF)
- Modified MLP architecture (optional)
- Layer-wise Locally Adaptive Activation (L-LAAF)
"""
import torch
import torch.nn as nn
from ..config import DTYPE, DEVICE
from ..experimental.model import FourierFeatureEmbedding, RWFLinear, LLAafTanh

class PINN(nn.Module):
    """PINN model with JAX-PI enhancements.
    
    Supports:
    - Fourier Feature Embeddings
    - Random Weight Factorization
    - Standard or Modified MLP architecture
    """
    
    def __init__(self, config):
        """Initialize PINN model.
        
        Args:
            config: ModelConfig from ProblemConfig.
        """
        super().__init__()

        # Config-driven
        if config is None:
            raise ValueError("ModelConfig is required")
        layers = config.layers
        activation = config.activation
        fourier_cfg = config.fourier_emb
        rwf_cfg = config.weight_fact
        use_modified_mlp = config.modified_mlp or False
        
        input_dim = 4  # (x, y, z, t)
        self.register_buffer("input_shift", torch.zeros(input_dim, dtype=DTYPE, device=DEVICE))
        self.register_buffer("input_scale", torch.ones(input_dim, dtype=DTYPE, device=DEVICE))
        hidden_dims = layers[1:-1]
        output_dim = layers[-1]
        
        # Activation function
        act_type = activation.lower()
        if act_type == 'tanh':
            self.activation = nn.Tanh()
        elif act_type == 'llaaf':
            self.activation = None  # Created per-layer below
        elif act_type == 'gelu':
            self.activation = nn.GELU()
        elif act_type == 'silu':
            self.activation = nn.SiLU()
        else:
            self.activation = nn.Tanh()
        
        # Fourier Feature Embedding (optional)
        if fourier_cfg.get('enabled', False):
            self.fourier_emb = FourierFeatureEmbedding(
                input_dim=input_dim,
                embed_scale=fourier_cfg.get('embed_scale', 1.0),
                embed_dim=fourier_cfg.get('embed_dim', 256)
            )
            effective_input_dim = self.fourier_emb.output_dim
        else:
            self.fourier_emb = None
            effective_input_dim = input_dim
        
        # Random Weight Factorization (optional)
        use_rwf = rwf_cfg.get('enabled', False)
        rwf_mean = rwf_cfg.get('mean', 0.5)
        rwf_std = rwf_cfg.get('stddev', 0.1)
        
        if use_modified_mlp:
            self._build_modified_mlp(effective_input_dim, hidden_dims, output_dim, 
                                    use_rwf, rwf_mean, rwf_std, act_type)
        else:
            self._build_standard_mlp(effective_input_dim, hidden_dims, output_dim,
                                    use_rwf, rwf_mean, rwf_std, act_type)
    
    def _build_standard_mlp(self, input_dim, hidden_dims, output_dim, 
                           use_rwf, rwf_mean, rwf_std, act_type):
        """Build standard MLP architecture."""
        layers = []
        
        # Input -> first hidden
        if use_rwf:
            layers.append(RWFLinear(input_dim, hidden_dims[0], rwf_mean, rwf_std))
        else:
            layers.append(nn.Linear(input_dim, hidden_dims[0], dtype=DTYPE, device=DEVICE))
        
        if act_type == 'llaaf':
            layers.append(LLAafTanh())
        else:
            layers.append(self.activation)
        
        # Hidden layers
        for i in range(len(hidden_dims) - 1):
            if use_rwf:
                layers.append(RWFLinear(hidden_dims[i], hidden_dims[i+1], rwf_mean, rwf_std))
            else:
                layers.append(nn.Linear(hidden_dims[i], hidden_dims[i+1], dtype=DTYPE, device=DEVICE))
            
            if act_type == 'llaaf':
                layers.append(LLAafTanh())
            else:
                layers.append(self.activation)
        
        # Output layer
        if use_rwf:
            layers.append(RWFLinear(hidden_dims[-1], output_dim, rwf_mean, rwf_std))
        else:
            layers.append(nn.Linear(hidden_dims[-1], output_dim, dtype=DTYPE, device=DEVICE))
        
        self.net = nn.Sequential(*layers)
        self.is_modified = False
        
        # Initialize standard linear layers if not using RWF
        if not use_rwf:
            self._initialize_weights()
    
    def _build_modified_mlp(self, input_dim, hidden_dims, output_dim,
                           use_rwf, rwf_mean, rwf_std, act_type):
        """Build Modified MLP architecture (Wang et al., 2021).
        
        Uses two encoder branches U and V that are merged at each hidden layer.
        """
        hidden_dim = hidden_dims[0]  # All hidden layers same size
        
        # Encoder U and V
        if use_rwf:
            self.encoder_U = RWFLinear(input_dim, hidden_dim, rwf_mean, rwf_std)
            self.encoder_V = RWFLinear(input_dim, hidden_dim, rwf_mean, rwf_std)
        else:
            self.encoder_U = nn.Linear(input_dim, hidden_dim, dtype=DTYPE, device=DEVICE)
            self.encoder_V = nn.Linear(input_dim, hidden_dim, dtype=DTYPE, device=DEVICE)
        
        # Hidden layers
        self.hidden_layers = nn.ModuleList()
        for i in range(len(hidden_dims)):
            in_dim = hidden_dim
            out_dim = hidden_dims[i] if i < len(hidden_dims) else hidden_dim
            if use_rwf:
                self.hidden_layers.append(RWFLinear(in_dim, out_dim, rwf_mean, rwf_std))
            else:
                self.hidden_layers.append(nn.Linear(in_dim, out_dim, dtype=DTYPE, device=DEVICE))
        
        # Output layer  
        if use_rwf:
            self.output_layer = RWFLinear(hidden_dim, output_dim, rwf_mean, rwf_std)
        else:
            self.output_layer = nn.Linear(hidden_dim, output_dim, dtype=DTYPE, device=DEVICE)
        
        self.is_modified = True
        self.act_type = act_type
        
        if not use_rwf:
            self._initialize_weights()
    
    def _initialize_weights(self):
        """Initialize weights using Glorot scheme."""
        for m in self.modules():
            if isinstance(m, nn.Linear):
                nn.init.xavier_uniform_(m.weight)
                if m.bias is not None:
                    nn.init.zeros_(m.bias)

    def forward(self, x):
        """Forward pass."""
        x = self._scale_input(x)
        # Apply Fourier embedding if enabled
        if self.fourier_emb is not None:
            x = self.fourier_emb(x)
        
        if hasattr(self, 'is_modified') and self.is_modified:
            return self._forward_modified(x)
        else:
            return self.net(x)

    def _scale_input(self, x: torch.Tensor) -> torch.Tensor:
        if getattr(self, "input_scale", None) is None:
            return x
        scale = torch.where(self.input_scale == 0, torch.ones_like(self.input_scale), self.input_scale)
        return (x - self.input_shift) / scale

    def set_input_scaler(self, shift: torch.Tensor, scale: torch.Tensor) -> None:
        self.input_shift = shift.to(device=DEVICE, dtype=DTYPE)
        self.input_scale = scale.to(device=DEVICE, dtype=DTYPE)
    
    def _forward_modified(self, x):
        """Forward pass for Modified MLP."""
        activation = nn.Tanh() if self.act_type != 'llaaf' else LLAafTanh()
        
        # Encode
        U = activation(self.encoder_U(x))
        V = activation(self.encoder_V(x))
        
        # Hidden layers with multiplicative merge
        h = x if self.fourier_emb is None else x
        for layer in self.hidden_layers:
            h = layer(h)
            h = activation(h)
            h = h * U + (1 - h) * V  # Modified MLP merge
        
        return self.output_layer(h)

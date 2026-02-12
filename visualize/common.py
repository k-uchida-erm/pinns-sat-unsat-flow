from src.model.factory import build_model_auto


def load_model_auto(model_name: str, soil_map):
    """Load model.pt from result/<model_name> with correct class selection."""
    _ = soil_map  # kept for API compatibility
    return build_model_auto(model_name, soil_map)

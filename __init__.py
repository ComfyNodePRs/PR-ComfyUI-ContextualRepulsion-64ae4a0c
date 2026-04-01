from .nodes import ContextualRepulsion, comfy_entrypoint

NODE_CLASS_MAPPINGS = {
    "ContextualRepulsion": ContextualRepulsion,
}

NODE_DISPLAY_NAME_MAPPINGS = {
    "ContextualRepulsion": "Contextual Repulsion (Diversity)",
}

__all__ = ["NODE_CLASS_MAPPINGS", "NODE_DISPLAY_NAME_MAPPINGS", "comfy_entrypoint"]

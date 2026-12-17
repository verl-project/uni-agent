"""Use uni_agent.framework_v2.slime_adapter.generate as slime's custom_generate_function_path."""

from .adapter import SlimeRolloutAdapter
from .client import SlimeSGLangClient
from .rollout import build_adapter, generate

__all__ = ["SlimeRolloutAdapter", "SlimeSGLangClient", "build_adapter", "generate"]

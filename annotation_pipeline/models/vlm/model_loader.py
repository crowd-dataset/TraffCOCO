"""
model_loader.py

Factory for Scene Understanding Vision-Language Models.

Creates the configured local VLM backend based on the pipeline
configuration.

The returned model implements BaseVLM but is NOT loaded into memory.

Usage
-----
from annotation_pipeline.common.models import create_scene_model

model = create_scene_model(config)
model.load()

response = model.infer(image_path, prompt)
"""

from __future__ import annotations

from custom_logger import CustomLogger

from annotation_pipeline.configs.settings import PipelineConfig

from annotation_pipeline.models.vlm.gemma import GemmaVL
from annotation_pipeline.models.vlm.gemma4 import Gemma4VL
from annotation_pipeline.models.vlm.qwen import QwenVL
from annotation_pipeline.models.vlm.smolvlm import SmolVLM
from annotation_pipeline.models.vlm.vllm_client import VllmVL

logger = CustomLogger(__name__)


_SUPPORTED_MODELS = {
    "gemma": GemmaVL,
    "gemma4": Gemma4VL,
    "qwen": QwenVL,
    "smolvlm": SmolVLM,
    # Qwen served by a running vLLM server (models.vllm_url).
    "vllm": VllmVL,
}


def create_scene_model(config: PipelineConfig):
    """
    Instantiate the configured Scene Understanding model.

    Parameters
    ----------
    config
        Pipeline configuration.

    Returns
    -------
    BaseVLM
        Configured VLM instance.
    """

    backend = config.models.scene_understanding_backend.lower()

    if backend not in _SUPPORTED_MODELS:

        supported = ", ".join(sorted(_SUPPORTED_MODELS.keys()))

        raise ValueError(
            f"Unsupported Scene Understanding backend '{backend}'. "
            f"Supported backends: {supported}"
        )

    logger.info(
        "Scene Understanding backend: {}",
        backend,
    )

    if backend == "gemma":
        model_id = config.models.gemma_model_id

    elif backend == "gemma4":
        model_id = config.models.gemma4_model_id

    elif backend in ("qwen", "vllm"):
        model_id = config.models.qwen_model_id

    elif backend == "smolvlm":
        model_id = config.models.smolvlm_model_id

    else:
        # Defensive programming (should never happen)
        raise RuntimeError(
            f"No model ID configured for backend '{backend}'."
        )

    if not model_id or not str(model_id).strip() or str(model_id).strip() == "_":
        raise ValueError(
            f"Scene Understanding backend '{backend}' is selected but its "
            f"model ID is empty. Set scene_understanding.{backend}_model_id "
            "in the config to a Hugging Face model ID."
        )

    model_cls = _SUPPORTED_MODELS[backend]

    if backend == "vllm":
        url = getattr(config.models, "vllm_url", None) or "http://127.0.0.1:8011/v1"
        message_format = getattr(config.models, "vllm_message_format", None) or "image_first"
        return model_cls(model_id, url=url, scene_first_format=message_format)

    return model_cls(model_id)
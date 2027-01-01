"""
settings.py

Centralized configuration system for the KGFLM Traffic Annotation Pipeline.

This module is responsible for loading the pipeline configuration from
config and converting it into a strongly typed hierarchy of
Python dataclasses.

Rather than allowing every pipeline component to parse JSON files
independently, configuration is loaded exactly once and shared across all
pipeline stages.

Current pipeline

Configuration
      │
      ▼
Scene Understanding
      │
      ▼
Ontology Reasoning
      │
      ▼
Prompt Builder
      │
      ▼
Grounding
      │
      ▼
Segmentation
      │
      ▼
COCO Annotation

Responsibilities

• Locate the project root.
• Resolve filesystem paths.
• Load pipeline configuration.
• Validate configured model backends.
• Convert JSON into strongly typed configuration objects.
• Create output directories.
• Provide a single immutable configuration object shared throughout the
  pipeline.
"""

# ============================================================================
# Imports
# ============================================================================

from __future__ import annotations
import os

from custom_logger import CustomLogger
from dataclasses import dataclass, replace
from pathlib import Path
from typing import Any

import json

logger = CustomLogger(__name__)

# ============================================================================
# Default Configuration
# ============================================================================

_DEFAULT_CONFIG_PATH = (
    Path(__file__).resolve().parents[2] / "config"
)

# ============================================================================
# Paths
# ============================================================================


@dataclass(frozen=True)
class PathsConfig:
    """
    Filesystem paths used throughout the annotation pipeline.
    """

    project_root: Path

    random_frames: Path

    ontology: Path

    ontology_file: Path

    ontology_index: Path

    ontology_metadata: Path

    prompts: Path

    outputs: Path

    scene_cache: Path

    ontology_cache: Path

    pipeline_cache: Path

    visualizations: Path

    masks: Path

    annotations: Path

    logs: Path

    def ensure_output_dirs(self) -> None:
        """
        Create output directories.
        """

        directories = [

            self.outputs,

            self.scene_cache,

            self.pipeline_cache,

            self.visualizations,

            self.masks,

            self.annotations,

            self.logs,

            self.ontology_index.parent,

        ]

        for directory in directories:

            directory.mkdir(
                parents=True,
                exist_ok=True,
            )

# ============================================================================
# Models
# ============================================================================
@dataclass(frozen=True)
class ModelsConfig:
    """
    Configuration for model selection.
    """

    scene_understanding_backend: str
    scene_understanding_prompt: str
    grounding_backend: str
    segmentation_backend: str

    gemma_model_id: str
    smolvlm_model_id: str
    qwen_model_id: str
    gemma4_model_id : str

    embedding_model_id: str
    embedding_device: str
    save_index: bool
    rebuild_index: bool
    top_k: int

    locate_anything_model_id: str

    sam2_model_id: str

    # Semantic segmentation of road surfaces and roadside structure
    # (road, sidewalk, curb, crosswalk, bike lane, ...). Empty
    # surface_segmentation_classes means the built-in default list.
    surface_segmentation_model_id: str = (
        "facebook/mask2former-swin-large-mapillary-vistas-semantic"
    )
    surface_segmentation_classes: tuple = ()
    surface_segmentation_max_side: int = 1280
    # Ontology marking classes taken from the surface masks instead of
    # boxes; empty means the built-in default list.
    surface_segmentation_marking_classes: tuple = ()

    # Detector proposals (YOLO26x + Vistas panoptic Mask2Former): the
    # "detector_proposals" config block; empty values mean the defaults
    # in models/detection/detector_proposals.py.
    detector_proposals: Any = None

    # Grounding DINO settings for models.grounding_backend "grounding_dino" (models/grounding/other_grounders.py);
    # empty means the published defaults.
    grounding_dino: Any = None

    # Scene VLM served by vLLM (scene_understanding_backend "vllm"):
    # scene_understanding.vllm_url.
    vllm_url: str = "http://127.0.0.1:8011/v1"

    # Message format of the scene's first question on vLLM
    # (scene_understanding.vllm_message_format): image_first (default),
    # system_text or text_first; see models/vlm/vllm_client.py.
    vllm_message_format: str = "image_first"

    # Ask the scene VLM to list each kind of object once
    # (scene_understanding.one_entry_per_kind; default off); see
    # pipeline/scene_understanding.py, ONE_ENTRY_PER_KIND.
    scene_one_entry_per_kind: bool = False

    # Signal-head classifier checkpoint (signal_type.checkpoint); empty
    # means annotation_pipeline/models/signal_type/signal_type.pt.
    signal_type_checkpoint: str = ""

    # Lamp-state classifier checkpoint (light_state.checkpoint); empty
    # means annotation_pipeline/models/light_state/light_state.pt.
    light_state_checkpoint: str = ""

    # Two-wheeler classifier checkpoint (two_wheeler.checkpoint); empty
    # means annotation_pipeline/models/two_wheeler/two_wheeler.pt.
    two_wheeler_checkpoint: str = ""

# ============================================================================
# Logging
# ============================================================================


@dataclass(frozen=True)
class LoggingConfig:
    """
    Logging configuration.
    """

    level: str = "INFO"

    log_to_file: bool = True

    log_filename: str = "pipeline.log"

    format: str = (
        "%(asctime)s | "
        "%(name)-35s | "
        "%(levelname)-8s | "
        "%(message)s"
    )

    date_format: str = "%Y-%m-%d %H:%M:%S"


# ============================================================================
# Random frame sampler Configuration
# ============================================================================
@dataclass(frozen=True)
class RandomFrameSamplerConfig:
    """
    Configuration for the random frame sampler.
    """

    frames: str

    videos: str

    mapping: str

    interval_seconds: int

    base_url: str

    delete_downloaded_videos: bool

    logger_level: str

    num_images: int

    local_output_root: str

    day_nights: tuple[str, ...]

    vehicles: tuple[str, ...]

    video_ids: tuple[str, ...]

    location_tree: dict[str, Any]

    # One held-out uploader channel per line (dataset/lists/gold_channels_v2.txt). When set, the dataset export
    # splits by channel (tools/sampling/split.py, rule v2): videos of these channels are test, all others train
    # or val. Empty keeps the old split by video hash (80/10/10).
    gold_channels: str = ""

# ============================================================================
# Top-Level Configuration
# ============================================================================

@dataclass(frozen=True)
class PipelineParams:

    download_random_frames: bool

    run_scene_understanding: bool
    run_ontology_reasoning: bool
    run_prompt_builder: bool
    run_grounding: bool
    run_segmentation: bool
    run_annotation: bool
    run_semantic_verification: bool
    run_yolo_training: bool
    run_yolo_inference: bool

    save_intermediate_cache: bool
    save_pipeline_cache: bool
    save_raw_outputs: bool
    save_visualizations: bool

    num_images: int
    locate_anything_batch_size : int
    gemma_batch_size : int
    interval_seconds: int

    confidence_threshold: float
    max_objects_per_image: int

    benchmark: bool
    supported_image_extensions: list

    run_surface_segmentation: bool = False
    run_conflict_check: bool = True
    # Verification question kinds not asked (a speed setting): "verify", "mover_verify", "extra_box",
    # "competing_labels", "light_state", "rider_type". A box whose question is not asked keeps its label.
    verification_skip_kinds: tuple = ()
    # The same, only for boxes the detector proposals added (object id "det_..."), except for traffic signs,
    # shop signs and billboards. The fast setting is ("verify", "mover_verify"); lamp and sign-type questions stay.
    verification_skip_detector_added: tuple = ()
    # Scheduling of the verification questions for a served VLM (the questions do not change): questions of one
    # frame in flight at once, and frames checked at once.
    verification_parallel_questions: int = 16
    verification_parallel_frames: int = 1
    # The single grounding retry per frame (targeted at scene objects without a box, or a replacement pass when a
    # frame has too many boxes); false switches it off (for ablations).
    grounding_retry: bool = True
    # How scene objects are mapped to ontology classes: "embedding" (retrieval by embedding, reranked by the
    # attributes) or "string" (the best word overlap of the object's name with the class names; for ablations).
    ontology_matching: str = "embedding"
    # Text read per traffic-sign box (sign_text_read.py): off by default; boxes whose shorter side is at least
    # sign_text_min_side pixels are asked, sign_text_parallel_questions at a time. Shop signs, billboards and
    # plates are never read.
    read_sign_text: bool = False
    sign_text_min_side: float = 24.0
    sign_text_parallel_questions: int = 16
    # Version tag written into every export's run_manifest.json (empty until a tier is released).
    dataset_version: str = ""
    run_detector_proposals: bool = False
    run_signal_type: bool = True
    run_light_state: bool = True
    run_two_wheeler: bool = True
    run_occupant_check: bool = True

# ============================================================================
# Pipeline Configuration
# ============================================================================
@dataclass(frozen=True)
class PipelineConfig:
    paths: PathsConfig

    models: ModelsConfig

    pipeline: PipelineParams

    logging: LoggingConfig

    sampler: RandomFrameSamplerConfig

# ============================================================================
# Path Resolution
# ============================================================================


def _find_project_root() -> Path:
    """
    Locate the project root directory.

    The project root is identified by searching parent directories until
    a pyproject.toml file is found.

    Searching begins from the directory containing this module.

    Returns
    -------
    Path
        Absolute path to the project root.

    Raises
    ------
    FileNotFoundError
        If no project root can be located.
    """
    logger.info(
        "Locating project root..."
    )
    current = Path(__file__).resolve().parent

    while True:
        logger.debug(
            "Searching '{}'.",
            current,
        )
        if (current / "pyproject.toml").exists():

            logger.debug(
                "Project root found: {}",
                current,
            )

            return current

        if current.parent == current:

            raise FileNotFoundError(
                "Unable to locate project root "
                "(missing pyproject.toml)."
            )

        current = current.parent


def _resolve_paths(project_root: Path) -> PathsConfig:
    """
    Resolve every configured filesystem path.

    Relative paths from the JSON configuration are converted into absolute
    paths using the project root.

    Returns
    -------
    PathsConfig
        Fully resolved filesystem paths.
    """

    logger.info(
        "Resolving filesystem paths."
    )
    outputs = project_root / "outputs"

    ontology_root = project_root/ "annotation_pipeline"/ "models" / "ontology"
    
    paths = PathsConfig(
        project_root=project_root,

        random_frames=project_root / "random_frames",

        ontology=ontology_root,

        ontology_file=ontology_root / "traffic_ontology_v2.json",

        ontology_index=ontology_root/ "traffic_ontology.index",

        ontology_metadata=ontology_root/ "traffic_ontology.pkl",

        prompts=project_root / "annotation_pipeline" / "prompts",

        outputs = outputs,

        logs = outputs / "logs",

        scene_cache = outputs / "scene_cache",

        ontology_cache = outputs / "ontology_cache",

        pipeline_cache = outputs / "pipeline_cache",

        annotations = outputs / "annotations",

        masks = outputs / "masks",

        visualizations = outputs / "visualizations",
    )

    logger.debug(
        "Resolved filesystem paths."
    )

    return paths

# ============================================================================
# Configuration Loading
# ============================================================================


def load_config(
    config_path: Path | str | None = None,
    project_root: Path | str | None = None,
) -> PipelineConfig:
    """
    Load the pipeline configuration from a config file.

    Parameters
    ----------
    config_path
        Optional path to config.

    project_root
        Optional override for the project root.

    Returns
    -------
    PipelineConfig
        Fully initialized configuration object.
    """
    logger.info(
        "Loading pipeline configuration."
    )
    config_path = (
        Path(config_path)
        if config_path is not None
        else _DEFAULT_CONFIG_PATH
    )

    if not config_path.is_file():

        raise FileNotFoundError(
            f"Configuration file not found: {config_path}"
        )

    with open(
        config_path,
        "r",
        encoding="utf-8",
    ) as file:

        raw: dict[str, Any] = json.load(file)

    raw_config = raw.get("annotation_pipeline", raw)

    logger.debug(
        "Configuration file successfully parsed."
    )
    # ----------------------------------------------------------------------
    # Project Root
    # ----------------------------------------------------------------------
    logger.info(
        "Initializing project root."
    )

    root = (
        Path(project_root).resolve()
        if project_root is not None
        else _find_project_root()
    )

    # ----------------------------------------------------------------------
    # Paths
    # ----------------------------------------------------------------------
    logger.info(
        "Initializing filesystem paths."
    )
    paths = _resolve_paths(root)

    # Optional ontology file for the ontology search (a file name in
    # annotation_pipeline/models/ontology, e.g. traffic_ontology_v3.json).
    # Its FAISS index is cached under the file's own name, so switching
    # files never loads an index built from another ontology.
    ontology_file = raw.get("ontology_reasoning", {}).get("ontology_file")
    if ontology_file:
        chosen = paths.ontology / ontology_file
        if not chosen.is_file():
            raise FileNotFoundError(f"ontology_reasoning.ontology_file not found: {chosen}")
        paths = replace(
            paths,
            ontology_file=chosen,
            ontology_index=paths.ontology / f"{chosen.stem}.index",
            ontology_metadata=paths.ontology / f"{chosen.stem}.pkl",
        )

    logger.info(
    "Initializing model configuration."
)

    models = ModelsConfig(

        scene_understanding_backend=raw["scene_understanding_backend"],

        scene_understanding_prompt=raw["scene_understanding_prompt"],

        grounding_backend=raw["grounding_backend"],

        segmentation_backend=raw["segmentation_backend"],

        gemma_model_id=raw["scene_understanding"]["gemma_model_id"],

        gemma4_model_id=raw["scene_understanding"]["gemma4_model_id"],

        qwen_model_id=raw["scene_understanding"]["qwen_model_id"],

        smolvlm_model_id=raw["scene_understanding"]["smolvlm_model_id"],

        embedding_model_id=raw["ontology_reasoning"]["embedding"]["model_id"],

        embedding_device=raw["ontology_reasoning"]["embedding"]["device"],

        save_index=raw["ontology_reasoning"]["save_index"],

        rebuild_index=raw["ontology_reasoning"]["rebuild_index"],

        top_k=raw["ontology_reasoning"].get("top_k", 10),

        locate_anything_model_id=raw["grounding"]["locate_anything_model_id"],

        sam2_model_id=raw["segmentation"]["sam2_model_id"],

        surface_segmentation_model_id=raw.get("surface_segmentation", {}).get(
            "model_id",
            "facebook/mask2former-swin-large-mapillary-vistas-semantic",
        ),
        surface_segmentation_classes=tuple(
            raw.get("surface_segmentation", {}).get("classes", [])
        ),
        surface_segmentation_max_side=int(
            raw.get("surface_segmentation", {}).get("max_side", 1280)
        ),
        surface_segmentation_marking_classes=tuple(
            raw.get("surface_segmentation", {}).get("marking_classes", [])
        ),
        detector_proposals=dict(raw.get("detector_proposals", {})),
        grounding_dino=dict(raw.get("grounding_dino", {})),
        vllm_url=raw["scene_understanding"].get("vllm_url", "http://127.0.0.1:8011/v1"),
        vllm_message_format=raw["scene_understanding"].get("vllm_message_format", "image_first"),
        scene_one_entry_per_kind=bool(raw["scene_understanding"].get("one_entry_per_kind", False)),
        signal_type_checkpoint=raw.get("signal_type", {}).get("checkpoint", ""),
        light_state_checkpoint=raw.get("light_state", {}).get("checkpoint", ""),
        two_wheeler_checkpoint=raw.get("two_wheeler", {}).get("checkpoint", ""),
    )

    # ----------------------------------------------------------------------
    # Pipeline Parameters
    # ----------------------------------------------------------------------
    logger.info(
        "Initializing pipeline parameters."
    )
    pipeline = PipelineParams(

        download_random_frames=raw["download_random_frames"],

        run_scene_understanding=raw["run_scene_understanding"],
        run_ontology_reasoning=raw["run_ontology_reasoning"],
        run_prompt_builder=raw["run_prompt_builder"],
        run_grounding=raw["run_grounding"],
        run_segmentation=raw["run_segmentation"],
        run_annotation=raw["run_annotation"],
        run_semantic_verification=raw["run_semantic_verification"],
        run_yolo_training=raw["run_yolo_training"],
        run_yolo_inference=raw["run_yolo_inference"],

        save_intermediate_cache=raw["save_intermediate_cache"],
        save_pipeline_cache=raw["save_pipeline_cache"],
        save_raw_outputs=raw["save_raw_outputs"],
        save_visualizations=raw["save_visualizations"],

        num_images=raw["num_images"],
        gemma_batch_size=raw["gemma_batch_size"],
        locate_anything_batch_size=raw["locate_anything_batch_size"],
        interval_seconds=raw["interval_seconds"],

        confidence_threshold=raw["confidence_threshold"],
        max_objects_per_image=raw["max_objects_per_image"],

        benchmark=raw["benchmark"],
        supported_image_extensions=(".png", ".jpg", ".jpeg", ".webp"),

        run_surface_segmentation=raw.get("run_surface_segmentation", False),
        run_conflict_check=raw.get("run_conflict_check", True),
        verification_skip_kinds=tuple(raw.get("verification_skip_kinds", ()) or ()),
        verification_skip_detector_added=tuple(raw.get("verification_skip_detector_added", ()) or ()),
        verification_parallel_questions=int(raw.get("verification_parallel_questions", 16)),
        verification_parallel_frames=int(raw.get("verification_parallel_frames", 1)),
        grounding_retry=bool(raw.get("grounding_retry", True)),
        ontology_matching=str(raw.get("ontology_matching", "embedding") or "embedding"),
        read_sign_text=bool(raw.get("read_sign_text", False)),
        sign_text_min_side=float(raw.get("sign_text_min_side", 24.0)),
        sign_text_parallel_questions=int(raw.get("sign_text_parallel_questions", 16)),
        dataset_version=str(raw.get("dataset_version", "") or ""),
        run_signal_type=raw.get("run_signal_type", True),
        run_light_state=raw.get("run_light_state", True),
        run_two_wheeler=raw.get("run_two_wheeler", True),
        run_occupant_check=raw.get("run_occupant_check", True),
        run_detector_proposals=bool(
            raw.get("detector_proposals", {}).get("enabled", False)
        ),
    )

    # ----------------------------------------------------------------------
    # Logging
    # ----------------------------------------------------------------------
    logger.info(
        "Initializing logging configuration."
    )
    logging_config = LoggingConfig(
        **raw_config.get("logging", {})
    )

    # ----------------------------------------------------------------------
    # Random Frame Sampler
    # ----------------------------------------------------------------------

    sampler = RandomFrameSamplerConfig(

        frames=raw["frames"],

        videos=raw["videos"],

        mapping=raw["mapping"],

        interval_seconds=raw["interval_seconds"],

        base_url=raw["base_url"],

        delete_downloaded_videos=raw["delete_downloaded_videos"],

        logger_level=raw["logger_level"],

        num_images=raw["num_images"],

        local_output_root=raw["local_output_root"],

        day_nights=tuple(raw["DAY_NIGHTS"]),

        gold_channels=raw.get("gold_channels", "") or "",

        vehicles=tuple(raw["VEHICLES"]),

        video_ids=tuple(raw["VIDEO_IDS"]),

        location_tree=raw["LOCATION_TREE"],
    )

    # ----------------------------------------------------------------------
    # Final Configuration
    # ----------------------------------------------------------------------

    config = PipelineConfig(

        paths=paths,

        models=models,

        pipeline=pipeline,

        logging=logging_config,

        sampler=sampler,
    )

    logger.info(
        "Pipeline configuration loaded successfully from '{}'.",
        config_path,
    )

    logger.info(
        "Project root resolved to '{}'.",
        root,
    )
    logger.info(
        "Configuration initialization complete."
    )
    return config

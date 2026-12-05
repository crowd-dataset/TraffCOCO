# Student experiment

Do teacher labels train a detector as well as human labels do? The same
detector is trained twice on the same Mapillary Vistas **training** images,
once on TraffCOCO teacher labels and once on the human Vistas labels, both
mapped to the Vistas evaluation groups, and both are scored on the Vistas
**validation** images with `evaluation/vistas/score_groups.py`.

1. Run the pipeline on a sample of Vistas training frames (1920 px wide).
2. `make_yolo_dataset.py teacher ...` builds the teacher dataset and `ids.txt`;
   `make_yolo_dataset.py vistas --ids ids.txt ...` builds the human-label
   dataset for the same images.
3. Train the same Ultralytics model on each (`yolo detect train data=.../data.yaml ...`).
4. `predict_groups.py` writes each model's boxes on the validation frames;
   the score threshold is picked by a sweep, as for the zero-shot baselines.

**Status (2026-12-04): done** on 2,000 Vistas training images. YOLO26m
(1,280 px, up to 80 epochs, batch 8, seed 0) was trained once on the teacher
labels and once on the human labels of the same images. Both were scored on
the 1,397 held-out Vistas validation images and on the 500 IDD frames
(`predict_groups.py --images` for frames other than Vistas); intervals come
from `evaluation/bootstrap_ci.py FILE@T`. For objects >= 24 px, the
teacher-label student reaches F1 0.747 on Vistas and 0.635 on IDD; the
human-label student reaches 0.777 and 0.671. See
[docs/results.md](../../docs/results.md).

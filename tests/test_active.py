from glyph_style.active import select_active_queue, select_label_audit_queue
from glyph_style.schema import Prediction, Sample


def test_select_active_queue_prioritises_uncertain_and_caps_per_group():
    samples = [
        # Uniform dictionary with 5 easy high-confidence crops -> should be filtered out (> 0.85)
        *[Sample(id=f"easy{i}", image="x.png", style="unassessed", group_id="dictA") for i in range(5)],
        # 4 uncertain crops in dictB -> capped to max_per_group=2
        *[Sample(id=f"unc{i}", image="x.png", style="unassessed", group_id="dictB") for i in range(4)],
        # 1 crop where model disagrees with existing document label -> highest priority
        Sample(id="dis1", image="x.png", style="regular", group_id="docC"),
    ]
    preds = [
        *[
            Prediction(id=f"easy{i}", style="ming", probabilities={"ming": 0.96, "regular": 0.04})
            for i in range(5)
        ],
        Prediction(id="unc0", style="ming", probabilities={"ming": 0.51, "regular": 0.49}),
        Prediction(id="unc1", style="ming", probabilities={"ming": 0.55, "regular": 0.45}),
        Prediction(id="unc2", style="ming", probabilities={"ming": 0.65, "regular": 0.35}),
        Prediction(id="unc3", style="ming", probabilities={"ming": 0.72, "regular": 0.28}),
        Prediction(id="dis1", style="running", probabilities={"running": 0.91, "regular": 0.09}),
    ]
    queue = select_active_queue(samples, preds, max_per_group=2, max_confidence=0.85)
    ids = [q.sample.id for q in queue]
    assert ids[0] == "dis1"
    assert ids[1:] == ["unc0", "unc1"]
    assert all(not i.startswith("easy") for i in ids)


def test_select_active_queue_caps_multi_volume_corpus():
    samples = [
        Sample(id=f"kx{i}", image="x.png", style="unassessed", group_id=f"kx:vol{i}", corpus="kangxi")
        for i in range(6)
    ]
    preds = [
        Prediction(id=f"kx{i}", style="ming", probabilities={"ming": 0.6, "regular": 0.4})
        for i in range(6)
    ]
    queue = select_active_queue(samples, preds, max_per_group=3, max_per_corpus=2, max_confidence=0.85)
    assert len(queue) == 2


def test_select_label_audit_queue_catches_high_conf_non_adjacent():
    samples = [
        Sample(id="ok_adj", image="x.png", style="running", group_id="g1"),
        Sample(id="bad_far", image="x.png", style="seal", group_id="g2"),
    ]
    preds = [
        Prediction(id="ok_adj", style="cursive", probabilities={"cursive": 0.95, "running": 0.05}),
        Prediction(id="bad_far", style="cursive", probabilities={"cursive": 0.96, "seal": 0.04}),
    ]
    flagged = select_label_audit_queue(samples, preds, min_confidence=0.90)
    assert [f.sample.id for f in flagged] == ["bad_far"]

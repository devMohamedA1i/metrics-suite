import json

from ml_metrics_suite import average_precision, classification_report, roc_auc
from ml_metrics_suite.cli import main

LABELS = [0, 0, 1, 1]
PERFECT = [0.1, 0.2, 0.8, 0.9]
MESSY = [0.9, 0.1, 0.8, 0.2]


def test_auc_known_values():
    assert roc_auc(LABELS, PERFECT) == 1.0
    assert roc_auc(LABELS, MESSY) == 0.5
    assert average_precision(LABELS, PERFECT) == 1.0


def test_report_fields():
    report = classification_report(LABELS, PERFECT)
    assert report["accuracy"] == 1.0
    assert report["f1"] == 1.0
    assert report["brier"] < 0.1
    assert report["ece"] < 0.2


def test_cli(tmp_path, capsys):
    data = tmp_path / "d.jsonl"
    data.write_text(
        "\n".join(
            json.dumps({"label": y, "score": s}) for y, s in zip(LABELS, PERFECT, strict=True)
        )
    )
    assert main([str(data), "--json"]) == 0
    payload = json.loads(capsys.readouterr().out)
    assert payload["roc_auc"] == 1.0

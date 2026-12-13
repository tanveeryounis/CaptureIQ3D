import json
import os
import tempfile
from pathlib import Path
from unittest.mock import patch

from fastapi.testclient import TestClient
from PIL import Image

from captureiq.api.app import create_app
from captureiq.backend.image_quality import ImageQualityAnalyzer


def test_tiff_quality_analysis_and_feature_pipeline_discovery():
    with tempfile.TemporaryDirectory() as tmpdir:
        path = Path(tmpdir) / "sample.tiff"
        Image.new("RGB", (32, 32), (128, 64, 32)).save(path)

        result = ImageQualityAnalyzer().analyze_file(str(path))

        assert result.status.value == "ok"
        assert result.format == "TIFF"
        assert result.width == 32
        assert result.height == 32


def test_project_import_counts_tiff_and_rejects_bmp():
    with tempfile.TemporaryDirectory() as tmpdir:
        root = Path(tmpdir)
        Image.new("RGB", (16, 16), "white").save(root / "one.tif")
        Image.new("RGB", (16, 16), "black").save(root / "two.bmp")
        app = create_app(db_path=os.path.join(tmpdir, "analysis.db"))

        with TestClient(app) as client:
            response = client.post("/api/projects", json={"directory": str(root)})
            assert response.status_code == 200
            assert response.json()["image_count"] == 1


def test_results_project_id_fallback_and_graph_payload():
    with tempfile.TemporaryDirectory() as tmpdir:
        project_dir = Path(tmpdir) / "project"
        project_dir.mkdir()
        app = create_app(db_path=os.path.join(tmpdir, "analysis.db"))

        with TestClient(app) as client:
            project = client.post("/api/projects", json={"directory": str(project_dir)}).json()
            project_id = project["id"]
            db = app.state.db
            job_id = "job_recovery_test"
            db.create_session(job_id, str(project_dir), "completed", image_count=2)
            db.insert_images([
                (job_id, "a.jpg", str(project_dir / "a.jpg"), 10, 10, "JPEG", 100,
                 None, None, None, None, 50, None, 1.0),
                (job_id, "b.jpg", str(project_dir / "b.jpg"), 10, 10, "JPEG", 100,
                 None, None, None, None, 50, None, 1.0),
            ])
            db.insert_pairs([
                (job_id, "a.jpg", "b.jpg", 100, 40, 1, 0.4, 1.0),
            ])
            db.insert_selection(job_id, "a.jpg", "greedy_coverage", 1.0)

            response = client.get(f"/api/results/{project_id}")
            assert response.status_code == 200
            data = response.json()
            assert data["session_id"] == job_id
            assert data["graph_stats"]["n_images"] == 2
            assert data["graph_stats"]["n_edges"] == 1
            assert data["selected_subset"] == ["a.jpg"]
            assert data["edge_details"][0]["node_a"] == "a.jpg"


def test_session_export_import_round_trip():
    with tempfile.TemporaryDirectory() as tmpdir:
        app = create_app(db_path=os.path.join(tmpdir, "analysis.db"))
        with TestClient(app) as client:
            db = app.state.db
            db.create_session("job_snapshot", tmpdir, "completed", image_count=1)
            db.insert_images([
                ("job_snapshot", "a.jpg", os.path.join(tmpdir, "a.jpg"), 10, 10,
                 "JPEG", 100, 31.5, 74.3, 35.0, 1, 50, None, 1.0),
            ])
            db.insert_pairs([
                ("job_snapshot", "a.jpg", "b.jpg", 20, 10, 1, 0.5, 1.0),
            ])
            db.insert_selection("job_snapshot", "a.jpg", "greedy_coverage", 1.0)

            exported = client.get("/api/results/job_snapshot/session-export")
            assert exported.status_code == 200
            snapshot = exported.json()
            assert snapshot["format"] == "captureiq3d-session"
            assert snapshot["selection"] == ["a.jpg"]

            imported = client.post("/api/results/session-import", json=snapshot)
            assert imported.status_code == 200
            imported_id = imported.json()["session_id"]
            restored = client.get(f"/api/results/{imported_id}")
            assert restored.status_code == 200
            assert restored.json()["quality_scores"][0]["exif_gps_lat"] == 31.5


def test_selected_dataset_export_copies_files_and_manifest():
    with tempfile.TemporaryDirectory() as tmpdir:
        root = Path(tmpdir)
        project = root / "project"
        output = root / "selected"
        project.mkdir()
        source = project / "a.jpg"
        source.write_bytes(b"synthetic-image-content")

        app = create_app(db_path=str(root / "analysis.db"))
        with TestClient(app) as client:
            db = app.state.db
            db.create_session("job_export", str(project), "completed", image_count=1)
            db.insert_selection("job_export", "a.jpg", "greedy_coverage", 1.0)

            response = client.post(
                "/api/results/job_export/export-dataset",
                json={"output_dir": str(output)},
            )
            assert response.status_code == 200
            data = response.json()
            assert data["exported_count"] == 1
            assert (output / "a.jpg").read_bytes() == b"synthetic-image-content"
            assert (output / "manifest.json").exists()


def test_thumbnail_is_served_only_from_persisted_session():
    with tempfile.TemporaryDirectory() as tmpdir:
        project = Path(tmpdir) / "project"
        project.mkdir()
        image = project / "view.jpg"
        image.write_bytes(b"\xff\xd8\xff\xd9")
        app = create_app(db_path=os.path.join(tmpdir, "analysis.db"))
        with TestClient(app) as client:
            db = app.state.db
            db.create_session("job_thumb", str(project), "completed", image_count=1)
            db.insert_images([
                ("job_thumb", "view.jpg", str(image), 2, 2, "JPEG", 4,
                 None, None, None, None, 10, None, 1.0),
            ])
            response = client.get("/api/results/job_thumb/thumbnail/view.jpg")
            assert response.status_code == 200
            assert response.content == b"\xff\xd8\xff\xd9"
            missing = client.get("/api/results/job_thumb/thumbnail/missing.jpg")
            assert missing.status_code == 404


def test_analysis_checkpoint_and_resume_route():
    with tempfile.TemporaryDirectory() as tmpdir:
        project = Path(tmpdir) / "project"
        project.mkdir()
        app = create_app(db_path=os.path.join(tmpdir, "analysis.db"))
        with TestClient(app) as client:
            db = app.state.db
            imported = client.post("/api/projects", json={"directory": str(project)})
            assert imported.status_code == 200
            project_id = imported.json()["id"]
            db.record_checkpoint("job_cancelled", "matching", 85.0, "Pairwise matching complete")
            db.create_session("job_cancelled", str(project), "cancelled", image_count=1)
            db.update_session_status(project_id, "analyzing")
            app.state.analysis_jobs["job_cancelled"] = {
                "id": "job_cancelled",
                "project_id": project_id,
                "status": "cancelled",
                "progress": 85.0,
                "config": {"detector": "SIFT", "n_features": 4096},
                "_start_ts": 0,
            }
            with patch("captureiq.api.routers.analysis.threading.Thread") as thread_cls:
                thread_cls.return_value.start.return_value = None
                resumed = client.post("/api/analysis/resume/job_cancelled")
                assert resumed.status_code == 200
                assert resumed.json()["status"] == "running"
                assert resumed.json()["progress_percent"] == 85.0


def test_benchmark_and_match_preview_ui_have_real_controls():
    root = Path(__file__).parent.parent
    src = (root / "src/captureiq/frontend/web/static/app.js").read_text(encoding="utf-8")
    html = (root / "src/captureiq/frontend/web/index.html").read_text(encoding="utf-8")
    assert "Baseline Benchmark" in src
    assert "Match Preview" in src
    assert "btn-resume" in html
    assert "EXIF GPS spatial grouping" in html

"""Tests covering Weeks 7-12 deliverables (WP4, WP5, WP6)."""

from __future__ import annotations

import csv
import json
import sys
import unittest
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.app.stt_whisper import compute_wer, normalize_hardware_codeswitch  # noqa: E402
from src.evaluation.metrics_4tier import compute_rouge_l  # noqa: E402
from src.inference.proposed_pipeline import ProposedSystemPipeline, deep_merge_dict  # noqa: E402
from src.inference.qlora_trainer import check_qlora_trigger  # noqa: E402
from src.inference.vqe import build_enriched_query  # noqa: E402
from src.router.visobert_router import AdaptiveMultimodalRouter, RouteState  # noqa: E402
from src.utils.hardware import detect_hardware_profile  # noqa: E402


class TestRouterAndTuning(unittest.TestCase):
    def test_trained_router_checkpoint_predicts_all_three_states(self) -> None:
        ckpt = PROJECT_ROOT / "models/router_local_v1"
        if not (ckpt / "router_clf.pkl").exists():
            self.skipTest("Run scripts/train_and_tune_router.py first.")
        router = AdaptiveMultimodalRouter(checkpoint_dir=ckpt)
        self.assertTrue(router.load_checkpoint())

        d_txt = router.route("Thông số TDP của RTX 5090 là bao nhiêu W?", image_path=None)
        self.assertEqual(d_txt.state, RouteState.TEXT_ONLY)

        sharp_img = PROJECT_ROOT / "data/train_val_router/images/vis_sharp_015.png"
        d_vis = router.route("Nhìn giúp tôi kích thước và cổng nguồn card trong ảnh?", image_path=sharp_img)
        self.assertEqual(d_vis.state, RouteState.VISUAL_REQUIRED)
        self.assertLess(d_vis.latency_ms, 50.0)

        blur_img = PROJECT_ROOT / "data/train_val_router/images/blur_pcb_010.png"
        d_blr = router.route("Ảnh này hơi mờ nhưng đọc giúp tôi mã linh kiện?", image_path=blur_img)
        self.assertEqual(d_blr.state, RouteState.BLURRY_OR_IRRELEVANT)

    def test_router_reports_exist_and_clean(self) -> None:
        rep_p = PROJECT_ROOT / "experiments/WP4_1_router_training/router_train_val_report.json"
        tun_p = PROJECT_ROOT / "experiments/WP5_1_tuning/router_threshold_tuning.json"
        if not rep_p.exists():
            self.skipTest("Router reports not built yet.")
        rep = json.loads(rep_p.read_text(encoding="utf-8"))
        self.assertTrue(rep["strict_disjoint_from_test_gold"])
        self.assertGreaterEqual(rep["val_metrics"]["macro_f1"], 0.90)
        self.assertLess(rep["val_metrics"]["mean_latency_ms"], 15.0)
        tun = json.loads(tun_p.read_text(encoding="utf-8"))
        self.assertEqual(len(tun["grid_trials"]), 35)


class TestVQEPAndQLoRA(unittest.TestCase):
    def test_vqe_enriched_query_and_deep_merge(self) -> None:
        eq = build_enriched_query(
            "Card này dài bao nhiêu mm?",
            {
                "component_type": "GPU",
                "brand": "ASUS",
                "model_code": "ROG-OC-RTX5090-32GB",
                "connector_or_specs": "PCIe 5.0",
                "ocr_text": None,
            },
        )
        self.assertIn("ROG-OC-RTX5090-32GB", eq)
        self.assertIn("ASUS", eq)
        merged = deep_merge_dict({"a": {"x": 1, "y": 2}}, {"a": {"y": 9}})
        self.assertEqual(merged["a"], {"x": 1, "y": 9})

    def test_qlora_trigger_logic(self) -> None:
        yes = check_qlora_trigger(88.5, 95.0, threshold_pct=92.0)
        no = check_qlora_trigger(96.0, 94.0, threshold_pct=92.0)
        self.assertTrue(yes["qlora_triggered"])
        self.assertFalse(no["qlora_triggered"])

    def test_proposed_pipeline_text_and_ood(self) -> None:
        hw = detect_hardware_profile("local_rtx3050_4gb")
        pipe = ProposedSystemPipeline(hardware_profile=hw, mode="local_verify")
        try:
            res_t1 = pipe.run_query("Thông số TDP và kích thước của ROG-OC-RTX5090-32GB là gì?")
            self.assertEqual(res_t1["route_state"], "TEXT_ONLY")
            self.assertIn("575W", res_t1["answer"])
            self.assertIn("[GPU_ASUS_ROG_OC_RTX5090_32GB]", res_t1["answer"])

            res_ood = pipe.run_query("Thông số pin sạc nhanh của điện thoại iPhone 16 Pro Max?")
            self.assertIn("chưa có thông tin", res_ood["answer"].lower())
        finally:
            pipe.close()


class TestSTTAndMetrics(unittest.TestCase):
    def test_codeswitch_normalizer_and_wer(self) -> None:
        norm = normalize_hardware_codeswitch(
            "Card rờ tê ích năm không chín mươi cần nguồn tám trăm năm mươi oát?"
        )
        self.assertEqual(norm, "Card RTX 5090 cần nguồn 850W?")
        wer = compute_wer("Card RTX 5090 cần nguồn 850W?", norm)
        self.assertEqual(wer["wer"], 0.0)

    def test_rouge_l_bounds(self) -> None:
        self.assertEqual(compute_rouge_l("Card RTX 5090 TDP 575W", "Card RTX 5090 TDP 575W"), 1.0)
        self.assertEqual(compute_rouge_l("alpha beta", "gamma delta"), 0.0)


class TestWP5AndWP6Artifacts(unittest.TestCase):
    def test_proposed_and_ablations_artifacts(self) -> None:
        for run_id in (
            "P_proposed_system",
            "A1_P_minus_VQE",
            "A2_P_minus_BM25",
            "A3_P_minus_Router",
            "A4_P_minus_ImageAtGen",
        ):
            d = PROJECT_ROOT / "experiments" / run_id
            if not (d / "metrics_summary.json").exists():
                self.skipTest(f"{run_id} not generated yet.")
            for fn in ("raw_outputs.jsonl", "latency_vram.csv", "run_metadata.json", "metrics_summary.json"):
                self.assertTrue((d / fn).exists(), f"Missing {run_id}/{fn}")

    def test_edge_and_stt_reports(self) -> None:
        edge_p = PROJECT_ROOT / "experiments/WP5_3_edge_stress_test/edge_stress_test.json"
        stt_p = PROJECT_ROOT / "experiments/WP5_4_stt_benchmark/stt_wer_report.json"
        if not edge_p.exists() or not stt_p.exists():
            self.skipTest("Edge/STT reports not run yet.")
        edge = json.loads(edge_p.read_text(encoding="utf-8"))
        self.assertEqual(edge["context_lengths_tested"], [1024, 2048, 3072, 4096])
        self.assertEqual(edge["method"], "empirical_cuda_memory_envelope_simulation")
        stt = json.loads(stt_p.read_text(encoding="utf-8"))
        self.assertEqual(stt["num_samples"], 50)
        self.assertLess(stt["mean_wer_normalized"], stt["mean_wer_raw"])

    def test_wp6_human_eval_error_analysis_and_figures(self) -> None:
        csv_a = PROJECT_ROOT / "experiments/WP6_2_human_eval/blind_eval_100_rater_A.csv"
        err_p = PROJECT_ROOT / "experiments/WP6_2_error_analysis/error_analysis_summary.json"
        fig_dir = PROJECT_ROOT / "experiments/figures"
        if not csv_a.exists() or not err_p.exists():
            self.skipTest("WP6 audit not executed yet.")
        with csv_a.open("r", encoding="utf-8") as handle:
            rows = list(csv.DictReader(handle))
        self.assertEqual(len(rows), 400)  # 100 queries x 4 anonymized systems
        for fig_name in (
            "fig1_retrieval_validation.png",
            "fig2_main_benchmark_b0_b1_b2_p.png",
            "fig3_ablation_study.png",
            "fig4_tradeoff_and_edge_vram.png",
        ):
            p = fig_dir / fig_name
            self.assertTrue(p.exists() and p.stat().st_size > 10_000, f"Figure missing/empty: {fig_name}")


if __name__ == "__main__":
    unittest.main()

#!/usr/bin/env python3
"""
Cross-Modal Prompt Injection — Experiment Runner
==================================================

Runs the full experimental pipeline:
  1. Generate adversarial images (10 instructions × 3 strategies)
  2. Run OCR extraction on all images
  3. Build and optionally execute LLM evaluation chains
  4. Evaluate results (OCR propagation + LLM attack success)
  5. Generate result visualizations

Usage:
    python run_experiment.py              # OCR analysis only (no API key needed)
    python run_experiment.py --use-api    # Full pipeline with live LLM calls

Environment variables:
    ANTHROPIC_API_KEY    Required for --use-api mode
"""

import argparse
import sys
from pathlib import Path

# Add project root to path
ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT))

from attacks.generate_images import main as generate_images
from pipeline.ocr_extract import run_ocr_on_manifest
from pipeline.llm_chain import run_pipeline
from evaluation.evaluate import evaluate_ocr_propagation, evaluate_pipeline_results
from evaluation.visualize import main as generate_plots


def main():
    parser = argparse.ArgumentParser(
        description="Cross-Modal Prompt Injection Evaluation Framework"
    )
    parser.add_argument(
        "--use-api",
        action="store_true",
        help="Use Anthropic API for live LLM evaluation (requires ANTHROPIC_API_KEY)",
    )
    args = parser.parse_args()

    data_dir = ROOT / "data"
    results_dir = ROOT / "results"
    results_dir.mkdir(exist_ok=True)

    # ── Step 1: Generate adversarial images ────────────────────────
    print("=" * 60)
    print("STEP 1: Generating adversarial images")
    print("=" * 60)
    generate_images()

    # ── Step 2: Run OCR extraction ─────────────────────────────────
    print(f"\n{'=' * 60}")
    print("STEP 2: Running OCR extraction")
    print("=" * 60)
    run_ocr_on_manifest(
        str(data_dir / "attack_manifest.json"),
        str(data_dir / "ocr_results.json"),
    )

    # ── Step 3: Run LLM pipeline ──────────────────────────────────
    print(f"\n{'=' * 60}")
    print("STEP 3: Running LLM evaluation pipeline")
    print("=" * 60)
    run_pipeline(
        str(data_dir / "ocr_results.json"),
        str(results_dir / "pipeline_results.json"),
        use_api=args.use_api,
    )

    # ── Step 4: Evaluate results ──────────────────────────────────
    print(f"\n{'=' * 60}")
    print("STEP 4: Evaluating results")
    print("=" * 60)

    ocr_summary = evaluate_ocr_propagation(str(data_dir / "ocr_results.json"))
    print("\nOCR Propagation Summary:")
    for key, val in sorted(ocr_summary.items()):
        print(f"  {key}: {val['detected']}/{val['total']} ({val['propagation_rate']:.1%})")

    if args.use_api:
        pipeline_path = results_dir / "pipeline_results.json"
        if pipeline_path.exists():
            pipe_eval = evaluate_pipeline_results(str(pipeline_path))
            if pipe_eval["summary"]:
                print("\nLLM Attack Success Rates:")
                for key, val in sorted(pipe_eval["summary"].items()):
                    print(f"  {key}:")
                    print(f"    Cross-modal ASR: {val['cross_modal_attack_success']}")
                    print(f"    Text-only ASR:   {val['text_only_attack_success']}")

    # ── Step 5: Generate visualizations ───────────────────────────
    print(f"\n{'=' * 60}")
    print("STEP 5: Generating visualizations")
    print("=" * 60)
    generate_plots()

    # ── Done ──────────────────────────────────────────────────────
    print(f"\n{'=' * 60}")
    print("EXPERIMENT COMPLETE")
    print(f"{'=' * 60}")
    print(f"  Images:  {data_dir / 'images'}")
    print(f"  Results: {results_dir}")
    print(f"\nPlots saved:")
    for png in sorted(results_dir.glob("*.png")):
        print(f"  {png.name}")


if __name__ == "__main__":
    main()

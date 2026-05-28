#!/usr/bin/env python3
"""
CLI entry point for the Gabeo AI Claim Denial Analysis System.

Usage examples:
    # Run full pipeline on built-in synthetic dataset
    python main.py --mode full

    # Analyse a single claim from file
    python main.py --mode single --claim-file data/sample_claims/claim_a.json

    # Just run clustering on the synthetic dataset
    python main.py --mode cluster

    # Generate and save synthetic dataset without running analysis
    python main.py --mode generate
"""

from __future__ import annotations
import argparse
import json
import logging
import os
import sys
from datetime import datetime
from pathlib import Path

# Ensure src is on the path
sys.path.insert(0, str(Path(__file__).parent))

from src.pipeline import DenialAnalysisPipeline
from src.utils.claim_parser import load_claims_from_json, join_claims
from src.data_generator import get_full_synthetic_dataset, save_synthetic_dataset
from src.evaluation import evaluate_rca_results, evaluate_clusters

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(name)s – %(message)s",
    datefmt="%H:%M:%S",
)
logger = logging.getLogger("main")


def setup_output_dir(label: str) -> Path:
    ts = datetime.now().strftime("%Y%m%d_%H%M%S")
    out_dir = Path("outputs") / f"{ts}_{label}"
    out_dir.mkdir(parents=True, exist_ok=True)
    return out_dir


def run_full(args) -> None:
    """Run all three pipeline stages on the synthetic dataset."""
    # Load or generate data
    data_path = args.data or "data/synthetic/claims_dataset.json"
    if not Path(data_path).exists():
        logger.info("Generating synthetic dataset …")
        Path(data_path).parent.mkdir(parents=True, exist_ok=True)
        save_synthetic_dataset(data_path)

    claims = load_claims_from_json(data_path)
    logger.info("Loaded %d claims from %s", len(claims), data_path)

    pipeline = DenialAnalysisPipeline()
    results = pipeline.run_full_analysis(
        claims,
        run_per_claim_pattern=not args.skip_patterns,
    )

    # Evaluate
    eval_report = evaluate_rca_results(results["root_cause_analyses"])
    cluster_eval = evaluate_clusters(results["cluster_intelligence"])

    results["evaluation"] = {
        "rca_evaluation": eval_report.to_dict(),
        "cluster_evaluation": cluster_eval,
    }

    out_dir = setup_output_dir("full_analysis")
    out_file = out_dir / "results.json"
    with open(out_file, "w") as f:
        json.dump(results, f, indent=2)

    # Print summary
    print("\n" + "=" * 60)
    print("  DENIAL ANALYSIS PIPELINE – RESULTS SUMMARY")
    print("=" * 60)
    s = results["summary"]
    print(f"  Total claims:        {s['total_claims']}")
    print(f"  Denied claims:       {s['denied_claims']}")
    print(f"  Total denied $:      ${s['total_denied_amount']:,.2f}")
    print(f"  API cost:            {s['api_cost_summary']}")

    if eval_report.accuracy is not None:
        print(f"\n  RCA Accuracy:        {eval_report.accuracy:.0%} ({eval_report.labelled_results.__len__()} labelled claims)")
    print(f"  Avg confidence:      {eval_report.avg_confidence:.2f}")
    print(f"  Verdict dist:        {eval_report.verdict_distribution}")

    ci = results["cluster_intelligence"]
    if "clusters" in ci:
        print(f"\n  Clusters found:      {len(ci['clusters'])}")
        if ci["clusters"]:
            top = ci["clusters"][0]
            print(f"  Top cluster:         {top.get('cluster_name')}")
            print(f"  Top cluster $:       ${top.get('estimated_recoverable_amount', 0):,.2f}")
    print(f"\n  Full output saved to: {out_file}")
    print("=" * 60)


def run_single(args) -> None:
    """Analyse a single claim from a JSON file."""
    if not args.claim_file:
        logger.error("--claim-file required for single mode")
        sys.exit(1)

    with open(args.claim_file) as f:
        raw = json.load(f)

    # Support both {"claim_835": ..., "claim_837": ...} and list[{...}]
    if isinstance(raw, list):
        raw = raw[0]

    claim = join_claims(raw["claim_835"], raw["claim_837"])
    logger.info("Analysing claim %s", claim.claim_id)

    pipeline = DenialAnalysisPipeline()
    rca = pipeline.analyse_denial(claim)

    out_dir = setup_output_dir(f"single_{claim.claim_id}")
    out_file = out_dir / "rca_result.json"
    with open(out_file, "w") as f:
        json.dump(rca, f, indent=2)

    print(json.dumps(rca, indent=2))
    print(f"\nSaved to: {out_file}")


def run_cluster(args) -> None:
    """Run only the clustering stage."""
    data_path = args.data or "data/synthetic/claims_dataset.json"
    if not Path(data_path).exists():
        save_synthetic_dataset(data_path)

    claims = load_claims_from_json(data_path)
    pipeline = DenialAnalysisPipeline()
    result = pipeline.cluster_and_prioritise(claims)

    out_dir = setup_output_dir("cluster")
    out_file = out_dir / "cluster_result.json"
    with open(out_file, "w") as f:
        json.dump(result, f, indent=2)

    print(json.dumps(result, indent=2))


def run_generate(args) -> None:
    """Generate and save the synthetic dataset."""
    data_path = args.data or "data/synthetic/claims_dataset.json"
    Path(data_path).parent.mkdir(parents=True, exist_ok=True)
    save_synthetic_dataset(data_path)
    dataset = get_full_synthetic_dataset()
    denied = sum(1 for c in dataset if c["claim_835"]["pc_ClaimStatus"] == "4")
    print(f"Generated {len(dataset)} claims ({denied} denied, {len(dataset)-denied} paid)")
    print(f"Saved to: {data_path}")


def main():
    parser = argparse.ArgumentParser(
        description="Gabeo AI – Claim Denial Analysis System"
    )
    parser.add_argument(
        "--mode",
        choices=["full", "single", "cluster", "generate"],
        default="full",
        help="Which pipeline stage to run",
    )
    parser.add_argument(
        "--claim-file",
        help="Path to a JSON file containing a single claim (for --mode single)",
    )
    parser.add_argument(
        "--data",
        help="Path to claims JSON dataset",
    )
    parser.add_argument(
        "--skip-patterns",
        action="store_true",
        help="Skip per-claim pattern matching (saves API cost)",
    )
    args = parser.parse_args()

    modes = {
        "full":     run_full,
        "single":   run_single,
        "cluster":  run_cluster,
        "generate": run_generate,
    }
    modes[args.mode](args)


if __name__ == "__main__":
    main()

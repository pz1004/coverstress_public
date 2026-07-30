"""Supported command-line interface for CoverStress v0.2."""

from __future__ import annotations

import argparse
import importlib
from pathlib import Path


def _dependency_status(name: str) -> str:
    try:
        importlib.import_module(name)
    except Exception as exc:  # pragma: no cover - diagnostic boundary
        return f"broken ({exc.__class__.__name__}: {exc})"
    return "ok"


def doctor() -> int:
    dependencies = ("numpy", "pandas", "scipy", "sklearn", "yaml")
    failed = []
    for dependency in dependencies:
        status = _dependency_status(dependency)
        print(f"{dependency}: {status}")
        if status != "ok":
            failed.append(dependency)
    return 1 if failed else 0


def _add_cifar_options(parser: argparse.ArgumentParser) -> None:
    parser.add_argument(
        "--base-model",
        required=True,
        choices=["vision_resnet50", "vision_vit_b16"],
    )
    parser.add_argument(
        "--output-root",
        type=Path,
        default=Path("data/processed/vision"),
    )
    parser.add_argument(
        "--split-dir",
        type=Path,
        default=Path("coverstress/datasets/splits"),
    )
    parser.add_argument(
        "--backend",
        choices=["torchvision", "pixel_stats"],
        default="torchvision",
    )
    parser.add_argument(
        "--weights",
        default="default",
        help="Torchvision weight enum name, 'default', or 'none'.",
    )
    parser.add_argument("--batch-size", type=int, default=128)
    parser.add_argument("--device", default="cpu")
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--source-count", action="append", default=None)
    parser.add_argument("--max-source-samples", type=int, default=None)


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="coverstress",
        description="Fail-closed evaluation software for conformal prediction.",
    )
    commands = parser.add_subparsers(dest="command", required=True)
    commands.add_parser("doctor", help="Check supported runtime dependencies.")

    run_parser = commands.add_parser("run-group", help="Run one experiment manifest.")
    run_parser.add_argument("--config", required=True, type=Path)
    run_parser.add_argument("--output", required=True, type=Path)

    aggregate_parser = commands.add_parser(
        "aggregate",
        help="Aggregate result JSON records.",
    )
    aggregate_parser.add_argument("--results", required=True, type=Path)
    aggregate_parser.add_argument("--output", required=True, type=Path)

    evidence_parser = commands.add_parser(
        "evidence-manifest",
        help="Freeze one explicit fail-closed evidence universe.",
    )
    evidence_parser.add_argument("--result-root", action="append", required=True, type=Path)
    evidence_parser.add_argument("--expected-cells", required=True, type=Path)
    evidence_parser.add_argument("--source", action="append", required=True, type=Path)
    evidence_parser.add_argument(
        "--universe",
        required=True,
        choices=["diagnostic", "confirmatory", "release", "full"],
    )
    evidence_parser.add_argument("--output", required=True, type=Path)
    evidence_parser.add_argument(
        "--bundle-root",
        type=Path,
        default=None,
        help="Store all manifest paths relative to this portable bundle root.",
    )
    evidence_parser.add_argument("--assert-pass", action="store_true")

    gate_parser = commands.add_parser(
        "evaluation-gate",
        help="Apply a versioned escalation gate to frozen evidence.",
    )
    gate_parser.add_argument("--evidence-manifest", required=True, type=Path)
    gate_parser.add_argument("--gate-spec", required=True, type=Path)
    gate_parser.add_argument(
        "--fidelity-verified-method",
        action="append",
        default=[],
        dest="fidelity_verified_methods",
    )
    gate_parser.add_argument("--output", required=True, type=Path)
    gate_parser.add_argument("--assert-pass", action="store_true")

    analysis_parser = commands.add_parser(
        "analyze-evidence",
        help="Build paired analyses from one included evidence universe.",
    )
    analysis_parser.add_argument("--evidence-manifest", required=True, type=Path)
    analysis_parser.add_argument("--output-dir", required=True, type=Path)

    fidelity_parser = commands.add_parser(
        "method-fidelity",
        help="Evaluate published-headline reproduction tolerances.",
    )
    fidelity_parser.add_argument("--evidence", required=True, type=Path)
    fidelity_parser.add_argument("--output", required=True, type=Path)
    fidelity_parser.add_argument("--assert-all", action="store_true")

    validation_parser = commands.add_parser(
        "validate-infrastructure",
        help="Execute a versioned valid-control and fault-injection suite.",
    )
    validation_parser.add_argument("--fault-spec", required=True, type=Path)
    validation_parser.add_argument("--output", required=True, type=Path)

    reproduction_parser = commands.add_parser(
        "reproduce-case-study",
        help="Run the portable 480-cell case study from installed package resources.",
    )
    reproduction_parser.add_argument("--workspace-root", required=True, type=Path)
    reproduction_parser.add_argument("--cifar10c-archive", type=Path, default=None)
    reproduction_parser.add_argument("--cifar10-archive", type=Path, default=None)
    reproduction_parser.add_argument("--folktables-snapshot-root", type=Path, default=None)
    reproduction_parser.add_argument("--device", default="cpu")
    reproduction_parser.add_argument("--batch-size", type=int, default=128)
    reproduction_parser.add_argument("--plan-only", action="store_true")

    comparison_parser = commands.add_parser(
        "compare-evidence-bundles",
        help="Compare two portable evidence bundles on scientific keys and estimands.",
    )
    comparison_parser.add_argument("--reference-bundle", required=True, type=Path)
    comparison_parser.add_argument("--candidate-bundle", required=True, type=Path)
    comparison_parser.add_argument("--output", required=True, type=Path)

    source_parser = commands.add_parser(
        "materialize-cifar10-source",
        help="Materialize the CIFAR-10 training feature cache and source roles.",
    )
    source_parser.add_argument("--clean-torchvision-root", required=True, type=Path)
    source_parser.add_argument("--download-clean", action="store_true")
    _add_cifar_options(source_parser)

    cifar_parser = commands.add_parser(
        "materialize-cifar10c",
        help="Materialize CIFAR-10-C feature caches and identity roles.",
    )
    cifar_parser.add_argument("--archive", required=True, type=Path)
    cifar_parser.add_argument("--clean-source-npz", type=Path, default=None)
    cifar_parser.add_argument("--clean-torchvision-root", type=Path, default=None)
    cifar_parser.add_argument("--download-clean", action="store_true")
    cifar_parser.add_argument("--severity", required=True, type=int, choices=range(6))
    cifar_parser.add_argument("--corruption", action="append", dest="corruptions")
    cifar_parser.add_argument("--target-count", action="append", default=None)
    cifar_parser.add_argument("--max-target-samples-per-corruption", type=int, default=None)
    _add_cifar_options(cifar_parser)
    return parser


def main(argv: list[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    if args.command == "doctor":
        return doctor()
    if args.command == "run-group":
        from coverstress.harness.run_group import run_group

        records = run_group(args.config, output=args.output)
        print(f"wrote {len(records)} record(s) to {args.output}")
        return 0
    if args.command == "aggregate":
        from coverstress.harness.aggregate import aggregate_results

        frame = aggregate_results(args.results, output=args.output)
        print(f"wrote {len(frame)} aggregate row(s) to {args.output}")
        return 0
    if args.command == "evidence-manifest":
        from coverstress.analysis.evidence_manifest import build_evidence_manifest

        manifest = build_evidence_manifest(
            result_roots=args.result_root,
            expected_cells=args.expected_cells,
            source_paths=args.source,
            output=args.output,
            universe=args.universe,
            bundle_root=args.bundle_root,
        )
        print(
            f"wrote evidence manifest status={manifest['inclusion_status']} "
            f"coverage={manifest['planned_to_observed_coverage']:.3f} to {args.output}"
        )
        return (
            1
            if args.assert_pass and manifest["inclusion_status"] != "included"
            else 0
        )
    if args.command == "evaluation-gate":
        from coverstress.analysis.evaluation import evaluate_gate

        gate = evaluate_gate(
            args.evidence_manifest,
            gate_spec=args.gate_spec,
            fidelity_verified_methods=args.fidelity_verified_methods,
            output=args.output,
        )
        print(f"wrote evaluation gate decision={gate['decision']} to {args.output}")
        return 1 if args.assert_pass and not gate["all_gates_pass"] else 0
    if args.command == "analyze-evidence":
        from coverstress.analysis.evaluation import build_analysis_bundle

        artifacts = build_analysis_bundle(
            args.evidence_manifest,
            output_dir=args.output_dir,
        )
        print(
            "wrote evidence analysis artifacts: "
            + ", ".join(str(path) for path in artifacts.values())
        )
        return 0
    if args.command == "method-fidelity":
        from coverstress.analysis.method_fidelity import evaluate_method_fidelity

        report = evaluate_method_fidelity(args.evidence, output=args.output)
        eligible = int(report["primary_comparison_eligible"].astype(bool).sum())
        print(
            f"wrote method-fidelity report with {eligible} eligible method(s) "
            f"to {args.output}"
        )
        return 1 if args.assert_all and eligible != len(report) else 0
    if args.command == "validate-infrastructure":
        from coverstress.analysis.fault_injection import (
            infrastructure_validation_passed,
            validate_infrastructure,
        )

        report = validate_infrastructure(args.fault_spec, output=args.output)
        passed = infrastructure_validation_passed(report)
        detected = int(report["detection_status"].astype(bool).sum())
        print(
            f"wrote infrastructure validation {detected}/{len(report)} passed "
            f"to {args.output}"
        )
        return 0 if passed else 1
    if args.command == "reproduce-case-study":
        from coverstress.workflows.case_study import (
            CaseStudyArtifacts,
            reproduce_case_study,
        )

        artifacts = reproduce_case_study(
            args.workspace_root,
            cifar10c_archive=args.cifar10c_archive,
            cifar10_archive=args.cifar10_archive,
            folktables_snapshot_root=args.folktables_snapshot_root,
            device=args.device,
            batch_size=args.batch_size,
            plan_only=args.plan_only,
        )
        if isinstance(artifacts, CaseStudyArtifacts):
            print(f"wrote portable case-study bundle to {artifacts.portable_bundle}")
        else:
            print(f"declared 480 scientific cells in {artifacts}")
        return 0
    if args.command == "compare-evidence-bundles":
        from coverstress.analysis.comparison import compare_evidence_bundles

        report = compare_evidence_bundles(
            args.reference_bundle,
            args.candidate_bundle,
            output=args.output,
        )
        print(f"wrote bundle comparison passes={report['passes']} to {args.output}")
        return 0 if report["passes"] else 1
    if args.command in {"materialize-cifar10-source", "materialize-cifar10c"}:
        from coverstress.datasets.split_builders import parse_split_counts
        from coverstress.datasets.vision_materialize import (
            CIFAR10C_CORRUPTIONS,
            materialize_cifar10_training_source,
            materialize_cifar10c_bundle,
        )

        source_counts = (
            None if args.source_count is None else parse_split_counts(args.source_count)
        )
        if args.command == "materialize-cifar10-source":
            source = materialize_cifar10_training_source(
                clean_torchvision_root=args.clean_torchvision_root,
                download_clean=args.download_clean,
                base_model_id=args.base_model,
                output_root=args.output_root,
                split_dir=args.split_dir,
                backend=args.backend,
                weights=args.weights,
                batch_size=args.batch_size,
                device=args.device,
                seed=args.seed,
                source_counts=source_counts,
                max_source_samples=args.max_source_samples,
                overwrite=False,
            )
            print(
                "wrote CIFAR-10 training source cache/split "
                f"source_n={source.source_n} source_cache={source.source_cache} "
                f"source_split={source.source_split_manifest}"
            )
            return 0
        target_counts = (
            None if args.target_count is None else parse_split_counts(args.target_count)
        )
        bundle = materialize_cifar10c_bundle(
            archive=args.archive,
            clean_source_npz=args.clean_source_npz,
            clean_torchvision_root=args.clean_torchvision_root,
            download_clean=args.download_clean,
            base_model_id=args.base_model,
            severity=args.severity,
            output_root=args.output_root,
            split_dir=args.split_dir,
            corruptions=args.corruptions or CIFAR10C_CORRUPTIONS,
            backend=args.backend,
            weights=args.weights,
            batch_size=args.batch_size,
            device=args.device,
            seed=args.seed,
            source_counts=source_counts,
            target_counts=target_counts,
            max_source_samples=args.max_source_samples,
            max_target_samples_per_corruption=args.max_target_samples_per_corruption,
            overwrite=False,
        )
        print(
            "wrote CIFAR-10-C caches/splits "
            f"source_n={bundle.source_n} target_n={bundle.target_n} "
            f"source_cache={bundle.source_cache} target_cache={bundle.target_cache} "
            f"source_split={bundle.source_split_manifest} "
            f"target_split={bundle.target_split_manifest}"
        )
        return 0
    parser.error(f"unsupported command: {args.command}")
    return 2


if __name__ == "__main__":
    raise SystemExit(main())

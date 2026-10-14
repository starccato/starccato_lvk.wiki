"""Staged faithful comparison. Run --help before any expensive stage."""
import argparse
import json
from pathlib import Path

from faithful_pilot.common import DEFAULT_OUT, verify, read_json, write_json


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, default=DEFAULT_OUT)
    sub = parser.add_subparsers(dest="command", required=True)
    continuous = sub.add_parser("continuous", help="Amended continuous-prior audit, controls and gated candidate study")
    continuous.add_argument("stage", choices=["audit", "preflight", "select", "reference", "calibrate", "evaluate", "summarize"])
    continuous.add_argument("--directory", type=Path, help="Fresh versioned directory for amended outputs")
    sub.add_parser("freeze", help="Verify archives and freeze identities/priors without scoring test data")
    check = sub.add_parser("verify")
    check.add_argument("--sources", action="store_true")
    sub.add_parser("fit-pca", help="Fit all frozen PCA candidates using training arrays only")
    train = sub.add_parser("train-vae", help="Train/resume one frozen candidate")
    train.add_argument("--dimension", type=int, required=True)
    train.add_argument("--seed", type=int, required=True)
    train.add_argument("--smoke-updates", type=int)
    train.add_argument("--extend", action="store_true")
    extension = sub.add_parser("extension-decision")
    extension.add_argument("--dimension", type=int, required=True)
    sub.add_parser("status")
    sub.add_parser("train-grid", help="Resume all 21 VAE fits and apply the predeclared extension rule")
    parity = sub.add_parser("preflight-parity", help="Direct Fourier/compact likelihood check on a frozen development case")
    parity.add_argument("--index", type=int, required=True)
    sub.add_parser("preflight-parity-all", help="Check all 12 development cases; does not launch nested sampling")
    sample = sub.add_parser("sample-development", help="One candidate coherent-evidence integration, not a ranking result")
    sample.add_argument("--index", type=int, required=True)
    sample.add_argument("--family", choices=["pca_smee", "pca_gaussian", "vae"], required=True)
    sample.add_argument("--dimension", type=int, required=True)
    sample.add_argument("--training-seed", type=int, default=0)
    sample.add_argument("--repeat", type=int, default=0)
    sample.add_argument("--nlive", type=int)
    sample.add_argument("--common-amplitude", action="store_true")
    sample.add_argument("--sampled-gaussian", action="store_true")
    args = parser.parse_args()
    if args.command == "continuous":
        from faithful_pilot.continuous import run, DEFAULT_CONTINUOUS
        result = run(args.stage, args.directory or DEFAULT_CONTINUOUS)
    elif args.command == "freeze":
        from faithful_pilot.data import freeze
        freeze(args.out)
        result = read_json(args.out / "data_audit.json")
    elif args.command == "verify":
        m = verify(args.out, sources=args.sources)
        result = dict(state=m["state"], artifacts=len(m["artifacts"]), sources=len(m["sources"]))
    elif args.command == "fit-pca":
        from faithful_pilot.models import fit_pcas
        result = fit_pcas(args.out)
    elif args.command == "train-vae":
        from faithful_pilot.train import train_one
        result = train_one(args.out, args.dimension, args.seed, args.smoke_updates, args.extend)
    elif args.command == "extension-decision":
        from faithful_pilot.train import extension_decision
        result = extension_decision(args.out, args.dimension)
    elif args.command == "train-grid":
        from faithful_pilot.train import train_one, extension_decision, load_vae, implementation_hash
        verify(args.out)
        cfg = read_json(args.out / "protocol.json")
        fits = []
        for dimension in cfg["vae_dimensions"]:
            initial = []
            for seed in cfg["training_seeds"]:
                base = args.out / "models" / f"vae_d{dimension}_seed{seed}"
                if (base / "fit_8000.json").exists():
                    _, _, record = load_vae(args.out, base / "fit_8000.json")
                    if record["implementation_sha256"] != implementation_hash():
                        raise ValueError("Training implementation changed; use a separate study output")
                    initial.append(record)
                else:
                    initial.append(train_one(args.out, dimension, seed))
            decision = extension_decision(args.out, dimension)
            final = [train_one(args.out, dimension, seed, extend=True) for seed in cfg["training_seeds"]] if decision["extend_all_seeds"] else initial
            fits.extend(final)
            write_json(args.out / "vae_candidates.json", fits)
        result = dict(state="VAE candidates fitted; evidence dimension selection pending", candidates=len(fits))
    elif args.command == "preflight-parity":
        from faithful_pilot.preflight import parity
        result = parity(args.out, args.index)
    elif args.command == "preflight-parity-all":
        from faithful_pilot.preflight import parity, freeze_preflight
        cases = freeze_preflight(args.out)["cases"]
        checks = [parity(args.out, i) for i in range(len(cases))]
        result = dict(cases=len(checks), passed=sum(r["passed"] for r in checks),
                      maximum_error=max(a["maximum_noise_marginal_loglike_error"] for r in checks for a in r["audits"].values()))
        write_json(args.out / "preflight_parity_summary.json", result)
    elif args.command == "sample-development":
        from faithful_pilot.sampling import sample_development
        result = sample_development(args.out, args.index, args.family, args.dimension, args.training_seed,
                                    args.repeat, args.common_amplitude, args.sampled_gaussian, args.nlive)
    else:
        verify(args.out)
        result = dict(data=read_json(args.out / "data_audit.json"),
                      pca_candidates=len(list((args.out / "models").glob("pca_*.json"))),
                      vae_fits=[str(p.relative_to(args.out)) for p in sorted((args.out / "models").glob("vae_*/fit_*.json"))],
                      evaluation="Not released: model selection and numerical/resource gates required")
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()

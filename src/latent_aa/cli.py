"""Fit saved layer representations and generate analysis figures."""
import argparse


def main(argv=None):
    parser = argparse.ArgumentParser(description="Archetypal analysis and figure generation for saved network layers.")
    sub = parser.add_subparsers(dest="command", required=True)
    demo = sub.add_parser("demo", help="Run a small synthetic example and save its figures")
    demo.add_argument("--output", default="results/example")
    analyze = sub.add_parser("analyze", help="Fit a folder of layers and save figures and tables")
    source = analyze.add_mutually_exclusive_group(required=True)
    source.add_argument("--layers", help="Training folder containing Layer*.npy (samples x features)")
    source.add_argument("--config", help="JSON configuration for multiple models; paths relative to the config")
    analyze.add_argument("--output", required=True)
    analyze.add_argument("--name", default="My model")
    analyze.add_argument("--pattern", default="Layer*.npy")
    analyze.add_argument("--counts", nargs="+", type=int, help="Default: 2-20. qualitative-k is always included.")
    analyze.add_argument("--repeats", type=int, default=10)
    analyze.add_argument("--subsets", type=int, default=5, help="Non-overlapping subsets; 0 disables subset fitting")
    analyze.add_argument("--qualitative-k", type=int, default=5)
    analyze.add_argument("--seed", type=int, default=1996)
    analyze.add_argument("--max-iter", type=int, default=1000)
    analyze.add_argument("--neighbors", type=int, default=5)
    analyze.add_argument("--test-examples", type=int, default=5)
    analyze.add_argument("--scaling", choices=["standard", "none"], default="standard")
    analyze.add_argument("--kind", choices=["custom", "pretrained"], default="custom")
    analyze.add_argument("--no-compare-layers", dest="compare_layers", action="store_false",
                        help="Disable coordinate-based comparisons when layer feature axes do not correspond")
    analyze.add_argument("--resume", action="store_true", help="Reuse completed fits with identical settings and inputs")
    for key in ["labels", "test-layers", "test-labels", "images", "test-images"]:
        analyze.add_argument("--" + key)
    figures = sub.add_parser("figures", help="Regenerate figures from saved fits")
    figures.add_argument("--results", required=True)
    fit = sub.add_parser("fit", help="Analyze a single samples-by-features .npy matrix")
    fit.add_argument("--features", required=True)
    fit.add_argument("--output", required=True)
    fit.add_argument("--counts", nargs="+", type=int, required=True)
    fit.add_argument("--repeats", type=int, default=10)
    fit.add_argument("--seed", type=int, default=1996)
    fit.add_argument("--max-iter", type=int, default=1000)
    for name in ["labels", "test-features", "test-labels"]:
        fit.add_argument("--" + name)
    plot = sub.add_parser("plot", help="Export a single-layer summary to PDF")
    plot.add_argument("--summary", required=True)
    plot.add_argument("--output", required=True)
    args = vars(parser.parse_args(argv))
    command = args.pop("command")
    try:
        if command == "demo":
            from .demo import run_demo
            run_demo(**args)
        elif command == "analyze":
            from .study import run_study
            run_study(**args)
        elif command == "figures":
            from .figures import generate_figures
            print(f"Saved figures to {generate_figures(**args)}")
        elif command == "fit":
            from .experiment import run
            print(f"Saved {run(**args)}")
        else:
            from .plotting import plot_summary
            plot_summary(**args)
    except (ValueError, OSError, TypeError, KeyError) as error:
        parser.error(str(error))

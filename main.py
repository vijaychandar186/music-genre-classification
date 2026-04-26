import argparse

from loguru import logger


def main() -> None:
    parser = argparse.ArgumentParser(description="Music genre classification pipeline")
    subparsers = parser.add_subparsers(dest="command", required=True)

    extract = subparsers.add_parser("extract", help="Extract audio features")
    extract.add_argument("--dataset", choices=["gtzan", "fma", "all"], default="all")

    pre = subparsers.add_parser("preprocess", help="Normalize and split features")
    pre.add_argument("--dataset", choices=["gtzan", "fma"], default="gtzan")

    tr = subparsers.add_parser("train", help="Train models with 5-fold CV")
    tr.add_argument("--dataset", choices=["gtzan", "fma"], default="gtzan")

    ev = subparsers.add_parser("evaluate", help="Evaluate on test set")
    ev.add_argument("--dataset", choices=["gtzan", "fma"], default="gtzan")

    args = parser.parse_args()

    if args.command == "extract":
        from src.extract_features import extract_fma, extract_gtzan
        if args.dataset in ("gtzan", "all"):
            extract_gtzan()
        if args.dataset in ("fma", "all"):
            extract_fma()

    elif args.command == "preprocess":
        from src.preprocess import preprocess
        preprocess(
            f"data/{args.dataset}_features.csv",
            f"data/{args.dataset}_processed",
        )

    elif args.command == "train":
        from src.train import train
        train(f"data/{args.dataset}_processed", f"models/{args.dataset}")

    elif args.command == "evaluate":
        from src.evaluate import evaluate
        evaluate(
            f"data/{args.dataset}_processed",
            f"models/{args.dataset}",
            f"data/{args.dataset}_results",
        )

    logger.info(f"Done: {args.command}")


if __name__ == "__main__":
    main()

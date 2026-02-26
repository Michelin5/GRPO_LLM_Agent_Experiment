from baseline_transformers import parse_args, run_evaluation


if __name__ == "__main__":
    config = parse_args()
    run_evaluation(config)

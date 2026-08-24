import fire

from src import cli


def fire_cli() -> fire.Fire:
    return fire.Fire(
        {
            "index": cli.index,
            "search": cli.search,
            "search_dataset": cli.search_dataset,
            "evaluate": cli.evaluate,
            "answer": cli.answer,
            "answer_dataset": cli.answer_dataset,
        }
    )


if __name__ == "__main__":
    fire_cli()

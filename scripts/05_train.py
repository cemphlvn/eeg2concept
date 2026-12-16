"""Train the decoder across participants and one decoder for each participant."""

from eeg2concept import config, dataset, decoder


def main():
    """Write the trained decoders to models/."""
    data = dataset.Responses.load()
    split = data.split(dataset.NEW_PEOPLE_NEW_CONCEPTS)
    decoder.train_across_people(data, split).save(config.MODELS / "across_people.npz")
    print("across people: saved", flush=True)
    for participant in config.PARTICIPANTS:
        split = data.split(dataset.SAME_PERSON_NEW_CONCEPTS, participant)
        model = decoder.train_own_model(data, split)
        model.save(config.MODELS / f"participant_{participant:02d}.npz")
        print(f"participant {participant}: saved", flush=True)


if __name__ == "__main__":
    main()

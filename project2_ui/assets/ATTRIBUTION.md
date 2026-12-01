# Bundled design assets

These assets are stored locally so the application does not contact an external service at runtime.

## Fonts

- Fraunces, copyright 2020 The Fraunces Project Authors. Original normal and italic variable fonts from [google/fonts](https://github.com/google/fonts/tree/main/ofl/fraunces).
- Be Vietnam Pro, copyright 2021 The Be Vietnam Pro Project Authors. Original fonts from [google/fonts](https://github.com/google/fonts/tree/main/ofl/bevietnampro).
- Both use the SIL Open Font License 1.1. Full notices accompany the font files in `fonts/*-OFL.txt`. Fonts are bundled unmodified.
- The older Newsreader asset remains available for existing exports; the interface uses only Fraunces and Be Vietnam Pro.

## Photographs

Three original maize-leaf photographs from [PlantVillage](https://huggingface.co/datasets/mohanty/PlantVillage), by Mohanty, Hughes and Salathé. Licensed under [CC BY-SA 3.0](https://creativecommons.org/licenses/by-sa/3.0/). Original files are redistributed unchanged; only their local filenames differ.

The source categories are healthy maize, common rust and northern leaf blight. The last photo is used only as an example of the UI's `Other` class, not as a verified mapping of the project's training labels.

These images are **external illustrations, not this project's training dataset**. The bundled MS/HS arrays are synthetic and are not paired sensor measurements of these leaves. Replacing the illustrations with the project's own dataset remains possible by replacing `samples/health.jpg`, `samples/rust.jpg` and `samples/other.jpg` and updating the source manifest.

Exact URLs, original filenames, original Git blob hashes and SHA-256 checksums are in `sources.json`. The sample ZIP export includes the source manifest and a license notice.

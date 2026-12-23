# Release permissions

The [FoundationDX Evaluation Software License Agreement](https://github.com/deRidderLab/FoundationDX/blob/main/LICENSE.md) limits use to academic research. Article 3 covers restrictions on redistribution, modification and publication of results. Article 4 lists the principal software dependencies and their licenses.

The BYOD wheel and Git checkout include the epoch-775 inference weights, model implementation, gene order, preprocessing statistics, and a synthetic reference. The original training checkpoint is a separate artifact and includes optimizer state.

The checksum-pinned preprocessing JSON retains the original training input path for provenance. Inference uses the bundled numerical statistics.

Gene-symbol inputs work with the bundled model. Ensembl inputs require an authorized copy of the specific mapping used in the paper. Keep user-supplied expression, outcomes, predictions, and fitted downstream models in your own workspace. [Optional Ensembl mapping](assets/mappings/README.md)

See the [publication checklist](https://github.com/deRidderLab/FoundationDX/blob/main/paper_release/PUBLICATION.md#before-making-the-repository-public) for checkpoint and artwork permissions, source-data terms and citation details.

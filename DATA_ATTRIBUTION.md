# Dataset attribution and adaptations

Kotzias, D. (2015). **Sentiment Labelled Sentences** [Dataset]. UCI Machine Learning Repository. https://doi.org/10.24432/C57604

Creators/paper: Dimitrios Kotzias, Misha Denil, Nando de Freitas, Padhraic Smyth. “From Group to Individual Labels using Deep Features”, KDD 2015.

Official source and license checked 23 November 2026: https://archive.ics.uci.edu/dataset/331/sentiment+labelled+sentences

UCI licenses the dataset under **Creative Commons Attribution 4.0 International**: https://creativecommons.org/licenses/by/4.0/ . This app includes only the IMDb movie-sentence subset, plus its original readme. Amazon/Yelp files are not used. Original source texts may contain offensive or disturbing language; they are not authored by this project.

Archive URL and SHA-256 are recorded in data/provenance.json. The selected source file is unchanged. Transformations: parse physical newline-delimited tab/label records; retain Unicode separators inside text; normalize case/whitespace for duplicate checks; drop all rows in conflicting-label groups; keep the first row of same-label duplicates; deterministic stratified split; train-only TF-IDF. Report error examples are reproduced as attributed dataset excerpts. No affiliation or endorsement is implied.

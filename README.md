# VeriTℓT

Code for **VeriTℓT: Execution-Guided Logical Content Selection and Round-Trip Verification for Table-to-Text Generation**.

This local release draft uses the archived project snapshot. It includes the logical-form executor, generation and evaluation scripts, and selected experiment configurations. The source still needs to be checked against the final server run before publication.

## Data and experiment artifacts

- LogicNLG: https://github.com/wenhuchen/LogicNLG
- Logic2Text: https://github.com/czyssrs/Logic2Text
- CONTLOG: https://github.com/microsoft/PLOG

The archived model checkpoints, raw labels and annotator responses are not included. Scripts that consume stored predictions or external checkpoints require those inputs separately. The final Direct 2 training configuration and paired bootstrap summary were recovered from the project server. The training log records 1,007 overlap exclusions and 7,536 examples passing the gold logical-form check. The logical-form operator implementations build on TℓT (https://github.com/alonsoapp/tlt) and Logic2Text (https://github.com/czyssrs/Logic2Text). Upstream license notices and the end-to-end instructions need review before public release.


# License notices & usage policy

## This project

RVC Voice Conversion Studio is provided as source code for personal and
commercial use at your own discretion. It contains no model weights and
re-implements no AI models — it orchestrates third-party open-source
projects.

## Integrated projects

| Component | License | Notes |
| --- | --- | --- |
| [Retrieval-based-Voice-Conversion-WebUI](https://github.com/RVC-Project/Retrieval-based-Voice-Conversion-WebUI) (RVC) | MIT | Training + inference code, driven via its own scripts (`train/*.py`, `infer/cli.py`) |
| RVC pretrained base models (`assets/pretrained_v2`, hubert, rmvpe) | per the RVC project | Trained on the open **VCTK** corpus; the RVC README states there are no copyright concerns (无版权方面的顾虑) |
| PyMSS / MSST separation models (`pymss`, `pymss-core` packages and model weights) | MIT (code); **model weights vary** | The separation *workflow* is properly licensed (MIT code, official model distribution); many popular model checkpoints are released under non-commercial terms — check each model's page before commercial use |
| Flask, requests, soundfile, librosa, numpy | BSD/MIT/ISC family | Standard open-source stacks |

## Voice-cloning consent policy

This application is designed for **your own voice or voices you have
explicit permission to use**. The backend enforces this:

- creating a voice model requires an ownership/permission attestation;
- every conversion job requires its own attestation;
- the attestation text warns against impersonation and deception.

Impersonating a real person without consent may violate personality rights,
and in many jurisdictions specific statutes. The operator of any deployment
is responsible for lawful use.

## Model weights licensing detail

- **RVC `.pth` weights you train**: derived from the MIT-licensed RVC
  pipeline and the VCTK-based pretrained bases.
- **PyMSS separation checkpoints**: each model file carries its own license
  (frequently CC-BY-NC). The default BS-Roformer models used by music mode
  must be reviewed before any commercial deployment.
- **Your training data**: you must hold the rights (or written permission)
  for every recording you upload.

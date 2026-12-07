# Model and data licenses

Our fine-tuned weights are derivatives of the pretrained models below, so each one stays under its base
model's terms. Read these before reusing, redistributing or deploying the weights. This is a summary, not
legal advice; the linked source is authoritative.

| Component | Used for | License | Source |
| --- | --- | --- | --- |
| PlantSR dataset | Training and evaluation data (not redistributed here) | CC BY 4.0, cite Jiang (2023) | <https://figshare.com/articles/dataset/PlantSR_Dataset/24648150> |
| Restormer (`deepinv/Restormer`) | Denoising | MIT License in the upstream repository since 2025-10-23 (it was academic/non-commercial before that); the `deepinv/Restormer` Hugging Face page states no license. Full text: `denoise/LICENSE.txt` | <https://github.com/swz30/Restormer> |
| DDColor (`piddnad/ddcolor_paper_tiny`) | Colorization | Apache-2.0. Full text: `colorize/LICENSE.txt` | <https://huggingface.co/piddnad/ddcolor_paper_tiny> |
| HAT-L | Super-resolution | Apache-2.0 (confirm for the `jaideepsingh/upscale_models` mirror) | <https://github.com/XPixelGroup/HAT> |
| Real-ESRGAN (`kornia/real_esrgan`) | Super-resolution | BSD-3-Clause | <https://huggingface.co/kornia/real_esrgan> |
| Stable Diffusion 1.5 inpainting | Inpainting (base model and LoRA) | CreativeML OpenRAIL-M, which restricts harmful uses and requires passing those restrictions on | <https://huggingface.co/stable-diffusion-v1-5/stable-diffusion-inpainting> |
| OpenCV (Telea, Navier-Stokes, NLMeans baselines) | Classical baselines | Apache-2.0 | <https://opencv.org> |

## What this means for users

- **Course and research use:** allowed for every component above, with attribution.
- **Commercial use:** not cleared. OpenRAIL-M carries use restrictions, Restormer's earlier releases were
  non-commercial and its Hugging Face mirror states no license, and the HAT-L mirror's license is unconfirmed.
- **Redistribution:** keep this file with any copy of the weights and cite the base models and PlantSR.
- **Downloads:** Hugging Face may ask you to accept a model's terms on its page before the first download.
  Accept them with the account you use, and run `huggingface-cli login` if a download is refused.
- **Our code:** see the repository `LICENSE` if one is present; otherwise all rights remain with the authors.

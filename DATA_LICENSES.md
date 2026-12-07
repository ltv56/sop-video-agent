# Data and model licenses

## Datasets

### Safe and Unsafe Behaviours

- Source: Oğuzhan Önal and Emre Dandıl, *Video Dataset for Safe and Unsafe Behaviours*, Mendeley Data, V1, 2024, [doi:10.17632/xjmtb22pff.1](https://doi.org/10.17632/xjmtb22pff.1). Described in *Video dataset for the detection of safe and unsafe behaviours in workplaces*, Data in Brief 56 (2024) 110756, [doi:10.1016/j.dib.2024.110756](https://doi.org/10.1016/j.dib.2024.110756).
- License: [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/), as stated on the [Mendeley record](https://data.mendeley.com/datasets/xjmtb22pff/1). The [Hugging Face copy](https://huggingface.co/datasets/yangyayaa/Safe_and_Unsafe_Behaviours) that `sva fetch` downloads states the same license.
- The videos are not stored in this repository. `sva fetch` downloads them into `data/`, which git ignores.

This repository does publish material derived from the dataset, under the same license and with credit to the authors above. The changes are:

| File | Derived from | Change |
| --- | --- | --- |
| [eval/labels.jsonl](eval/labels.jsonl) | clip names, class folders, file contents | one row per distinct video (copies found by file hash), with the classes of every copy joined and mapped to rules R1–R4 |
| [eval/overlaps.jsonl](eval/overlaps.jsonl) | frames of every clip | pairs of clips that share footage, with time offset and match scores; no frames |
| [config/cameras/](config/cameras) | first frame of one clip per camera | reduced to 64×36 grey thumbnails, used to recognise the camera |
| [results/](results) and [results/cassettes/](results/cassettes) | clips sent to a model | model answers about the clips (text, boxes, token counts), no frames |

### NVIDIA PhysicalAI SDG-Warehouse

Planned for the forklift and fire rules; not used yet. Its license will be listed here when it is.

## Model weights

No weights are stored in this repository. They are downloaded on first use.

| Model | Used for | License |
| --- | --- | --- |
| [Qwen/Qwen2.5-VL-7B-Instruct-AWQ](https://huggingface.co/Qwen/Qwen2.5-VL-7B-Instruct-AWQ) | rule checks and the agent, served by vLLM | Apache 2.0 (model card) |
| [OpenCLIP ViT-B-32 `laion2b_s34b_b79k`](https://huggingface.co/laion/CLIP-ViT-B-32-laion2B-s34B-b79K) | text-to-clip search | MIT (model card) |
| torchvision `fasterrcnn_resnet50_fpn_v2`, COCO_V1 weights | person detector for floor zones | not stated as one license; [torchvision's docs](https://docs.pytorch.org/vision/stable/models.html) note that pre-trained weights may carry terms from their training data (COCO) |

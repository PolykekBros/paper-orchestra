# <div align="center">🎻 PaperOrchestra: A Multi-Agent Framework for Automated AI Research Paper Writing</div>
<div align="center">Yiwen Song<sup>1</sup>, Yale Song<sup>1</sup>, Tomas Pfister<sup>1</sup>, and Jinsung Yoon<sup>1</sup></div>
<div align="center"><sup>1</sup>Google Cloud AI Research</div>
<br><br>

PaperOrchestra is a multi-agent framework for automated AI research paper writing. It flexibly transforms unconstrained pre-writing materials (ideas and experimental logs) into submission-ready LaTeX manuscripts, including comprehensive literature synthesis and generated visuals, such as plots and conceptual diagrams.

Acting like an orchestrated team of specialized agents, it handles outline generation, literature review, section writing, content refinement, and plotting to close the gap between raw research materials and submission ready papers.

<div align="center">
  <img src="assets/overview.png" alt="PaperOrchestra Overview" width="90%"/>
</div>

## Key Features

- **Multi-Agent Pipeline**: Orchestrates specialized agents (Outline, Literature Review, Section Writing, Content Refinement, Plotting) for end-to-end paper generation.
- **Comprehensive Literature Synthesis**: Automatically searches, prioritizes, and integrates relevant literature into the manuscript.
- **Visuals Generation**: Generates plots and supports the inclusion of conceptual diagrams.
- **LaTeX Automation**: Produces submission-ready LaTeX manuscripts adhering to target conference templates.

## Installation

1.  **Environment Setup**: The project relies on a Conda environment named `paper_orchestra`. You can set up a similar environment with Python 3.11 and install the required dependencies.
    ```bash
    conda create -n paper_orchestra python=3.11
    conda activate paper_orchestra
    pip install -r requirements.txt
    ```

2.  **Environment Variables**: Create a `.env` file in the root of the project and add your API keys:
    ```env
    # Add keys if you have them, otherwise leave them empty
    # You need to specify related keys if you want to use the model
    # For example, if you want to use Gemini models, you need to specify either VERTEX_AI_PROJECT and VERTEX_AI_LOCATION, or GEMINI_API_KEY
    # OpenAI-compatible API (defaults to Aidostup when OPENAI_BASE_URL is omitted)
    # Set OPENAI_BASE_URL to your provider's /v1 endpoint when needed.
    # The default model is gpt-6.2-astra.
    
    SEMANTIC_SCHOLAR_API_KEY=your_semantic_scholar_api_key
    OPENAI_API_KEY=your_aidostup_api_key
    OPENAI_BASE_URL=https://aidostup.site/v1
    OPENAI_TIMEOUT_SECONDS=600
    OPENAI_MAX_TOKENS=32768
    VERTEX_AI_PROJECT=your_vertex_ai_project
    VERTEX_AI_LOCATION=your_vertex_ai_location
    GEMINI_API_KEY=your_gemini_api_key

    # if you want to run demo and send emails to yourself at the end, set these 2 fields as well
    SMTP_EMAIL=your_email
    SMTP_PASSWORD=your_password
    ```

## Dataset

The dataset used for paper generation is **not included** in this code repository. It will be released separately at a later date.
Once available, you should download the dataset and place it under the `datasets/` directory.

## Usage

You can run the paper generation pipeline using the provided bash script or directly via the Python CLI.

### Using the Bash Script
```bash
./paper_writing_cli.sh
```

The script uses `PAPER_ID=test2025` and `MODEL=qwen3.8-flash` by default, creates a timestamped output directory and log file, and runs in the background. It prints the actual output, log, and process ID. To choose a predictable log filename and follow it from another terminal:
```bash
LOG_FILE=./paper-test2025.log PAPER_ID=test2025 MODEL=qwen3.8-flash ./paper_writing_cli.sh
tail -f ./paper-test2025.log
```
Override the dataset and model without editing the script:
```bash
PAPER_ID=test2025 MODEL=gpt-6-luna ./paper_writing_cli.sh
```
The log records timestamped start/completion (or failure) for input preparation, outline generation, literature search and plotting, section writing, refinement/LaTeX compilation, and PDF saving. Stop a run by sending `kill -TERM <PID>` to the PID printed by the script. Each launch uses a new output directory by default, so it won't replace the previous run's PDF.

### Using the Python CLI directly
```bash
conda run -n paper_orchestra python -u paper_writing_cli.py \
  --raw_materials_dir /path_to_your_raw_materials/ \
  --latex_template_dir /path_to_your_latex_template/ \
  --output_dir /path_to_your_output_folder/ \
  --use_plotting true \
  --writer_model_name gpt-6-luna \
  --reflection_model_name gpt-6-luna \
  --plotting_model_name gpt-6-luna \
  --debug
```
The Python CLI runs in the foreground and streams progress to the terminal. Add `> run.log 2>&1` to save a log; use `tail -f run.log` in another terminal to follow it. It exits with status 1 when generation fails.

### Key Arguments
*   `--raw_materials_dir`: (Required) Directory containing the raw materials (e.g., idea and experimental log).
*   `--latex_template_dir`: (Required) Directory containing the LaTeX template (e.g., `templates/cvpr2025`).
*   `--output_dir`: Directory to output the generated paper. If not specified, an automatic folder with a timestamp is created.
*   `--use_plotting`: Enable the plotting agent workflow to generate figures from code (Default: `True`).
*   `--writer_model_name`: LLM for writer and literature agents (Default: `gpt-6.2-astra`).
*   `--reflection_model_name`: LLM for reflection agents (Default: `gpt-6.2-astra`).

Model IDs beginning with `gemini-` use the Gemini backend. All other model IDs use the OpenAI-compatible endpoint configured by `OPENAI_BASE_URL`, so provider models such as `muse-ember-1.1`, `kimi-k3.1-pro`, Claude, Qwen, and DeepSeek do not require Gemini credentials. The selected provider must expose those models through its OpenAI-compatible API.

Literature candidates are retrieved from Semantic Scholar when its API key is configured; otherwise the pipeline searches OpenAlex and falls back to Crossref if OpenAlex is unavailable or rate-limited. Publication metadata is verified before citations are written. Plot and diagram images are rendered locally from matplotlib code generated by the selected model; unavailable fonts fall back to a local default, and no separate image-generation API is required.

### Interactive Demo

We provide an interactive Streamlit demo for the paper generation pipeline. For instructions on how to run and use it, please refer to the [README.md](frontend/README.md) in the `frontend` directory.

## Project Structure

*   `autoraters/`: Contains scripts for automated evaluation.
*   `methods/`: Core logic for agents and pipeline execution.
*   `templates/`: LaTeX templates for target conferences, you can add your own template by creating a new subfolder under this directory.
*   `utils/`: Utility functions for API calls, PDF handling, etc.

## Citation

If you find this repo or our paper helpful, please cite it as follows:

```bibtex
@article{song2026paperorchestra,
  title={PaperOrchestra: A Multi-Agent Framework for Automated AI Research Paper Writing},
  author={Song, Yiwen and Song, Yale and Pfister, Tomas and Yoon, Jinsung},
  journal={arXiv preprint arXiv:2604.05018},
  year={2026}
}
```

# Disclaimer

This is not an officially supported Google product.

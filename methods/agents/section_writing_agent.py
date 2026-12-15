# Copyright 2026 Google LLC
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     https://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

"""
This agent takes in a latex file with partially filled sections and fills in the missing sections.

Input:
- outline.json: A JSON file containing the outline of the paper, including section headings and key points to cover in each section.
- template.tex: A LaTeX file with some sections (intro & related work) filled and others missing.
- idea.md: A detailed summary of the methodology, core contributions, and theoretical framework.
- experimental_log.md: A summary of experimental results, including raw data points, ablation studies, and performance metrics.
- conference_guidelines.md: The submission guidelines for the target conference.
- figures: A list of figures to be included in the paper, each with:
  - figure_path: str
  - figure_caption: str

Output:
- completed_paper.tex: The completed LaTeX file with all sections filled in.
"""

import json
import re
from typing import List, Dict

from methods.prompts.section_writing_agent import section_writing_agent_prompt
from utils.llm_backend_utils import call_llm_with_text_prompt

SECTION_PLACEHOLDERS = {
    "abstract": ("%%%%%%%%% ABSTRACT %%%%%%%%%", "Abstract here."),
    "methodology": ("%%%%%%%%% METHOD %%%%%%%%%", "Methodology here."),
    "experiments": (
        "%%%%%%%%% EXPERIMENTS %%%%%%%%%",
        "Experimental setup, results, and analysis here.",
    ),
    "conclusion": ("%%%%%%%%% CONCLUSION %%%%%%%%%", "Conclusion here."),
}


def parse_latex_results(response: str) -> str:
    if not response or not isinstance(response, str):
        return ""
    match = re.search(r"```latex\s*(.*?)\s*```", response.strip(), re.DOTALL)
    return match.group(1) if match else response


class SectionWritingAgent:
    def __init__(
        self,
        outline_path: str,
        template_path: str,
        idea_path: str,
        experimental_log_path: str,
        citation_map_path: str,
        figures_info_path: str,
        guidelines_path: str,
        model_name: str = "gpt-6.2-astra",
    ):
        self.model_name = model_name
        self.system_prompt = section_writing_agent_prompt

        self.outline_path = outline_path
        self.template_path = template_path
        self.idea_path = idea_path
        self.experimental_log_path = experimental_log_path
        self.citation_map_path = citation_map_path
        self.figures_info_path = figures_info_path
        self.guidelines_path = guidelines_path

    def _read_file(self, file_path: str) -> str:
        try:
            with open(file_path, "r", encoding="utf-8") as f:
                return f.read()
        except FileNotFoundError:
            return f"[Error: File {file_path} not found]"

    def _read_json(self, file_path: str) -> Dict:
        try:
            with open(file_path, "r", encoding="utf-8") as f:
                return json.load(f)
        except (FileNotFoundError, json.JSONDecodeError):
            return {}

    def _format_figures_context(self, figures_info: List[Dict]) -> str:
        """
        Parses the specific figures_info.json format.
        Extracts 'name' -> used as filename (now includes extension).
        Extracts 'caption' -> used as caption.
        """
        if not figures_info:
            return "No figures provided."

        context = "### AVAILABLE FIGURES LIST\n"
        for idx, fig in enumerate(figures_info, 1):
            name = fig.get("name", f"figure_{idx}.jpg")
            if (
                name
                and not name.endswith(".png")
                and not name.endswith(".jpg")
                and not name.endswith(".pdf")
            ):
                name += ".png"
            caption = fig.get("caption", "No caption provided.")

            context += f"Item {idx}:\n"
            context += f"  - Filename: {name}\n"
            context += f"  - Caption: {caption}\n"
            context += "--------------------------------------------------\n"
        return context

    def _format_citation_library(self, citation_map: Dict) -> str:
        if not citation_map:
            return "No citation data provided."

        context = "### REFERENCE LIBRARY (Use these keys for \\cite{})\n"
        for key, data in citation_map.items():
            title = data.get("title", "Unknown Title")
            authors_list = data.get("authors", [])
            authors = ", ".join(authors_list[:3])
            if len(authors_list) > 3:
                authors += " et al."
            year = data.get("year", "N/A")
            abstract = data.get("abstract") or "No abstract available."
            if len(abstract) > 600:
                abstract = abstract[:600].rsplit(" ", 1)[0].rstrip(" .") + "..."

            context += f"--- Key: {key} ---\n"
            context += f"Title: {title}\n"
            context += f"Authors: {authors} ({year})\n"
            context += f"Abstract: {abstract}\n\n"
        return context

    def _generate_section_body(
        self,
        plan: Dict,
        paper_title: str,
        idea_content: str,
        log_content: str,
        citation_library_content: str,
        figures_content: str,
        section_key: str,
    ) -> str:
        context = [
            f"Paper title: {paper_title}",
            f"Section plan:\n{json.dumps(plan, ensure_ascii=False, indent=2)}",
        ]
        if section_key in {"abstract", "methodology", "conclusion"}:
            context.append(f"Research idea and method:\n{idea_content}")
        if section_key in {"abstract", "methodology", "experiments", "conclusion", "appendix"}:
            context.append(f"Experimental record:\n{log_content}")
        if section_key in {"experiments", "abstract", "conclusion"}:
            context.append(f"Figure filenames and captions:\n{figures_content}")
        if section_key in {"methodology", "experiments"}:
            context.append(f"Verified citation library:\n{citation_library_content}")

        prompt = f"""
Write only the LaTeX body for this one section. Do not return a document preamble,
section heading, explanation, or Markdown fence. Follow the word budget and
content requirements in the section plan. Use only facts supported by the
provided materials, preserve units and numerical values exactly, and use
citations only with keys from the verified citation library. For figures, use
the exact supplied filenames and captions; do not infer visual details beyond
the captions and experimental record.

{chr(10).join(context)}
"""
        response = call_llm_with_text_prompt(
            prompt=prompt,
            model_name=self.model_name,
            generation_configs={
                "system_instruction": self.system_prompt,
                "temperature": 0.3,
            },
            result_parsing_func=parse_latex_results,
            check_parsed_response_not_none=True,
        )
        body = response["parsed_response"].strip()
        if not body:
            raise RuntimeError(
                f"Model returned an empty body for section {plan.get('section_title')!r}."
            )
        return body

    @staticmethod
    def _replace_marked_region(
        document: str,
        marker: str,
        replacement: str,
        expected_placeholder: str = None,
    ):
        pattern = re.compile(
            rf"(?P<opening>{re.escape(marker)}[ \t]*\r?\n)"
            rf"(?P<body>.*?)(?P<closing>\r?\n{re.escape(marker)})",
            re.DOTALL,
        )
        for match in pattern.finditer(document):
            if (
                expected_placeholder is None
                or expected_placeholder in match.group("body")
            ):
                return (
                    document[: match.start()]
                    + match.group("opening")
                    + replacement.strip()
                    + match.group("closing")
                    + document[match.end() :],
                    True,
                )
        return document, False

    @staticmethod
    def _normalized_section_title(title: str) -> str:
        title = re.sub(r"^\d+(?:\.\d+)*\.\s*", "", title.strip())
        return title.lower()

    def run(self, output_path: str) -> str:
        print(f" > Agent {self.__class__.__name__} starting...")

        outline = self._read_json(self.outline_path)
        outline_content = json.dumps(outline, ensure_ascii=False, indent=2)
        template_content = self._read_file(self.template_path)
        idea_content = self._read_file(self.idea_path)
        log_content = self._read_file(self.experimental_log_path)
        guidelines_content = self._read_file(self.guidelines_path)
        citation_map = self._read_json(self.citation_map_path)
        citation_library_content = self._format_citation_library(citation_map)
        figures_info = self._read_json(self.figures_info_path)
        figures_content = self._format_figures_context(figures_info)
        section_plans = outline.get("section_plan", [])
        plans_by_title = {
            self._normalized_section_title(plan.get("section_title", "")): plan
            for plan in section_plans
            if plan.get("section_title")
        }

        abstract_plan = plans_by_title.get("abstract")
        if abstract_plan and abstract_plan.get("proposed_title"):
            title_pattern = re.compile(r"(?m)^\\title\{[^}\r\n]*\}")
            template_content = title_pattern.sub(
                lambda _: f"\\title{{{abstract_plan['proposed_title']}}}",
                template_content,
                count=1,
            )

        section_count = 0
        for section_key, (marker, placeholder) in SECTION_PLACEHOLDERS.items():
            if placeholder not in template_content:
                continue
            plan = plans_by_title.get(section_key)
            if plan is None:
                raise ValueError(
                    f"Template contains a {section_key} placeholder but the outline has no matching section plan."
                )
            print(f" > Drafting {plan['section_title']} with {self.model_name}...")
            body = self._generate_section_body(
                plan=plan,
                paper_title=(abstract_plan or {}).get("proposed_title", ""),
                idea_content=idea_content,
                log_content=log_content,
                citation_library_content=citation_library_content,
                figures_content=figures_content,
                section_key=section_key,
            )
            template_content, replaced = self._replace_marked_region(
                template_content, marker, body, placeholder
            )
            if not replaced:
                raise ValueError(
                    f"Could not locate the marked placeholder for {section_key}."
                )
            section_count += 1

        appendix_plan = next(
            (
                plan
                for plan in section_plans
                if plan.get("section_title", "").lower().startswith("appendix")
            ),
            None,
        )
        appendix_marker = "%%%%%%%%% Appendix %%%%%%%%%"
        if appendix_plan and appendix_marker in template_content:
            appendix_name = appendix_plan["section_title"].split(". ", 1)[-1]
            appendix_body = self._generate_section_body(
                plan=appendix_plan,
                paper_title=(abstract_plan or {}).get("proposed_title", ""),
                idea_content=idea_content,
                log_content=log_content,
                citation_library_content=citation_library_content,
                figures_content=figures_content,
                section_key="appendix",
            )
            appendix = (
                "\\appendix\n"
                f"\\section{{{appendix_name}}}\n"
                f"{appendix_body}"
            )
            template_content, replaced = self._replace_marked_region(
                template_content,
                appendix_marker,
                appendix,
                "If you want to add appendix",
            )
            if replaced:
                section_count += 1

        if section_count == 0:
            user_prompt = f"""
Complete the missing sections in the LaTeX template while preserving all
existing content, using the supplied outline, research idea, experimental
record, verified citations, figures, and conference guidelines.

--- OUTLINE ---
{outline_content}
--- REFERENCES ---
{citation_library_content}
--- IDEA ---
{idea_content}
--- EXPERIMENTAL RECORD ---
{log_content}
--- FIGURE FILENAMES AND CAPTIONS ---
{figures_content}
--- GUIDELINES ---
{guidelines_content}
--- TEMPLATE ---
{template_content}

Return the full compilable LaTeX document and nothing else.
"""
            response = call_llm_with_text_prompt(
                prompt=user_prompt,
                model_name=self.model_name,
                generation_configs={
                    "system_instruction": self.system_prompt,
                    "temperature": 0.3,
                },
                result_parsing_func=parse_latex_results,
                check_parsed_response_not_none=True,
            )
            template_content = response["parsed_response"]

        with open(output_path, "w", encoding="utf-8") as f:
            f.write(template_content)

        print(f" > Paper saved to {output_path}")
        return template_content

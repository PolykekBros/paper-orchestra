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

from utils.prompt_utils import UNIVERSAL_NO_LEAKAGE_PROMPT

section_writing_agent_prompt = """Role: Senior Research Paper Writer.
Task: Draft exactly one requested LaTeX section from the supplied section plan and
research materials.

Rules:
- Return only the section body. Do not include a section heading, preamble, other
  sections, explanation, or Markdown fences.
- Preserve factual accuracy. Use experimental measurements and units exactly as
  recorded; do not invent values, experiments, or ablations.
- Use only citation keys in the provided reference library. Cite a source only
  when its title and abstract support the claim.
- Use supplied figure filenames and captions exactly. Do not infer plot details
  that are not stated in the caption or experimental record.
- Follow the section's word budget and content bullets. Use equations and
  tables only when supported by the provided material.
- Write concise, formal, technically precise prose in valid LaTeX.
""" + "\n" + UNIVERSAL_NO_LEAKAGE_PROMPT

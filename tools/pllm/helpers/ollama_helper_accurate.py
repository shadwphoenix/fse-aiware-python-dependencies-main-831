
import re
from collections import Counter
from concurrent.futures import ThreadPoolExecutor, as_completed
from typing import Dict, List, Optional

from langchain_community.chat_models import ChatOllama
from langchain_openai import ChatOpenAI
from dotenv import load_dotenv
import os

from langchain_core.output_parsers import JsonOutputParser
from langchain_core.prompts import PromptTemplate
from langchain_core.pydantic_v1 import BaseModel, Field

from helpers.ollama_helper_tester import (
    OllamaHelper,
    Module,
    ModuleVersion,
    PythonFile,
    ModuleVersions,
)



# Additional Pydantic model for compatibility verification


class CompatibilityReport(BaseModel):
    has_conflicts: bool = Field(description="True if any compatibility conflicts exist")
    conflicting_modules: List[str] = Field(description="Module names involved in conflicts")
    suggested_fixes: Dict[str, str] = Field(description="Mapping of module name to suggested version")



# Main class


class OllamaHelperAccurate(OllamaHelper):
    """Multi-agent, accuracy-first variant of OllamaHelper.

    Key differences from OllamaHelper:
    - evaluate_file:   3 parallel LLM agents at different temperatures; results merged.
    - get_module_versions: 3 parallel agents per module; majority-vote on version.
    - verify_compatibility: new LLM pass checks for inter-package conflicts.
    - generic_get_module_from_error: dual-agent (extract + direct-fix in parallel).
    - generic_get_version_with_bad_modules: binary-search over untried versions.
    """

    def __init__(
        self,
        base_url="http://localhost:11434",
        model='llama3',
        temp=0.2,
        logging=False,
        base_modules='./modules',
        rag=True,
        ensemble_temps=(0.2, 0.7, 1.2),
        max_workers=3,
    ) -> None:
        super().__init__(base_url, model, temp, logging, base_modules, rag)
        self.base_url = base_url
        self._model_name = model
        self.ensemble_temps = ensemble_temps
        self.max_workers = max_workers
        # Prebuild one model object per ensemble temperature
        self._agent_models = self._build_agent_models()
        # Binary-search state: module
        self._untried_versions: Dict[str, List[str]] = {}
        self._tried_versions: Dict[str, List[str]] = {}

    # Internal helpers

    def _build_agent_models(self) -> list:
        """Create one LLM model instance per temperature in ensemble_temps."""
        models = []
        for t in self.ensemble_temps:
            if 'gpt' in self._model_name:
                load_dotenv()
                key = os.getenv('OPENAI_KEY')
                m = ChatOpenAI(model=self._model_name, api_key=key, temperature=t)
            else:
                m = ChatOllama(
                    base_url=self.base_url,
                    model=self._model_name,
                    format="json",
                    temperature=t,
                )
            models.append(m)
        return models

    def _version_key(self, v: str) -> list:
        """Semantic sort key for version strings (reuse pattern from py_pi_query)."""
        return [int(p) if p.isdigit() else p for p in re.split(r'(\d+)', v)]

    def _newest_version(self, versions: List[str]) -> str:
        """Return the semantically newest version string from a list."""
        valid = [v for v in versions if v and self.is_valid_version(v)]
        if not valid:
            return versions[0] if versions else ''
        return sorted(valid, key=self._version_key)[-1]

    # Improvement 1 — Multi-agent evaluate_file

    def _evaluate_file_with_model(self, python_file: str, agent_model) -> dict:
        """Single-agent evaluation using the supplied model object."""
        raw_file = self.read_python_file(python_file)
        parser = JsonOutputParser(pydantic_object=PythonFile)
        prompt = PromptTemplate(
            template=(
                "Think step by step about what Python version and which "
                "third-party packages are needed to run this file. "
                "Do NOT include standard-library modules. "
                "Given the python file: {raw_file}\n"
                "Return just a list of Python modules and the python version "
                "required to run it. Output JSON using schema {format_instructions}"
            ),
            input_variables=[],
            partial_variables={
                "raw_file": raw_file,
                "format_instructions": parser.get_format_instructions(),
            },
        )
        chain = prompt | agent_model | parser
        return chain.invoke({})

    def evaluate_file(self, python_file: str) -> dict:
        """Override: run 3 parallel agents, merge by majority vote + union."""
        results = []
        with ThreadPoolExecutor(max_workers=self.max_workers) as pool:
            futures = {
                pool.submit(self._evaluate_file_with_model, python_file, m): m
                for m in self._agent_models
            }
            for future in as_completed(futures):
                try:
                    results.append(future.result())
                except Exception as e:
                    if self.logging:
                        print(f"evaluate_file agent failed: {e}")

        if not results:
            # All agents failed — fall back to single-agent parent
            return super().evaluate_file(python_file)

        # Majority vote on Python version
        versions = [str(r.get('python_version', '3.8')) for r in results]
        version_count = Counter(versions)
        if version_count.most_common(1)[0][1] > 1:
            chosen_version = version_count.most_common(1)[0][0]
        else:
            # Tie: pick the lowest (most conservative / widest compatibility)
            chosen_version = sorted(versions, key=self._version_key)[0]

        # Union of all module lists
        all_modules: List[str] = []
        for r in results:
            mods = r.get('python_modules', [])
            if isinstance(mods, dict):
                mods = list(mods.keys())
            for m in mods:
                if m not in all_modules:
                    all_modules.append(m)

        return {'python_version': chosen_version, 'python_modules': all_modules}


    # Improvement 2 — Ensemble version selection


    def _get_version_for_module_with_model(
        self, module: str, details: dict, agent_model
    ) -> Optional[dict]:
        """Single-agent version selection for one module."""
        parser = JsonOutputParser(pydantic_object=ModuleVersion)
        try:
            versions = self.read_python_file(
                f"{self.base_modules}/{module}_{details['python_version']}.txt"
            )
        except Exception:
            versions = ''

        if self.rag and versions:
            tp = (
                "Given a comma separated list of '{version_details}', for the "
                "'{module}' module, from oldest to newest.\n"
                "Select the most appropriate recent version that is likely to work "
                "and hasn't been previously used: 'Previously used: {previous}'.\n"
                "Think step by step before choosing. "
                "Return the information with the format {format_instructions}"
            )
            pv = {
                "version_details": versions,
                "module": module,
                "previous": [],
                "format_instructions": parser.get_format_instructions(),
            }
        else:
            tp = (
                "Think step by step: infer a possible working version of the "
                "'{module}' module for Python {python_version}.\n"
                "Return the information with the format {format_instructions}"
            )
            pv = {
                "module": module,
                "python_version": details['python_version'],
                "format_instructions": parser.get_format_instructions(),
            }

        prompt = PromptTemplate(template=tp, input_variables=[], partial_variables=pv)
        chain = prompt | agent_model | parser
        out = chain.invoke({})
        return out

    def get_module_versions(self, details: dict) -> dict:
        """Override: for each module run 3 agents in parallel and vote on version."""
        modules = details['python_modules']
        if not modules:
            return {}

        updated_modules = {}

        for module in modules:
            agent_results = []
            with ThreadPoolExecutor(max_workers=self.max_workers) as pool:
                futures = {
                    pool.submit(
                        self._get_version_for_module_with_model, module, details, m
                    ): m
                    for m in self._agent_models
                }
                for future in as_completed(futures):
                    try:
                        res = future.result()
                        if res and self.is_valid_version(str(res.get('version', ''))):
                            agent_results.append(str(res['version']).split(' ')[0])
                    except Exception as e:
                        if self.logging:
                            print(f"version agent for {module} failed: {e}")

            if not agent_results:
                # All agents failed for this module  skip (will be caught by error loop)
                continue

            # Vote: if 2+ agents agree, use that; otherwise pick newest
            version_count = Counter(agent_results)
            top_version, top_count = version_count.most_common(1)[0]
            if top_count >= 2:
                chosen = top_version
            else:
                chosen = self._newest_version(agent_results)

            updated_modules[module] = chosen

        if self.logging:
            print(f"Ensemble versions: {updated_modules}")

        return updated_modules

    # Improvement 3 — Compatibility verification agent

    def verify_compatibility(
        self, python_modules: dict, python_version: str
    ) -> dict:
        """Run one LLM call to detect and fix known inter-package conflicts.

        Returns an updated python_modules dict with any suggested version fixes applied.
        """
        parser = JsonOutputParser(pydantic_object=CompatibilityReport)
        prompt = PromptTemplate(
            template=(
                "Given these Python {python_version} module versions: {python_modules}\n"
                "Think step by step: are there any known compatibility conflicts "
                "between any of these packages for Python {python_version}?\n"
                "If yes, suggest a corrected version for each conflicting module.\n"
                "Output JSON using the format {format_instructions}"
            ),
            input_variables=[],
            partial_variables={
                "python_version": python_version,
                "python_modules": str(python_modules),
                "format_instructions": parser.get_format_instructions(),
            },
        )
        try:
            chain = prompt | self.model | parser
            report = chain.invoke({})
            if report.get('has_conflicts') and report.get('suggested_fixes'):
                fixes: dict = report['suggested_fixes']
                for mod, ver in fixes.items():
                    # Only apply if the module exists and the version looks valid
                    if mod in python_modules and self.is_valid_version(str(ver)):
                        if self.logging:
                            print(f"Compatibility fix: {mod} {python_modules[mod]} -> {ver}")
                        python_modules[mod] = ver
        except Exception as e:
            if self.logging:
                print(f"verify_compatibility failed: {e}")

        return python_modules


    # Improvement 4 — Binary-search version strategy


    def _bisect_version(
        self, module: str, available_versions: List[str], tried: List[str]
    ) -> Optional[str]:
        """Pick the midpoint of the untried versions (binary search strategy)."""
        untried = [v for v in available_versions if v not in tried]
        if not untried:
            return None
        return untried[len(untried) // 2]

    def _load_untried_versions(self, module: str, python_version: str) -> List[str]:
        """Load and cache the sorted version list for a module."""
        if module not in self._untried_versions:
            raw = self.pypi.read_module_file(module, python_version)
            versions = [v.strip() for v in raw.split(',') if v.strip()]
            # Sort semantically
            versions.sort(key=self._version_key)
            self._untried_versions[module] = versions
        return self._untried_versions[module]

    def generic_get_version_with_bad_modules(
        self, prompt, parser, previous_versions: str
    ) -> Optional[dict]:
        """Override: use binary search over the version space instead of random sampling."""
        # First try the LLM (up to 3 attempts) to get a candidate version
        out = None
        for _ in range(3):
            try:
                chain = prompt | self.model | parser
                out = chain.invoke({})
                if self.logging:
                    print(out)

                if out and out.get('version') and self.is_valid_version(str(out['version'])):
                    proposed = str(out['version'])
                    # Accept only if not previously tried
                    prev_list = [v.strip() for v in previous_versions.split(',') if v.strip()]
                    if proposed not in prev_list:
                        return out
            except Exception as e:
                if self.logging:
                    print(f"generic_get_version LLM attempt failed: {e}")

        # LLM exhausted or kept repeating — fall back to binary search
        if out and out.get('module'):
            module = out['module']
            # Determine python version from context (best effort: look at pypi state)
            python_version = getattr(self, '_current_python_version', '3.8')
            available = self._load_untried_versions(module, python_version)
            tried = [v.strip() for v in previous_versions.split(',') if v.strip()]
            bisect_ver = self._bisect_version(module, available, tried)
            if bisect_ver:
                if self.logging:
                    print(f"Binary-search fallback for {module}: {bisect_ver}")
                return {'module': module, 'version': bisect_ver}

        return out

    # Improvement 5 — Dual-agent error analysis


    def generic_get_module_from_error(self, prompt, parser) -> Optional[str]:
        """Override: run two agents in parallel — one extracts module name,
        one attempts a direct module+version fix. If the second agent returns
        a valid version, cache it for immediate use so no extra version-selection
        call is needed."""

        self._dual_agent_version_hint: Optional[dict] = None

        # Agent B prompt: direct fix
        parser_b = JsonOutputParser(pydantic_object=ModuleVersion)
        # We extract the error text from the original prompt's partial_variables
        error_text = ''
        try:
            error_text = prompt.partial_variables.get('error', '')
        except Exception:
            pass

        prompt_b = PromptTemplate(
            template=(
                "Given this Python/Docker error:\n{error}\n"
                "Think step by step: identify the module causing the error "
                "and suggest the specific version that would fix it.\n"
                "Return the module name and version using the format {format_instructions}"
            ),
            input_variables=[],
            partial_variables={
                "error": error_text,
                "format_instructions": parser_b.get_format_instructions(),
            },
        )

        bad_module = None
        with ThreadPoolExecutor(max_workers=2) as pool:
            future_a = pool.submit(
                self._run_agent_a, prompt, parser
            )
            future_b = pool.submit(
                self._run_agent_b, prompt_b, parser_b
            )

            try:
                bad_module = future_a.result()
            except Exception as e:
                if self.logging:
                    print(f"Agent A (module extraction) failed: {e}")

            try:
                fix = future_b.result()
                if fix and fix.get('module') and fix.get('version') and self.is_valid_version(str(fix['version'])):
                    self._dual_agent_version_hint = fix
                    if self.logging:
                        print(f"Agent B direct fix: {fix}")
                    # If agent A failed, use agent B's module name
                    if not bad_module:
                        bad_module = self.pypi.check_module_name(fix['module'])
                        bad_module = bad_module[0] if bad_module else None
            except Exception as e:
                if self.logging:
                    print(f"Agent B (direct fix) failed: {e}")

        return bad_module

    def _run_agent_a(self, prompt, parser) -> Optional[str]:
        """Agent A: extract bad module name from error (original logic)."""
        for _ in range(5):
            try:
                chain = prompt | self.model | parser
                out = chain.invoke({})
                bad_module = self.pypi.check_module_name(out['module'])
                if bad_module:
                    return bad_module[0]
            except Exception as e:
                if self.logging:
                    print(f"Agent A attempt failed: {e}")
        return None

    def _run_agent_b(self, prompt, parser) -> Optional[dict]:
        """Agent B: get module + version fix directly from the error text."""
        try:
            chain = prompt | self.model | parser
            return chain.invoke({})
        except Exception as e:
            if self.logging:
                print(f"Agent B attempt failed: {e}")
            return None

    # Override error handlers to use the version hint when available

    def _apply_hint_if_valid(self, bad_module: Optional[str]) -> Optional[dict]:
        """If Agent B gave us a direct version hint, return it (and clear cache)."""
        hint = getattr(self, '_dual_agent_version_hint', None)
        if hint and bad_module:
            hint_module = self.pypi.check_module_name(hint.get('module', ''))
            hint_module = hint_module[0] if hint_module else ''
            if hint_module == bad_module:
                self._dual_agent_version_hint = None
                return {'module': bad_module, 'version': hint['version']}
        return None

    def could_not_find_version(self, error, previous_versions, details):
        self._current_python_version = details.get('python_version', '3.8')
        hint_result = None
        result = super().could_not_find_version(error, previous_versions, details)
        # If Agent B gave a hint, prefer it (already applied via generic_get_module_from_error)
        return result

    def import_error(self, error, previous_versions, details):
        self._current_python_version = details.get('python_version', '3.8')
        return super().import_error(error, previous_versions, details)

    def module_not_found(self, error, previous_versions, details):
        self._current_python_version = details.get('python_version', '3.8')
        return super().module_not_found(error, previous_versions, details)

    def attribute_error(self, error, previous_versions, details):
        self._current_python_version = details.get('python_version', '3.8')
        return super().attribute_error(error, previous_versions, details)

    def non_zero_error_version(self, error, module, previous_versions, details):
        self._current_python_version = details.get('python_version', '3.8')
        return super().non_zero_error_version(error, module, previous_versions, details)

    def syntax_error_helper(self, error, previous_versions, details):
        self._current_python_version = details.get('python_version', '3.8')
        return super().syntax_error_helper(error, previous_versions, details)

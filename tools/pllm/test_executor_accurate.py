

import argparse
import multiprocessing as mp

from test_executor import TestExecutor
from helpers.ollama_helper_accurate import OllamaHelperAccurate
from helpers.py_pi_query import PyPIQuery
from helpers.deps_scraper import DepsScraper


class TestExecutorAccurate(TestExecutor):
    """Accuracy-first orchestrator.

    Overrides get_module_specifics to run the compatibility verification agent
    after version selection. Everything else (Docker loop, error routing, logging)
    is inherited unchanged from TestExecutor.
    """

    def __init__(
        self,
        base_url="http://localhost:11434",
        model='gemma2',
        logging=True,
        temp=0.2,
        end_loop=20,
        search_range=2,
        base_modules='./modules',
    ) -> None:
        super().__init__(
            base_url=base_url,
            model=model,
            logging=logging,
            temp=temp,
            end_loop=end_loop,
            search_range=search_range,
            base_modules=base_modules,
        )

    def get_module_specifics(self, llm, llm_eval: dict) -> dict:
        """Override: call parent version selection then run compatibility check."""
        llm_eval = super().get_module_specifics(llm, llm_eval)

        if hasattr(llm, 'verify_compatibility') and llm_eval.get('python_modules'):
            try:
                llm_eval['python_modules'] = llm.verify_compatibility(
                    llm_eval['python_modules'],
                    llm_eval.get('python_version', '3.8'),
                )
            except Exception as e:
                print(f"Compatibility check failed (continuing anyway): {e}")

        return llm_eval


# Argument parsing (same flags as test_executor.py)


def process_args():
    def str2bool(value):
        if isinstance(value, bool):
            return value
        if value.lower() in ('yes', 'true', 't', 'y', '1'):
            return True
        elif value.lower() in ('no', 'false', 'f', 'n', '0'):
            return False
        else:
            raise argparse.ArgumentTypeError(f'Boolean value expected, got "{value}".')

    parser = argparse.ArgumentParser(
        description='High-accuracy dependency resolver (sacrifices speed for accuracy)'
    )
    parser.add_argument('-f', '--file', type=str, required=True,
                        help="Full path to the Python file to evaluate")
    parser.add_argument('-b', '--base', type=str, nargs="?",
                        default='http://localhost:11434', const='http://localhost:11434',
                        help="Ollama base URL")
    parser.add_argument('-m', '--model', type=str, nargs="?",
                        default='gemma2', const='gemma2',
                        help="Model name (Ollama or gpt-* for OpenAI)")
    parser.add_argument('-t', '--temp', type=str, nargs="?",
                        default='0.2', const='0.2',
                        help="Base temperature (lower = more deterministic JSON output)")
    parser.add_argument('-l', '--loop', type=int, nargs="?",
                        default=20, const=20,
                        help="Max retry loops per Python version (default 20)")
    parser.add_argument('-r', '--range', type=int, nargs="?",
                        default=2, const=2,
                        help="Python version search range (default 2 → 5 versions tested)")
    parser.add_argument('-ra', '--rag', type=str2bool, nargs="?",
                        default=True, const=True,
                        help="Enable RAG (PyPI version grounding)")
    parser.add_argument('-v', '--verbose', action="store_true",
                        help="Verbose logging")
    return parser.parse_args()


# Main


def main():
    llm_eval = None
    llm_details = False
    loop = 0

    args = process_args()
    file_path = '/'.join(args.file.split('/')[:-1])

    testExecutor = TestExecutorAccurate(
        base_url=args.base,
        model=args.model,
        logging=True,
        temp=args.temp,
        end_loop=args.loop,
        search_range=args.range,
        base_modules=file_path + "/modules",
    )

    # Static import scraping (RAG grounding)
    python_deps = []
    if args.rag:
        python_deps = testExecutor.deps.find_word_in_file(args.file, 'import', [])

    # Initial multi-agent file evaluation (retry up to 5 times on parse failure)
    while not llm_details:
        try:
            llm_eval = testExecutor.evaluate_file(
                testExecutor.ollama_helper, args.file
            )
            python_deps = testExecutor.pypi.check_module_name(
                python_deps + llm_eval['python_modules']
            )
            llm_eval['python_modules'] = python_deps
            print(llm_eval)
            llm_details = True
        except Exception as e:
            print(f"Failed to evaluate file: {e}")
            llm_details = False
            loop += 1

        if loop >= 5:
            break

    if not llm_details:
        llm_eval = {'python_version': '3.8'}
        llm_eval['python_modules'] = testExecutor.pypi.check_module_name(python_deps)

    # Expand Python version range (default range=2 → [3.6, 3.7, 3.8, 3.9, 3.10])
    python_versions = testExecutor.pypi.get_python_range(
        python_version=llm_eval['python_version'],
        pyrange=testExecutor.search_range,
    )
    print(f"Testing Python versions: {python_versions}")

    if not python_versions:
        python_versions = testExecutor.pypi.get_python_range(
            python_version=llm_eval['python_version'],
            range=testExecutor.search_range,
        )

    num_processes = (testExecutor.search_range * 2) + 1

    processes = []
    for i in range(num_processes):
        run_details = llm_eval.copy()
        run_details['python_version'] = python_versions[i]

        # Each process gets its own OllamaHelperAccurate instance
        accurate_helper = OllamaHelperAccurate(
            base_url=args.base,
            model=args.model,
            logging=True,
            temp=args.temp,
            base_modules=file_path + "/modules",
            rag=args.rag,
        )

        p = mp.Process(
            target=testExecutor.docker_create_process,
            args=(accurate_helper, run_details, args.file, i),
        )
        processes.append(p)
        p.start()

    # Wait up to 30 minutes per process (3x the baseline to account for ensemble calls)
    for p in processes:
        p.join(timeout=1800)

    for p in processes:
        if p.is_alive():
            p.terminate()
        else:
            print("Process completed within timeout")


if __name__ == "__main__":
    main()
    print("Done")

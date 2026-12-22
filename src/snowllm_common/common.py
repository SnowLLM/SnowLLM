# SPDX-License-Identifier: Apache-2.0
LAUNCHER = __package__ == "snowllm_sandbox"
COMMAND = "snowllm"
DEFAULT_MAX_NUM_SEQS = 4
DEFAULT_CONTEXT_TARGET = 409600


class SnowLLMError(RuntimeError):
    pass


def check_cli_packages():
    from importlib.metadata import PackageNotFoundError, distribution

    try:
        distribution("snowllm" if LAUNCHER else "snowllm-sandbox")
    except PackageNotFoundError:
        return
    raise SystemExit("Both snowllm and snowllm-sandbox provide the snowllm command. "
                     "Install them in separate Python environments.")

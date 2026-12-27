# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the SnowLLM project

def profiler_requested(args) -> bool:
    return any(arg.split('=', 1)[0] in ('--enable-profiler', '--profile-dir') for arg in args)

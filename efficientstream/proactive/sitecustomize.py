"""Swaps the KV-cached session into the evaluation harness without editing it.

Python imports sitecustomize at startup from the first directory on its path that has one, so this runs in every process
started with this directory on PYTHONPATH (scripts/eval_proactive.sh sets it). When such a process first imports the
harness's Proactive_Eval/shared/inference_fast.py (OmniMMI proactive alerting and ProactiveVideoQA), its StreamingSession
is replaced by shared_session.py's KV-cached subclass."""
import importlib.abc
import importlib.machinery
import os
import sys

_HERE = os.path.dirname(os.path.abspath(__file__))


class _KVSharedFinder(importlib.abc.MetaPathFinder):
    def find_spec(self, name, path, target=None):
        if name != "shared.inference_fast":
            return None
        spec = importlib.machinery.PathFinder.find_spec(name, path)
        if spec is None or spec.loader is None:
            return spec
        run = spec.loader.exec_module

        def exec_module(module, run=run):
            run(module)
            sys.path.insert(0, _HERE)
            from shared_session import make_kv_shared
            module.StreamingSession = make_kv_shared(module.StreamingSession)
            print("[efficientstream] shared.inference_fast.StreamingSession -> KVSharedSession", file=sys.stderr, flush=True)

        spec.loader.exec_module = exec_module
        return spec


sys.meta_path.insert(0, _KVSharedFinder())
